"""Full-gradient alignment between a LoRA run and a full fine-tuning run across their 15 checkpoints. Hypothesis: the two runs' gradients diverge over training (lazy vs rich training).

At each checkpoint k, on the fixed validation probe (the first 64 validation sequences, the monitor_val set), in float32
with TF32 off and deterministic kernels:
  G_L(k) = gradient of the probe loss w.r.t. the full weights of the 196 linear matrices at W_0 + s B_k A_k (the LoRA
           run's effective weights, s = lora_alpha / lora_rank), not the adapter gradient;
  G_F(k) = the same gradient at the FFT run's fp32 master weights W_F(k).
Per matrix (196) and global (the 196 concatenated):
  cross alignment cos(G_L(k), G_F(k)) (asserted at k = 0: both runs start at W_0 with B = 0, and the gradients there are
  asserted bit-identical);
  self alignment cos(G_L(k), G_L(0)) and cos(G_F(k), G_F(0)) (G_L(0) = G_F(0));
  gradient norms; relative weight change ||W(k) - W_0|| / ||W_0||;
  per-sequence dot products (g_L,i . g_L,i, g_F,i . g_F,i, g_L,i . g_F,i), whose global per-sequence cosines are averaged
  next to the cosine of the mean gradients.
Global only: the empirical NTK of each run, the 64 x 64 Gram of per-sequence full-weight gradients, its centred kernel
alignment with k = 0 (Fort et al. 2020: kernel distance = 1 - alignment), and the cross-kernel alignment of the LoRA and
FFT kernels at k. Per-sequence gradient g_i = gradient of sequence i's mean loss over its targets; the probe gradient
G = sum_i w_i g_i with w_i = (targets of i) / (all targets), the gradient of the probe's token-mean loss.
Each run's checkpoint val loss (full validation set) and tokens seen are saved alongside.
--kind type1: Type 1 WikiText runs (type1b_effective_updates.py LoRA monitor run, train_fft_baseline.py FFT run); probe =
  the first 64 validation sequences, every next token a target (w_i = 1/64).
--kind sft: Type 2 SFT runs (train_sft.py, method lora with --monitor 1 / method fft); probe = the monitor's val probe,
  the first 32 GSM + first 32 MATH validation examples, targets = the response tokens.

Memory: per-sequence gradients of a group of consecutive matrices (at most --group_params parameters) for both runs at
once, 2 x 64 x group_params x 4 bytes on the GPU; each group repeats the 2 x 64 forward/backward passes.
Usage: grad_alignment.py --kind <type1|sft> --lora_dir <dir> --fft_dir <dir> --output_dir <dir> --group_params <int>
       --device cuda --n_probe 64
"""
import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

LINEAR = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
          "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def linear_names(num_layers):
    """The 196 trained matrices, in train_fft_baseline.py's order (its 'master' list)."""
    return [f"model.layers.{i}.{m}.weight" for i in range(num_layers) for m in LINEAR]


def make_groups(names, numel, limit):
    """Consecutive runs of names with at most limit parameters each."""
    groups, cur, size = [], [], 0
    for n in names:
        assert numel[n] <= limit, f"{n} has {numel[n]} parameters > --group_params {limit}"
        if size + numel[n] > limit:
            groups.append(cur)
            cur, size = [], 0
        cur.append(n)
        size += numel[n]
    groups.append(cur)
    return groups


def centred_alignment(K1, K2):
    """Kernel alignment of the centred Gram matrices: <H K1 H, H K2 H>_F / (||H K1 H|| ||H K2 H||)."""
    n = K1.shape[0]
    H = torch.eye(n, dtype=K1.dtype, device=K1.device) - 1.0 / n
    a, b = H @ K1 @ H, H @ K2 @ H
    return ((a * b).sum() / (a.norm() * b.norm())).item()


def per_seq_grads(model, params, names, seqs):
    """(n_seq, sum numel) float32 per-sequence gradients of each sequence's mean target loss w.r.t. names; losses.
    seqs: (ids (T,), tmask (T - 1,) bool), tmask[t] True iff ids[t + 1] is a target."""
    for p in model.parameters():
        p.requires_grad_(False)
    for n in names:
        params[n].requires_grad_(True)
    sizes = [params[n].numel() for n in names]
    G = torch.empty(len(seqs), sum(sizes), dtype=torch.float32, device=params[names[0]].device)
    losses = []
    for i, (ids, tmask) in enumerate(seqs):
        logits = model(input_ids=ids[None], use_cache=False).logits[0, :-1].float()
        loss = F.cross_entropy(logits[tmask], ids[1:][tmask])
        grads = torch.autograd.grad(loss, [params[n] for n in names])
        a = 0
        for g, s in zip(grads, sizes):
            G[i, a:a + s].copy_(g.reshape(-1))
            a += s
        losses.append(loss.detach())
    return G, torch.stack(losses)


def set_weights(params, W):
    with torch.no_grad():
        for n, w in W.items():
            params[n].copy_(w)


def checkpoint_stats(model, params, groups, W, w, seqs, G0):
    """Statistics at one checkpoint. W: {'L': {name: weight}, 'F': {...}}; w: (n_seq,) float64 probe weights;
    G0: {name: probe gradient at k = 0}, or None at k = 0 (then G_L == G_F is asserted and G0 is returned filled)."""
    n_seq = len(seqs)
    dev = w.device
    first = G0 is None
    G0 = {} if first else G0
    out = {'K_L': torch.zeros(n_seq, n_seq, dtype=torch.float64, device=dev),
           'K_F': torch.zeros(n_seq, n_seq, dtype=torch.float64, device=dev)}
    per = {k: [] for k in ('LL', 'FF', 'LF', 'L0', 'F0', '00', 'sLL', 'sFF', 'sLF')}
    loss = {}
    for gi, names in enumerate(groups):
        Gs = {}
        for r in ('L', 'F'):
            set_weights(params, W[r])
            Gs[r], losses = per_seq_grads(model, params, names, seqs)
            if gi == 0:
                loss[r] = (w * losses.double()).sum().item()
        GL, GF = Gs['L'], Gs['F']
        if first:
            assert torch.equal(GL, GF), f"k = 0: LoRA and FFT per-sequence gradients differ (group {gi})"
        out['K_L'] += (GL @ GL.T).double()
        out['K_F'] += (GF @ GF.T).double()
        w32 = w.float()
        a = 0
        for n in names:
            s = params[n].numel()
            gl, gf = GL[:, a:a + s], GF[:, a:a + s]
            mL, mF = (w32 @ gl).double(), (w32 @ gf).double()
            if first:
                G0[n] = (w32 @ gl).clone()
            g0 = G0[n].double()
            per['LL'].append((mL * mL).sum())
            per['FF'].append((mF * mF).sum())
            per['LF'].append((mL * mF).sum())
            per['L0'].append((mL * g0).sum())
            per['F0'].append((mF * g0).sum())
            per['00'].append((g0 * g0).sum())
            per['sLL'].append((gl * gl).sum(1).double())
            per['sFF'].append((gf * gf).sum(1).double())
            per['sLF'].append((gl * gf).sum(1).double())
            a += s
        del Gs, GL, GF
    for k, v in per.items():
        out[k] = torch.stack(v).cpu()   # (196,) or (196, n_seq)
    out['K_L'], out['K_F'] = out['K_L'].cpu(), out['K_F'].cpu()
    out['probe_loss_L'], out['probe_loss_F'] = loss['L'], loss['F']
    return out, G0


def global_values(st, K0, wchg):
    """The global (concatenated) values of one checkpoint's statistics."""
    s = {k: st[k].sum(0) for k in ('LL', 'FF', 'LF', 'L0', 'F0', '00', 'sLL', 'sFF', 'sLF')}
    return {
        'cos_cross': (s['LF'] / (s['LL'] * s['FF']).sqrt()).item(),
        'cos_self_L': (s['L0'] / (s['LL'] * s['00']).sqrt()).item(),
        'cos_self_F': (s['F0'] / (s['FF'] * s['00']).sqrt()).item(),
        'gnorm_L': s['LL'].sqrt().item(), 'gnorm_F': s['FF'].sqrt().item(),
        'seq_cos_cross_mean': (s['sLF'] / (s['sLL'] * s['sFF']).sqrt()).mean().item(),
        'seq_cos_cross_min': (s['sLF'] / (s['sLL'] * s['sFF']).sqrt()).min().item(),
        'kernel_align_L_0': centred_alignment(st['K_L'], K0),
        'kernel_align_F_0': centred_alignment(st['K_F'], K0),
        'kernel_align_L_F': centred_alignment(st['K_L'], st['K_F']),
        'relchange_L': (wchg['dL'].sum() / wchg['w0'].sum()).sqrt().item(),
        'relchange_F': (wchg['dF'].sum() / wchg['w0'].sum()).sqrt().item(),
        'probe_loss_L': st['probe_loss_L'], 'probe_loss_F': st['probe_loss_F'],
    }


def lora_weights(adapter, names, W0, scale):
    """W_0 + scale * B A for each matrix (PEFT default LoRA); every adapter key is used exactly once."""
    keys = set()
    W = {}
    for n in names:
        stem = "base_model.model." + n[:-len(".weight")]
        A, B = adapter[stem + ".lora_A.default.weight"], adapter[stem + ".lora_B.default.weight"]
        keys |= {stem + ".lora_A.default.weight", stem + ".lora_B.default.weight"}
        W[n] = W0[n] + scale * (B.to(W0[n].device, torch.float32) @ A.to(W0[n].device, torch.float32))
    assert keys == set(adapter), f"adapter keys not used: {sorted(set(adapter) - keys)[:4]}"
    return W


def build_val_probe_type1(spec, tokenizer, n_probe):
    """The first n_probe validation sequences of a Type 1 run, built as type1b_effective_updates.py does."""
    from datasets import load_dataset
    import math
    from type1b_effective_updates import pack_examples
    dataset = load_dataset(spec['dataset'], spec['dataset_config'], split="train")
    dataset = dataset.filter(lambda ex: ex["text"].strip() != "")
    seq_len = spec['seq_length']
    examples_needed = spec['num_steps'] * spec['batch_size']
    n_val = round(spec['eval_frac'] * examples_needed)
    ordered_texts = list(dataset["text"])
    train_ids, _, train_rows = pack_examples(ordered_texts, tokenizer, seq_len, examples_needed)
    assert len(train_ids) == examples_needed
    avg_tok_per_row = examples_needed * seq_len / train_rows
    tail_rows = math.ceil(n_val * seq_len / avg_tok_per_row * 3)
    val_start = len(ordered_texts) - tail_rows
    assert val_start >= train_rows
    tail_ids, _, _ = pack_examples(ordered_texts[val_start:], tokenizer, seq_len, 10 ** 9)
    val_ids = tail_ids[-n_val:]
    return val_ids[:n_probe]


def build_val_probe_sft(spec, tokenizer, n_probe):
    """train_sft.py's monitor val probe: the first 32 GSM + first 32 MATH validation examples. The validation split is drawn
    from the split rng before the training pool is shuffled, so n_train does not change it (built with n_train 1)."""
    assert n_probe == 64, "the SFT monitor probe has 64 sequences"
    from sft_data import build_metamath_splits
    _, val = build_metamath_splits(tokenizer, 1, spec['n_val_per_source'], spec['max_length'], spec['split_seed'])
    ex = [v for v in val if v["source"] == "gsm"][:32] + [v for v in val if v["source"] == "math"][:32]
    out = []
    for e in ex:
        labels = torch.tensor(e["labels"])
        out.append((torch.tensor(e["input_ids"], dtype=torch.long), labels[1:] != -100))
    return out


def read_ckpts(run_dir):
    return {int(r['step']): r for r in csv.DictReader(open(Path(run_dir) / "checkpoints.csv"))}


TYPE1_SAME = ('model_name', 'dataset', 'dataset_config', 'num_steps', 'batch_size', 'seq_length', 'eval_frac', 'seed',
              'optimizer', 'lr_schedule', 'warmup_steps', 'grad_clip', 'weight_decay', 'muon_momentum', 'muon_ns_steps',
              'muon_scale')
SFT_SAME = ('model_name', 'n_train', 'n_val_per_source', 'max_length', 'batch_size', 'warmup_ratio', 'lr_schedule',
            'min_lr_ratio', 'grad_clip', 'weight_decay', 'muon_momentum', 'muon_ns_steps', 'muon_scale', 'seed',
            'split_seed', 'optimizer')


OPT_KEYS = ('optimizer', 'muon_momentum', 'muon_ns_steps', 'muon_scale')


def main(kind, pair_type, lora_dir, fft_dir, probe_ref_dir, output_dir, group_params, device, n_probe):
    """pair_type: lora_fft (a LoRA monitor run and the FFT run at its shadow lr, same optimizer); lora_fft_crossopt (LoRA
    vs FFT, different optimizers: a baseline); fft_fft_crossopt (two FFT runs, different optimizers, the first passed as
    lora_dir and used as side L; a baseline). probe_ref_dir: a LoRA monitor run whose monitor_val step-0 probe loss checks
    the probe; given exactly when pair_type is fft_fft_crossopt (otherwise lora_dir is that run)."""
    assert pair_type in ('lora_fft', 'lora_fft_crossopt', 'fft_fft_crossopt'), pair_type
    assert (probe_ref_dir is None) == (pair_type != 'fft_fft_crossopt'), (pair_type, probe_ref_dir)
    a_fft = pair_type == 'fft_fft_crossopt'
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent),
                    str(Path(__file__).resolve().parents[1] / "experiment_type_2")]
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from utils.model_utils import get_basemodel_loadstring
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    sL, sF = json.load(open(Path(lora_dir) / "spec.json")), json.load(open(Path(fft_dir) / "spec.json"))
    same = {'type1': TYPE1_SAME, 'sft': SFT_SAME}[kind]
    if pair_type != 'lora_fft':
        assert kind == 'type1', "cross-optimizer baselines are Type 1 only"
        assert sL['optimizer'] != sF['optimizer'], (sL['optimizer'], sF['optimizer'])
        same = tuple(k for k in same if k not in OPT_KEYS)
    for k in same:
        assert sL[k] == sF[k], f"spec {k}: L {sL[k]!r} vs F {sF[k]!r}"
    if kind == 'type1':
        assert sF['train_scope'] == 'linear'
        if a_fft:
            assert sL['train_scope'] == 'linear'
        else:
            assert sL['lora_type'] == 'default' and sL['peft_config_json'] == '{}'
            assert sL['target_modules'] == "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    else:
        assert sL['method'] == 'lora' and sF['method'] == 'fft' and sL['monitor'] == 1
    if pair_type == 'lora_fft':
        assert sL['shadow_lr'] == sF['lr'], f"FFT lr {sF['lr']} is not the LoRA run's shadow lr {sL['shadow_lr']}"
    scale = None if a_fft else sL['lora_alpha'] / sL['lora_rank']
    cL, cF = read_ckpts(lora_dir), read_ckpts(fft_dir)
    assert sorted(cL) == sorted(cF), f"checkpoint steps differ: {sorted(cL)} vs {sorted(cF)}"
    steps = sorted(cL)
    assert steps[0] == 0 and len(steps) == 15, steps

    # eager attention: deterministic float32 backward (training used the default attention in bf16)
    loadstring = get_basemodel_loadstring(sL['model_name'])
    model = AutoModelForCausalLM.from_pretrained(loadstring, device_map=device, torch_dtype=torch.float32,
                                                 attn_implementation="eager")
    tokenizer = AutoTokenizer.from_pretrained(loadstring)
    model.eval()
    params = dict(model.named_parameters())
    names = linear_names(len(model.model.layers))
    numel = {n: params[n].numel() for n in names}
    groups = make_groups(names, numel, group_params)
    print(f"{len(names)} matrices, {sum(numel.values()):,} parameters, {len(groups)} groups of <= {group_params:,}")
    W0 = {n: params[n].detach().clone() for n in names}

    if kind == 'type1':
        probe = build_val_probe_type1(sL, tokenizer, n_probe)
        assert all(len(s) == sL['seq_length'] for s in probe)
        probe = [(torch.tensor(s, dtype=torch.long), torch.ones(len(s) - 1, dtype=torch.bool)) for s in probe]
    else:
        probe = build_val_probe_sft(sL, tokenizer, n_probe)
    assert len(probe) == n_probe
    seqs = [(ids.to(device), tmask.to(device)) for ids, tmask in probe]
    n_tgt = torch.tensor([tmask.sum().item() for _, tmask in probe], dtype=torch.float64, device=device)
    assert (n_tgt > 0).all()
    w = n_tgt / n_tgt.sum()
    print(f"probe: {n_probe} sequences, {int(n_tgt.sum().item())} targets, lengths {min(len(i) for i, _ in probe)}-"
          f"{max(len(i) for i, _ in probe)}")
    ref = Path(probe_ref_dir if a_fft else lora_dir)
    if a_fft:
        for k in ('dataset', 'dataset_config', 'num_steps', 'batch_size', 'seq_length', 'eval_frac'):
            assert json.load(open(ref / "spec.json"))[k] == sL[k], f"probe_ref_dir spec {k} differs"
    val0 = next(r for r in csv.DictReader(open(ref / "monitor_val.csv")) if r['step'] == '0')

    rows, per_ckpt, G0, K0 = [], [], None, None
    for k in steps:
        ckL = torch.load(Path(lora_dir) / "checkpoints" / f"step{k:05d}.pt", map_location='cpu', mmap=True,
                         weights_only=False)
        ckF = torch.load(Path(fft_dir) / "checkpoints" / f"step{k:05d}.pt", map_location='cpu', mmap=True,
                         weights_only=False)
        assert ckL['step'] == ckF['step'] == k and ckL['tokens_seen'] == ckF['tokens_seen']
        if kind == 'type1':   # train_fft_baseline.py: a list in linear_names order
            assert len(ckF['master']) == len(names)
            master = dict(zip(names, ckF['master']))
        else:                 # train_sft.py: {name: fp32 weight}
            master = ckF['master']
            assert set(master) == set(names), sorted(set(master) ^ set(names))[:4]
        if a_fft:
            assert len(ckL['master']) == len(names)
            WL = {n: w.to(device) for n, w in zip(names, ckL['master'])}
        else:
            WL = lora_weights(ckL['adapter'], names, W0, scale)
        W = {'L': WL, 'F': {n: master[n].to(device) for n in names}}
        for n in names:
            assert W['F'][n].shape == W0[n].shape and W['F'][n].dtype == torch.float32, n
            assert W['L'][n].shape == W0[n].shape and W['L'][n].dtype == torch.float32, n
        if k == 0:
            for n in names:
                assert torch.equal(W['L'][n], W0[n]) and torch.equal(W['F'][n], W0[n]), f"k = 0: {n} is not W_0"
        wchg = {'w0': torch.stack([W0[n].double().square().sum() for n in names]).cpu(),
                'dL': torch.stack([(W['L'][n] - W0[n]).double().square().sum() for n in names]).cpu(),
                'dF': torch.stack([(W['F'][n] - W0[n]).double().square().sum() for n in names]).cpu()}
        st, G0 = checkpoint_stats(model, params, groups, W, w, seqs, G0)
        if k == 0:
            K0 = st['K_L']
            assert torch.equal(st['K_L'], st['K_F'])
            print(f"k = 0 probe loss {st['probe_loss_L']:.6f}; monitor_val probe_loss_val at step 0: "
                  f"{float(val0['probe_loss_val']):.6f}")
            assert abs(st['probe_loss_L'] - float(val0['probe_loss_val'])) < 1e-3 * abs(st['probe_loss_L'])
        g = global_values(st, K0, wchg)
        if k == 0:
            assert abs(g['cos_cross'] - 1.0) < 1e-6, g['cos_cross']
        row = {'step': k, 'tokens_seen': ckL['tokens_seen'], 'val_loss_L': float(cL[k]['val_loss']),
               'val_loss_F': float(cF[k]['val_loss']), **g}
        rows.append(row)
        per_ckpt.append({**{kk: v for kk, v in st.items()}, **wchg})
        print(" ".join(f"{kk} {v:.6g}" if isinstance(v, float) else f"{kk} {v}" for kk, v in row.items()), flush=True)
        del ckL, ckF, W
        with open(output_dir / "grad_alignment.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        torch.save({'names': names, 'steps': steps[:len(per_ckpt)], 'per_checkpoint': per_ckpt, 'K0': K0,
                    'lora_dir': str(lora_dir), 'fft_dir': str(fft_dir), 'pair_type': pair_type,
                    'probe_ref_dir': probe_ref_dir, 'scale': scale, 'n_probe': n_probe,
                    'probe_weights': w.cpu(), 'kind': kind},
                   output_dir / "grad_alignment.pt")
    json.dump({'kind': kind, 'pair_type': pair_type, 'lora_dir': str(lora_dir), 'fft_dir': str(fft_dir),
               'probe_ref_dir': probe_ref_dir, 'group_params': group_params, 'n_probe': n_probe,
               'device': device, 'groups': len(groups)}, open(output_dir / "spec.json", "w"), indent=2)
    print("GRAD ALIGNMENT DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, help="type1 or sft")
    ap.add_argument("--pair_type", required=True, help="lora_fft, lora_fft_crossopt or fft_fft_crossopt (see main)")
    ap.add_argument("--lora_dir", required=True, help="side L: the LoRA run (fft_fft_crossopt: the first FFT run)")
    ap.add_argument("--fft_dir", required=True)
    ap.add_argument("--probe_ref_dir", help="fft_fft_crossopt only: LoRA monitor run that checks the probe")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--group_params", type=int, required=True, help="most parameters per group of matrices")
    ap.add_argument("--device", required=True)
    ap.add_argument("--n_probe", type=int, required=True, help="validation probe size (64, the monitor_val set)")
    a = ap.parse_args()
    main(kind=a.kind, pair_type=a.pair_type, lora_dir=a.lora_dir, fft_dir=a.fft_dir, probe_ref_dir=a.probe_ref_dir,
         output_dir=a.output_dir, group_params=a.group_params, device=a.device, n_probe=a.n_probe)
