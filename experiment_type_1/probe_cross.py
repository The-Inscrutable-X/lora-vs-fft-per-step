"""Floors for the probe alignment numbers: what the LoRA-FFT gradient cross-cosine and
the kernel alignment look like when nothing is matched. CPU, float32, TF32 off; the 64-sequence validation probe of
grad_alignment.py; full-weight gradients of the 196 linear matrices.

--mode pair (a LoRA run and an FFT run, at checkpoints k): per run, the 64 per-sequence gradients g_i (sequence i's mean
target loss), one at a time. Exact: the probe gradient G = mean_i g_i (its cross-cosine checked against grad_alignment.py)
and the half gradients G_A = mean over sequences 1-32, G_B = over 33-64; reported the split-half cosines cos(G_L,A, G_F,B)
and cos(G_L,B, G_F,A) (different data), the matched halves cos(G_L,A, G_F,A) and cos(G_L,B, G_F,B), and the same-run
split halves cos(G_r,A, G_r,B). Sketched: every g_i is compressed to d = 2^22 numbers, S(g) = (sign * g) folded in blocks of
d and summed (sign = a fixed random +-1 vector, seed 0), so S(a) . S(b) is an unbiased estimate of a . b (error about
|a| |b| / sqrt(d) = |a| |b| / 2048). From the sketches: the 64 x 64 cross-cosine matrix C_ij = cos(g_L,i, g_F,j); its diagonal
mean (same sequence: grad_alignment's seq_cos_cross_mean, checked) and off-diagonal mean (different sequences: the floor);
the off-diagonal means within each run; the centred kernel alignments of the sketched Grams (checked against
grad_alignment's kernel columns). Sketch accuracy is reported as the worst |S(g_i)|^2 / |g_i|^2 - 1 and the half-cosine
sketch error.
--mode models: the per-sequence-gradient kernel (64 x 64 Gram, sketched) of the start model (Qwen3-0.6B), the same
architecture randomly initialised (from_config, torch seed 0) and Qwen3-0.6B-Base; centred kernel alignment of each pair
(the "unrelated features" and "different post-training" references).
Usage: probe_cross.py --mode pair --lora_dir <dir> --fft_dir <dir> --gradalign_dir <dir> --steps <k,...> --output_csv <file>
       --threads <int>
       probe_cross.py --mode models --lora_dir <a Phase A LoRA run, for the probe> --output_csv <file> --threads <int>
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import grad_alignment as ga
from lazy_rich import load_weights

D_SKETCH = 2 ** 22


def per_seq_sketches(model, plist, sign, ids_all):
    """Sketches (64, d) and exact squared norms (64,) of the per-sequence gradients; exact half gradients (mean over the first
    and second 32 sequences) and per-sequence losses."""
    n = ids_all.shape[0]
    S = torch.empty(n, D_SKETCH)
    sq = torch.empty(n, dtype=torch.float64)
    half = [torch.zeros(sign.numel()), torch.zeros(sign.numel())]
    losses = []
    for i in range(n):
        ids = ids_all[i:i + 1]
        loss = F.cross_entropy(model(input_ids=ids, use_cache=False).logits[0, :-1].float(), ids[0, 1:])
        g = torch.cat([x.reshape(-1) for x in torch.autograd.grad(loss, plist)])
        sq[i] = g.double().square().sum()
        half[i // (n // 2)] += g / (n // 2)
        S[i] = (g * sign).view(-1, D_SKETCH).sum(0)
        losses.append(loss.item())
        del g
    return S, sq, half, losses


def cos_matrix(Sa, Sb):
    return (Sa.double() @ Sb.double().T) / (Sa.double().norm(dim=1)[:, None] * Sb.double().norm(dim=1)[None, :])


def offdiag_mean(C):
    n = C.shape[0]
    return ((C.sum() - C.diagonal().sum()) / (n * n - n)).item()


def cos(a, b):
    return F.cosine_similarity(a.double(), b.double(), dim=0).item()


def setup(lora_dir, threads):
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from utils.model_utils import get_basemodel_loadstring
    sL = json.load(open(Path(lora_dir) / "spec.json"))
    loadstring = get_basemodel_loadstring(sL['model_name'])
    model = AutoModelForCausalLM.from_pretrained(loadstring, dtype=torch.float32, attn_implementation="eager")
    tokenizer = AutoTokenizer.from_pretrained(loadstring)
    probe = ga.build_val_probe_type1(sL, tokenizer, 64)
    assert len(probe) == 64 and all(len(s) == sL['seq_length'] for s in probe)
    names = ga.linear_names(len(model.model.layers))
    numel = sum(dict(model.named_parameters())[n].numel() for n in names)
    assert numel % D_SKETCH == 0, numel
    sign = torch.randint(0, 2, (numel,), generator=torch.Generator().manual_seed(0)).float() * 2 - 1
    return sL, model, loadstring, names, torch.tensor(probe, dtype=torch.long), sign


def prep(model, names):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    params = dict(model.named_parameters())
    for n in names:
        params[n].requires_grad_(True)
    return params, [params[n] for n in names]


def main_pair(lora_dir, fft_dir, gradalign_dir, steps, output_csv, threads):
    sL, model, _, names, ids_all, sign = setup(lora_dir, threads)
    sF = json.load(open(Path(fft_dir) / "spec.json"))
    for key in ga.TYPE1_SAME:
        assert sL[key] == sF[key], f"spec {key}: L {sL[key]!r} vs F {sF[key]!r}"
    ga_spec = json.load(open(Path(gradalign_dir) / "spec.json"))
    assert Path(ga_spec['lora_dir']).name == Path(lora_dir).name and Path(ga_spec['fft_dir']).name == Path(fft_dir).name
    ga_rows = {int(r['step']): r for r in csv.DictReader(open(Path(gradalign_dir) / "grad_alignment.csv"))}
    params, plist = prep(model, names)
    W0 = {n: params[n].detach().clone() for n in names}
    scale = sL['lora_alpha'] / sL['lora_rank']
    out_pt = Path(output_csv).with_suffix('.pt')
    print(f"pair {Path(lora_dir).name} / {Path(fft_dir).name}; steps {steps}; sketch d = {D_SKETCH}", flush=True)
    fields = ['step', 'cos_cross_exact', 'cos_cross_gradalign', 'half_LA_FB', 'half_LB_FA', 'half_LA_FA', 'half_LB_FB',
              'half_LA_LB', 'half_FA_FB', 'seq_diag_mean', 'seq_diag_min', 'seq_cos_cross_mean_gradalign', 'seq_offdiag_mean',
              'seq_offdiag_std', 'seq_offdiag_L', 'seq_offdiag_F', 'kernel_align_L_F', 'kernel_align_L_F_gradalign',
              'kernel_align_L_0', 'kernel_align_L_0_gradalign', 'kernel_align_F_0', 'kernel_align_F_0_gradalign',
              'sketch_norm_err', 'sketch_half_err', 'probe_loss_L', 'probe_loss_F', 'seconds']
    saved, K0 = {}, None
    with open(output_csv, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        for k in steps:
            t = time.time()
            S, sq, H, loss = {}, {}, {}, {}
            for side, d in (('L', lora_dir), ('F', fft_dir)):
                Wk, _ = load_weights(d, side, k, names, W0, scale if side == 'L' else None)
                ga.set_weights(params, Wk)
                del Wk
                S[side], sq[side], H[side], loss[side] = per_seq_sketches(model, plist, sign, ids_all)
            ga.set_weights(params, W0)
            gr = ga_rows[k]
            row = {'step': k, 'seconds': None}
            row['cos_cross_exact'] = cos(H['L'][0] + H['L'][1], H['F'][0] + H['F'][1])
            row['cos_cross_gradalign'] = float(gr['cos_cross'])
            assert abs(row['cos_cross_exact'] - row['cos_cross_gradalign']) < 2e-3, row
            row['half_LA_FB'], row['half_LB_FA'] = cos(H['L'][0], H['F'][1]), cos(H['L'][1], H['F'][0])
            row['half_LA_FA'], row['half_LB_FB'] = cos(H['L'][0], H['F'][0]), cos(H['L'][1], H['F'][1])
            row['half_LA_LB'], row['half_FA_FB'] = cos(H['L'][0], H['L'][1]), cos(H['F'][0], H['F'][1])
            C = cos_matrix(S['L'], S['F'])
            row['seq_diag_mean'], row['seq_diag_min'] = C.diagonal().mean().item(), C.diagonal().min().item()
            row['seq_cos_cross_mean_gradalign'] = float(gr['seq_cos_cross_mean'])
            off = C[~torch.eye(64, dtype=torch.bool)]
            row['seq_offdiag_mean'], row['seq_offdiag_std'] = off.mean().item(), off.std().item()
            row['seq_offdiag_L'] = offdiag_mean(cos_matrix(S['L'], S['L']))
            row['seq_offdiag_F'] = offdiag_mean(cos_matrix(S['F'], S['F']))
            K = {s: S[s].double() @ S[s].double().T for s in ('L', 'F')}
            if k == 0:
                assert torch.equal(S['L'], S['F']), "k = 0: LoRA and FFT per-sequence gradients differ"
                K0 = K['L']
            assert K0 is not None, "step 0 must come first (the kernel reference)"
            for col, a, b in (('kernel_align_L_F', K['L'], K['F']), ('kernel_align_L_0', K['L'], K0), ('kernel_align_F_0', K['F'], K0)):
                row[col] = ga.centred_alignment(a, b)
                row[col + '_gradalign'] = float(gr[col])
            row['sketch_norm_err'] = max((S[s].double().square().sum(1) / sq[s] - 1).abs().max().item() for s in ('L', 'F'))
            sk_half = cos_matrix(S['L'][:32].sum(0, keepdim=True), S['F'][32:].sum(0, keepdim=True)).item()
            row['sketch_half_err'] = abs(sk_half - row['half_LA_FB'])
            row['probe_loss_L'], row['probe_loss_F'] = sum(loss['L']) / 64, sum(loss['F']) / 64
            row['seconds'] = time.time() - t
            wr.writerow(row)
            fh.flush()
            saved[k] = {'C_LF': C.float(), 'K_L': K['L'], 'K_F': K['F'], 'sq_L': sq['L'], 'sq_F': sq['F']}
            torch.save(saved, out_pt)
            print(f"step {k}: cos_cross {row['cos_cross_exact']:.4f} (gradalign {row['cos_cross_gradalign']:.4f}) | split half "
                  f"{row['half_LA_FB']:.4f} / {row['half_LB_FA']:.4f}, matched halves {row['half_LA_FA']:.4f} / {row['half_LB_FB']:.4f}, "
                  f"same-run halves L {row['half_LA_LB']:.4f} F {row['half_FA_FB']:.4f} | per-seq diag {row['seq_diag_mean']:.4f} "
                  f"(gradalign {row['seq_cos_cross_mean_gradalign']:.4f}) off-diag {row['seq_offdiag_mean']:.4f} +- "
                  f"{row['seq_offdiag_std']:.4f} | kernel L-F {row['kernel_align_L_F']:.4f} ({row['kernel_align_L_F_gradalign']:.4f}) "
                  f"L-0 {row['kernel_align_L_0']:.4f} ({row['kernel_align_L_0_gradalign']:.4f}) | sketch err norm "
                  f"{row['sketch_norm_err']:.1e} half {row['sketch_half_err']:.1e} | {row['seconds']:.0f} s", flush=True)
    print("PROBE CROSS DONE")


def main_models(lora_dir, output_csv, threads):
    from transformers import AutoConfig, AutoModelForCausalLM
    sL, model, loadstring, names, ids_all, sign = setup(lora_dir, threads)
    assert loadstring == "Qwen/Qwen3-0.6B", loadstring
    S, Ks, losses = {}, {}, {}
    for tag in ('start', 'random_init', 'base'):
        t = time.time()
        if tag == 'random_init':
            torch.manual_seed(0)
            model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(loadstring), dtype=torch.float32,
                                                     attn_implementation="eager")
        if tag == 'base':
            model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=torch.float32, attn_implementation="eager")
        _, plist = prep(model, names)
        S[tag], _, _, losses[tag] = per_seq_sketches(model, plist, sign, ids_all)
        Ks[tag] = S[tag].double() @ S[tag].double().T
        print(f"{tag}: probe loss {sum(losses[tag]) / 64:.4f}, {time.time() - t:.0f} s", flush=True)
    rows = []
    for a, b in (('start', 'random_init'), ('start', 'base'), ('random_init', 'base')):
        rows.append({'model_a': a, 'model_b': b, 'kernel_align': ga.centred_alignment(Ks[a], Ks[b]),
                     'seq_offdiag_a': offdiag_mean(cos_matrix(S[a], S[a])), 'seq_offdiag_b': offdiag_mean(cos_matrix(S[b], S[b])),
                     'probe_loss_a': sum(losses[a]) / 64, 'probe_loss_b': sum(losses[b]) / 64})
        print(rows[-1], flush=True)
    with open(output_csv, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    torch.save(Ks, Path(output_csv).with_suffix('.pt'))
    print("PROBE CROSS DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["pair", "models"])
    ap.add_argument("--lora_dir", required=True)
    ap.add_argument("--fft_dir")
    ap.add_argument("--gradalign_dir")
    ap.add_argument("--steps", help="comma-separated checkpoint steps, starting with 0 (pair mode)")
    ap.add_argument("--output_csv", required=True)
    ap.add_argument("--threads", type=int, required=True)
    a = ap.parse_args()
    if a.mode == "pair":
        main_pair(lora_dir=a.lora_dir, fft_dir=a.fft_dir, gradalign_dir=a.gradalign_dir,
                  steps=[int(s) for s in a.steps.split(',')], output_csv=a.output_csv, threads=a.threads)
    else:
        main_models(lora_dir=a.lora_dir, output_csv=a.output_csv, threads=a.threads)
