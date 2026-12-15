"""Data-point-dependent step alignment between a LoRA monitor run's shadow step and the paired FFT run's step.

At each of the 15 checkpoints k of a Phase A pair (LoRA type1b monitor v2 run, FFT train_fft_baseline run at the LoRA run's
shadow lr, same optimizer, same data order), on data x, over the 196 linear matrices, float32, TF32 off, deterministic:
  Δ_sh(k, x): the monitor's shadow step. Full-weight gradient G_L of x's token-mean loss at the LoRA run's effective weights
      W_0 + s B_k A_k; the monitor's all-layer float32 shadow optimizer (ck['monitor']['shadow_opt'], the state behind every
      shadow metric on the page; ck['shadow_opt64'] is only the 3-layer float64 check copy) loaded into fresh zero
      parameters, stepped once at the shadow lr with that gradient (clip_coef 1: the monitor runs never clip); the step is
      the parameters after the step, exactly as UpdateMonitor.before_step does (weight decay 0, asserted).
  Δ_F(k, x): the step train_fft_baseline.py takes at checkpoint k: gradient G_F at bf16(master) (its training forward runs
      on the bf16 params, which are the rounded fp32 masters), applied by its optimizer to the fp32 master state (ck['optimizer']) at its lr, no clipping and weight decay 0
      (asserted), so the step does not depend on the weights and is taken the same way on zero parameters; checked once
      (first k > 0) against new − old on copies of the masters. Extra columns (*_fm): the same with the gradient at the fp32
      masters themselves (the first version of this script, and the point grad_alignment.py's cos_cross uses).
  x: 'next' = the training sequence both runs train on right after checkpoint k (batch 1, step k + 1; the same sequence for
      both runs: same packing and seed-(seed+1) shuffle, asserted through each run's logged loss of that step); none after
      the last checkpoint. 'val' = the first 64 validation sequences (the monitor_val / grad_alignment probe) as one batch,
      token-mean loss over all of them (micro-batches of --micro_batch, summed).
  Gradients are float32 computations (training computed them in bf16) at those weights: W_0 + s B_k A_k for LoRA (W_0 is
  bf16-exact; LoRA's forward does not round the sum), bf16(master) for FFT. cos_gradF_master_vs_bf16w = cos(G_F, G_F_fm).
Outputs (per k, x): cos(Δ_sh, Δ_F) over the 196 matrices concatenated; the per-matrix cosine's quartiles over all matrices and
per type; ‖Δ_sh‖/‖Δ_F‖ (global, and the per-matrix median); cos(G_L, G_F) (global, per-matrix median): the fresh-gradient part,
without the optimizer states. step_alignment.csv, step_alignment.pt (per-matrix values).
Checks (asserts): k = 0 gradients bit-identical and Δ_sh = Δ_F (cos 1, ratio 1); the monitor's per-matrix order (its
monitor_layers layer names); per-matrix ‖Δ_sh‖ on 'next' vs the monitor's logged norm_sh at step k + 1 (bf16 vs float32
gradients: median rel err < 5e-2; a wrong order or state is off by far more); the 'next' losses vs the runs' logged step-(k+1) losses; the 'val' LoRA loss vs monitor_val
probe_loss_val; cos(G_L, G_F_fm) on 'val' vs grad_alignment.csv cos_cross.
Usage: step_alignment.py --lora_dir <dir> --fft_dir <dir> --gradalign_dir <dir> --output_dir <dir> --device cuda
       --micro_batch 8"""
import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import grad_alignment as ga
from train_batch_cos import build_train_ids
from type1b_effective_updates import make_optimizer

TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def batch_grad(model, params, names, W, ids, micro_batch):
    """{name: gradient} of the token-mean next-token loss of ids (n, T) at weights W, and the loss."""
    ga.set_weights(params, W)
    n_tok = ids.shape[0] * (ids.shape[1] - 1)
    plist = [params[n] for n in names]
    G = {n: torch.zeros_like(params[n]) for n in names}
    tot = 0.0
    for chunk in ids.split(micro_batch):
        logits = model(input_ids=chunk, use_cache=False).logits[:, :-1].float()
        l = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), chunk[:, 1:].reshape(-1), reduction='sum')
        for n, g in zip(names, torch.autograd.grad(l / n_tok, plist)):
            G[n] += g
        tot += l.item()
        del logits, l
    return G, tot / n_tok


def fresh(state):
    """A copy of an optimizer state dict that opt.step() cannot change: load_state_dict keeps AdamW's CPU 'step' tensors as
    given (it copies only what it moves to the parameters' device) and step() increments them in place, so a second load of
    the same checkpoint state would see step k + 1. The other entries are copied to the GPU by the load."""
    return {'state': {i: {kk: (v.clone() if kk == 'step' else v) for kk, v in st.items()}
                      for i, st in state['state'].items()},
            'param_groups': [dict(g) for g in state['param_groups']]}


def opt_step(spec_opt, state, lr, order, G, shapes, device):
    """The step the optimizer described by spec_opt (dict: optimizer, weight_decay, muon_*) takes from `state` with gradients
    G (in `order`) at lr, on zero parameters: with weight decay 0 the step does not depend on the weights."""
    ps = [torch.nn.Parameter(torch.zeros(shapes[n], dtype=torch.float32, device=device)) for n in order]
    opt = make_optimizer([{"params": ps, "lr": lr}], spec_opt['optimizer'], spec_opt['weight_decay'],
                         spec_opt['muon_momentum'], spec_opt['muon_ns_steps'], spec_opt['muon_scale'])
    opt.load_state_dict(fresh(state))
    assert len(opt.param_groups) == 1
    # the saved lr is whatever the group held at save time (the monitor's shadow: the LoRA lr at k = 0, as built; it sets
    # the shadow lr just before each step), so set it as the run did
    opt.param_groups[0]['lr'] = lr
    for p, n in zip(ps, order):
        p.grad = G[n]
    opt.step()
    out = {n: p.detach() for p, n in zip(ps, order)}
    del opt
    return out


def stats(A, B, names):
    """Global cosine, norm ratio ‖A‖/‖B‖, per-matrix cosines and ratios over names."""
    dot = torch.stack([(A[n].double() * B[n].double()).sum() for n in names])
    aa = torch.stack([A[n].double().square().sum() for n in names])
    bb = torch.stack([B[n].double().square().sum() for n in names])
    return {'cos': (dot.sum() / (aa.sum() * bb.sum()).sqrt()).item(), 'ratio': (aa.sum() / bb.sum()).sqrt().item(),
            'cos_m': (dot / (aa * bb).sqrt()).cpu().numpy(), 'ratio_m': (aa / bb).sqrt().cpu().numpy(),
            'norm_a_m': aa.sqrt().cpu().numpy(), 'norm_a': aa.sum().sqrt().item(), 'norm_b': bb.sum().sqrt().item()}


def main(lora_dir, fft_dir, gradalign_dir, output_dir, device, micro_batch):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from utils.model_utils import get_basemodel_loadstring
    lora_dir, fft_dir, output_dir = Path(lora_dir), Path(fft_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    sL, sF = json.load(open(lora_dir / "spec.json")), json.load(open(fft_dir / "spec.json"))
    for k in ga.TYPE1_SAME:
        assert sL[k] == sF[k], f"spec {k}: L {sL[k]!r} vs F {sF[k]!r}"
    assert sF['train_scope'] == 'linear' and sL['lora_type'] == 'default' and sL['monitor'] and sL['shadow_fft']
    assert sL['target_modules'] == "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    assert sL['shadow_lr'] == sF['lr'], (sL['shadow_lr'], sF['lr'])
    assert sL['batch_size'] == 1 and sL['lr_schedule'] == 'constant' and sL['warmup_steps'] == 0
    assert sL['weight_decay'] == 0 and sL['grad_clip'] == 0 and sF['weight_decay'] == 0 and sF['grad_clip'] == 0
    scale = sL['lora_alpha'] / sL['lora_rank']
    cL, cF = ga.read_ckpts(lora_dir), ga.read_ckpts(fft_dir)
    assert sorted(cL) == sorted(cF) and len(cL) == 15
    steps = sorted(cL)

    loadstring = get_basemodel_loadstring(sL['model_name'])
    model = AutoModelForCausalLM.from_pretrained(loadstring, device_map=device, torch_dtype=torch.float32,
                                                 attn_implementation="eager")
    tokenizer = AutoTokenizer.from_pretrained(loadstring)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    params = dict(model.named_parameters())
    L = len(model.model.layers)
    names = ga.linear_names(L)                              # train_fft_baseline.py's master order
    for n in names:
        params[n].requires_grad_(True)
    shapes = {n: tuple(params[n].shape) for n in names}
    ltype = [n.split(".")[-2] for n in names]
    W0 = {n: params[n].detach().clone() for n in names}
    # the monitor's matrix order (UpdateMonitor groups adapted layers by type, in module order): from its own chunk files
    ch = torch.load(sorted(lora_dir.glob("monitor_layers/chunk_*.pt"))[0], weights_only=False)
    mon_order = [n + ".weight" for n in ch['layer_names']]
    assert sorted(mon_order) == sorted(names) and mon_order == [f"model.layers.{i}.{m}.weight" for m in ga.LINEAR
                                                                  for i in range(L)], mon_order[:3]
    chunk_files = sorted(lora_dir.glob("monitor_layers/chunk_*.pt"))
    mon_norm_sh = {}   # step -> per-matrix norm_sh in mon_order
    for f in chunk_files:
        c = torch.load(f, weights_only=False)
        j = c['metric_names'].index('norm_sh')
        for s_i, s in enumerate(c['steps'].tolist()):
            if s - 1 in cL:
                mon_norm_sh[s] = c['values'][s_i, :, j].double().numpy()
    del ch

    val = torch.tensor(ga.build_val_probe_type1(sL, tokenizer, 64), dtype=torch.long, device=device)
    train_ids = build_train_ids(sL, tokenizer)
    gl_rows = {int(r['step']): r for r in csv.DictReader(open(lora_dir / "monitor_global.csv"))}
    fm_rows = {int(r['step']): r for r in csv.DictReader(open(fft_dir / "metrics.csv"))}
    mval = {int(r['step']): r for r in csv.DictReader(open(lora_dir / "monitor_val.csv"))}
    garow = {int(r['step']): r for r in csv.DictReader(open(Path(gradalign_dir) / "grad_alignment.csv"))}
    assert json.load(open(Path(gradalign_dir) / "spec.json"))['lora_dir'].rstrip('/').endswith(lora_dir.name)

    rows, per = [], []
    checked_copies = False
    for k in steps:
        ckL = torch.load(lora_dir / "checkpoints" / f"step{k:05d}.pt", map_location='cpu', mmap=True, weights_only=False)
        ckF = torch.load(fft_dir / "checkpoints" / f"step{k:05d}.pt", map_location='cpu', mmap=True, weights_only=False)
        assert ckL['step'] == ckF['step'] == k
        WL = ga.lora_weights(ckL['adapter'], names, {n: W0[n] for n in names}, scale)
        assert len(ckF['master']) == len(names)
        WF = {n: m.to(device) for n, m in zip(names, ckF['master'])}
        st_sh, st_F = ckL['monitor']['shadow_opt'], ckF['optimizer']
        for st in (st_sh, st_F):
            assert all(v['step'] == k for v in st['state'].values() if 'step' in v), k
            assert len(st['state']) == (0 if k == 0 else (len(names) if sL['optimizer'] != 'sgd' else 0)), (k, len(st['state']))
        xs = [('val', val)] + ([('next', torch.tensor([train_ids[k]], dtype=torch.long, device=device))] if k < sL['num_steps'] else [])
        for xname, ids in xs:
            GL, lossL = batch_grad(model, params, names, WL, ids, micro_batch)
            GF, lossF = batch_grad(model, params, names, {n: WF[n].bfloat16().float() for n in names}, ids, micro_batch)
            GFm, lossFm = batch_grad(model, params, names, WF, ids, micro_batch)
            D_sh = opt_step(sL, st_sh, sL['shadow_lr'], mon_order, GL, shapes, device)
            D_F = opt_step(sF, st_F, sF['lr'], names, GF, shapes, device)
            D_Fm = opt_step(sF, st_F, sF['lr'], names, GFm, shapes, device)
            sD, sG = stats(D_sh, D_F, names), stats(GL, GF, names)
            sDm, sGm = stats(D_sh, D_Fm, names), stats(GL, GFm, names)
            cos_Fb = stats(GFm, GF, names)['cos']
            del GFm, D_Fm
            if k == 0:
                assert all(torch.equal(GL[n], GF[n]) for n in names), "k = 0: gradients differ"
                assert abs(sD['cos'] - 1) < 1e-6 and abs(sD['ratio'] - 1) < 1e-6, (sD['cos'], sD['ratio'])
            if xname == 'next':
                # the batch: each run's logged loss of step k + 1 (bf16 training forward) vs ours (float32)
                lL, lF = float(gl_rows[k + 1]['lora_loss']), float(fm_rows[k + 1]['loss'])
                print(f"  k {k} next: FFT loss at bf16(master) {lossF:.4f}, at master {lossFm:.4f}, logged {lF:.4f}; "
                      f"cos(G_F at bf16(master), at master) {cos_Fb:.6f}")
                assert abs(lossL - lL) < 2e-2 and abs(lossF - lF) < 2e-2, (k, lossL, lL, lossF, lF)
                # the shadow state and its order: per-matrix ‖Δ_sh‖ vs the monitor's norm_sh at step k + 1
                ours = np.array([D_sh[n].double().norm().item() for n in mon_order])
                rel = np.abs(ours - mon_norm_sh[k + 1]) / mon_norm_sh[k + 1]
                print(f"  k {k} next: loss L {lossL:.4f} (logged {lL:.4f})  F {lossF:.4f} (logged {lF:.4f}); "
                      f"‖Δ_sh‖ per matrix vs monitor norm_sh: median rel err {np.median(rel):.2e}, max {rel.max():.2e}")
                assert np.median(rel) < 5e-2, (k, np.median(rel))
                if k > 0 and not checked_copies:
                    # Δ_F once more as new − old on copies of the masters (the real step); weight decay 0 makes them equal
                    ps = [torch.nn.Parameter(WF[n].clone()) for n in names]
                    opt = make_optimizer([{"params": ps, "lr": sF['lr']}], sF['optimizer'], sF['weight_decay'],
                                         sF['muon_momentum'], sF['muon_ns_steps'], sF['muon_scale'])
                    opt.load_state_dict(fresh(st_F))
                    opt.param_groups[0]['lr'] = sF['lr']
                    for p, n in zip(ps, names):
                        p.grad = GF[n]
                    opt.step()
                    D_copy = {n: (p.detach() - WF[n]) for p, n in zip(ps, names)}
                    sc = stats(D_copy, D_F, names)
                    print(f"  k {k}: Δ_F as new − old on master copies vs on zeros: cos {sc['cos']:.8f} ratio {sc['ratio']:.6f}")
                    assert sc['cos'] > 0.999 and abs(sc['ratio'] - 1) < 1e-3, (sc['cos'], sc['ratio'])
                    del ps, opt, D_copy
                    checked_copies = True
            else:
                if k < sL['num_steps']:   # monitor_val.csv has no row for the last step
                    assert abs(lossL - float(mval[k]['probe_loss_val'])) < 1e-3 * lossL, (k, lossL, mval[k]['probe_loss_val'])
                assert abs(sGm['cos'] - float(garow[k]['cos_cross'])) < 2e-3, (k, sGm['cos'], garow[k]['cos_cross'])
            row = {'step': k, 'x': xname, 'loss_L': lossL, 'loss_F': lossF,
                   'loss_L_logged': lL if xname == 'next' else float('nan'),
                   'loss_F_logged': lF if xname == 'next' else float('nan'),
                   'loss_F_fm': lossFm, 'cos_gradF_master_vs_bf16w': cos_Fb,
                   'cos_step_fm': sDm['cos'], 'ratio_step_fm': sDm['ratio'],
                   'cos_step_fm_all_med': float(np.median(sDm['cos_m'])),
                   'cos_grad_fm': sGm['cos'], 'cos_grad_fm_med': float(np.median(sGm['cos_m'])),
                   'cos_step': sD['cos'], 'ratio_step': sD['ratio'], 'norm_sh': sD['norm_a'], 'norm_F': sD['norm_b'],
                   'ratio_step_med': float(np.median(sD['ratio_m'])),
                   'cos_grad': sG['cos'], 'cos_grad_med': float(np.median(sG['cos_m'])),
                   'gnorm_L': sG['norm_a'], 'gnorm_F': sG['norm_b']}
            for t in ["all"] + TYPES:
                sel = [i for i, tt in enumerate(ltype) if t == "all" or tt == t]
                q = np.percentile(sD['cos_m'][sel], [25, 50, 75])
                row.update({f'cos_step_{t}_q25': q[0], f'cos_step_{t}_med': q[1], f'cos_step_{t}_q75': q[2]})
            rows.append(row)
            per.append({'step': k, 'x': xname, 'cos_step': sD['cos_m'], 'ratio_step': sD['ratio_m'],
                        'cos_grad': sG['cos_m'], 'norm_sh': sD['norm_a_m']})
            print(f"k {k} {xname}: cos(Δ_sh, Δ_F) {sD['cos']:.4f} (per-matrix median {row['cos_step_all_med']:.4f})  "
                  f"‖Δ_sh‖/‖Δ_F‖ {sD['ratio']:.4f}  cos(G_L, G_F) {sG['cos']:.4f};  at fp32 master: cos step "
                  f"{sDm['cos']:.4f}, cos grad {sGm['cos']:.4f}", flush=True)
            del GL, GF, D_sh, D_F
        del ckL, ckF, WL, WF
        with open(output_dir / "step_alignment.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        torch.save({'names': names, 'per': per}, output_dir / "step_alignment.pt")
    json.dump({'lora_dir': str(lora_dir), 'fft_dir': str(fft_dir), 'gradalign_dir': str(gradalign_dir),
               'device': device, 'micro_batch': micro_batch}, open(output_dir / "spec.json", "w"), indent=2)
    print("STEP ALIGNMENT DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora_dir", required=True)
    ap.add_argument("--fft_dir", required=True)
    ap.add_argument("--gradalign_dir", required=True, help="the pair's grad_alignment.py output (cos_cross check on val)")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--micro_batch", type=int, required=True)
    a = ap.parse_args()
    main(lora_dir=a.lora_dir, fft_dir=a.fft_dir, gradalign_dir=a.gradalign_dir, output_dir=a.output_dir, device=a.device,
         micro_batch=a.micro_batch)
