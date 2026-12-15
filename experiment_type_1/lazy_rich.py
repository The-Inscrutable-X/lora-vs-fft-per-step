"""Direct lazy-vs-rich test for the Phase A pairs: is training close to its first-order
expansion around W_0, and does the frozen Jacobian J_0 with each checkpoint's residuals explain the LoRA-FFT gradient
alignment? CPU, float32, TF32 off; the 64-sequence validation probe and checkpoint loading of grad_alignment.py.

Per run r (LoRA at its effective weights W_0 + s B_k A_k; FFT at its master weights) and checkpoint k, Delta_k = W_k - W_0
over the 196 linear matrices, on the probe's target positions (N tokens):
  (1) z0 = logits at W_0, z_k = logits at W_k, z_lin = z0 + J_0 Delta_k (torch.func.jvp at W_0).
      nonlin_frac = ||z_k - z_lin|| / ||z_k - z0||; jvp_ratio = ||J_0 Delta_k|| / ||z_k - z0||;
      L0, L_k, L_lin = token-mean cross-entropy of z0, z_k, z_lin; linear_share = (L0 - L_lin) / (L0 - L_k).
  (2) g_k = gradient of the probe loss at W_k (the 196 matrices); g_k_lazy = J_0^T r_k, the gradient at W_0 of
      sum stopgrad(softmax(z_k) - onehot) . z(W_0) / N. cos(g_k, g_k_lazy); per checkpoint also the cross-cosines
      cos(g_L, g_F) (the real cos_cross; checked against grad_alignment.py's value) and cos(g_L_lazy, g_F_lazy).
Logits are never held for the whole probe: norms and losses are accumulated per micro-batch.
--check: k = 0 (Delta = 0, g_0_lazy = g_0) and jvp against a central finite difference, then stops.
Usage: lazy_rich.py --lora_dir <dir> --fft_dir <dir> --gradalign_dir <dir> --steps <k,k,...|all> --output_csv <file>
       --micro_batch <int> --threads <int> [--check]
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.func import functional_call, jvp

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import grad_alignment as ga


def load_weights(run_dir, kind_side, k, names, W0, scale):
    """W_k of one run: 'L' = LoRA monitor run (W_0 + s B A), 'F' = FFT checkpoint run (master list)."""
    ck = torch.load(Path(run_dir) / "checkpoints" / f"step{k:05d}.pt", map_location='cpu', mmap=True, weights_only=False)
    assert ck['step'] == k
    if kind_side == 'L':
        W = ga.lora_weights(ck['adapter'], names, W0, scale)
    else:
        assert len(ck['master']) == len(names)
        W = dict(zip(names, ck['master']))
    for n in names:
        assert W[n].dtype == torch.float32 and W[n].shape == W0[n].shape, n
    return {n: W[n].contiguous() for n in names}, ck['tokens_seen']


def logits_of(model, ids):
    return model(input_ids=ids, use_cache=False).logits[:, :-1].float()


def ce_sum(z, ids):
    return F.cross_entropy(z.reshape(-1, z.shape[-1]), ids[:, 1:].reshape(-1), reduction='sum')


def flat_add(buf, grads, offsets):
    for g, (a, b) in zip(grads, offsets):
        buf[a:b] += g.reshape(-1)


def run_side(model, params, names, offsets, W0, Wk, batches, n_tok):
    """(1) and (2) for one run at one checkpoint. Returns the scalars and the two flat gradients."""
    numel = offsets[-1][1]
    g, g_lazy = torch.zeros(numel), torch.zeros(numel)
    D = {n: Wk[n] - W0[n] for n in names}
    acc = dict(nl=0.0, dz=0.0, jv=0.0, L0=0.0, Lk=0.0, Llin=0.0, z0diff=0.0)
    plist = [params[n] for n in names]

    def f(*ws):
        return functional_call(model, dict(zip(names, ws)), (), {'input_ids': ids, 'use_cache': False}).logits[:, :-1].float()

    for ids in batches:
        with torch.no_grad():
            z0, jz = jvp(f, tuple(W0[n] for n in names), tuple(D[n] for n in names))
        ga.set_weights(params, Wk)
        zk = logits_of(model, ids)
        lk = ce_sum(zk, ids)
        flat_add(g, torch.autograd.grad(lk / n_tok, plist), offsets)
        zk = zk.detach()
        with torch.no_grad():
            r = torch.softmax(zk, -1)
            r.view(-1, r.shape[-1])[torch.arange(r.shape[0] * r.shape[1]), ids[:, 1:].reshape(-1)] -= 1.0
            r /= n_tok
            zlin = z0 + jz
            acc['nl'] += (zk - zlin).double().square().sum().item()
            acc['dz'] += (zk - z0).double().square().sum().item()
            acc['jv'] += jz.double().square().sum().item()
            acc['L0'] += ce_sum(z0, ids).item()
            acc['Lk'] += lk.item()
            acc['Llin'] += ce_sum(zlin, ids).item()
        del zlin, jz
        ga.set_weights(params, W0)
        z0b = logits_of(model, ids)
        acc['z0diff'] = max(acc['z0diff'], ((z0b.detach() - z0).norm() / z0.norm()).item())
        flat_add(g_lazy, torch.autograd.grad((r * z0b).sum(), plist), offsets)
        del z0b, z0, zk, r
    out = {'nonlin_frac': (acc['nl'] / acc['dz']) ** 0.5 if acc['dz'] > 0 else float('nan'),
           'jvp_ratio': (acc['jv'] / acc['dz']) ** 0.5 if acc['dz'] > 0 else float('nan'),
           'L0': acc['L0'] / n_tok, 'Lk': acc['Lk'] / n_tok, 'Llin': acc['Llin'] / n_tok,
           'z0_functional_vs_module': acc['z0diff']}
    dL = out['L0'] - out['Lk']
    out['linear_share'] = (out['L0'] - out['Llin']) / dL if dL != 0 else float('nan')
    out['cos_g_lazy'] = F.cosine_similarity(g.double(), g_lazy.double(), dim=0).item()
    out['gnorm'], out['gnorm_lazy'] = g.norm().item(), g_lazy.norm().item()
    return out, g, g_lazy


def main(lora_dir, fft_dir, gradalign_dir, steps, output_csv, micro_batch, threads, check):
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from utils.model_utils import get_basemodel_loadstring
    sL, sF = json.load(open(Path(lora_dir) / "spec.json")), json.load(open(Path(fft_dir) / "spec.json"))
    for k in ga.TYPE1_SAME:
        assert sL[k] == sF[k], f"spec {k}: L {sL[k]!r} vs F {sF[k]!r}"
    assert sL['batch_size'] == 1 and sL['shadow_lr'] == sF['lr'], "Phase A pairs only"
    ga_spec = json.load(open(Path(gradalign_dir) / "spec.json"))
    assert Path(ga_spec['lora_dir']).name == Path(lora_dir).name and Path(ga_spec['fft_dir']).name == Path(fft_dir).name
    ga_rows = {int(r['step']): r for r in csv.DictReader(open(Path(gradalign_dir) / "grad_alignment.csv"))}
    scale = sL['lora_alpha'] / sL['lora_rank']
    all_steps = sorted(ga.read_ckpts(lora_dir))
    assert all_steps == sorted(ga.read_ckpts(fft_dir)) and len(all_steps) == 15 and all_steps[0] == 0
    steps = all_steps if steps == 'all' else [int(s) for s in steps.split(',')]
    assert set(steps) <= set(all_steps), steps

    loadstring = get_basemodel_loadstring(sL['model_name'])
    model = AutoModelForCausalLM.from_pretrained(loadstring, dtype=torch.float32, attn_implementation="eager")
    tokenizer = AutoTokenizer.from_pretrained(loadstring)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    params = dict(model.named_parameters())
    names = ga.linear_names(len(model.model.layers))
    for n in names:
        params[n].requires_grad_(True)
    offsets, a = [], 0
    for n in names:
        offsets.append((a, a + params[n].numel()))
        a += params[n].numel()
    W0 = {n: params[n].detach().clone() for n in names}
    probe = ga.build_val_probe_type1(sL, tokenizer, 64)
    assert len(probe) == 64 and all(len(s) == sL['seq_length'] for s in probe)
    ids_all = torch.tensor(probe, dtype=torch.long)
    batches = list(ids_all.split(micro_batch))
    n_tok = ids_all.shape[0] * (ids_all.shape[1] - 1)
    print(f"{len(names)} matrices, {a:,} parameters; probe {ids_all.shape}, {n_tok} targets; micro-batch {micro_batch}; "
          f"{threads} threads", flush=True)

    if check:
        # k = 0: Delta = 0, so z_lin = z_k = z0 and g_0_lazy = g_0 (the same backward, residuals from z0)
        W00, _ = load_weights(lora_dir, 'L', 0, names, W0, scale)
        assert all(torch.equal(W00[n], W0[n]) for n in names)
        t = time.time()
        o, g, gl = run_side(model, params, names, offsets, W0, W00, batches[:2], 2 * micro_batch * (ids_all.shape[1] - 1))
        rel = ((g - gl).norm() / g.norm()).item()
        print(f"CHECK k = 0 (2 micro-batches, {time.time() - t:.0f} s): |g_lazy - g| / |g| = {rel:.2e}, cos {o['cos_g_lazy']:.9f}, "
              f"L0 {o['L0']:.6f} = Lk {o['Lk']:.6f} = Llin {o['Llin']:.6f}, z0 functional vs module {o['z0_functional_vs_module']:.1e}")
        assert rel < 1e-5 and o['L0'] == o['Lk'] == o['Llin'] and o['z0_functional_vs_module'] < 1e-6
        # jvp against a central finite difference, one sequence, the last LoRA checkpoint's Delta scaled by eps
        Wk, _ = load_weights(lora_dir, 'L', all_steps[-1], names, W0, scale)
        ids = ids_all[:1]
        D = {n: Wk[n] - W0[n] for n in names}

        def f(*ws):
            return functional_call(model, dict(zip(names, ws)), (), {'input_ids': ids, 'use_cache': False}).logits[:, :-1].float()
        with torch.no_grad():
            _, jz = jvp(f, tuple(W0[n] for n in names), tuple(D[n] for n in names))
            for eps in (1.0, 0.1, 0.01):
                zp = f(*[W0[n] + eps * D[n] for n in names])
                zm = f(*[W0[n] - eps * D[n] for n in names])
                fd = (zp - zm) / (2 * eps)
                print(f"CHECK jvp vs central difference, eps {eps}: rel err {((fd - jz).norm() / jz.norm()).item():.2e} "
                      f"(|J Delta| {jz.norm().item():.4g})", flush=True)
        print("CHECK DONE")
        return

    fields = ['step', 'tokens_seen'] + [f'{c}_{r}' for r in ('L', 'F') for c in
              ('nonlin_frac', 'jvp_ratio', 'L0', 'Lk', 'Llin', 'linear_share', 'cos_g_lazy', 'gnorm', 'gnorm_lazy',
               'z0_functional_vs_module')] + ['cos_cross', 'cos_cross_lazy', 'cos_cross_gradalign', 'seconds']
    with open(output_csv, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        for k in steps:
            t = time.time()
            row, gs = {'step': k}, {}
            for side, d in (('L', lora_dir), ('F', fft_dir)):
                Wk, tok = load_weights(d, side, k, names, W0, scale)
                o, gs[side], gs[side + 'lazy'] = run_side(model, params, names, offsets, W0, Wk, batches, n_tok)
                for c, v in o.items():
                    row[f'{c}_{side}'] = v
                row['tokens_seen'] = tok
                del Wk
            row['cos_cross'] = F.cosine_similarity(gs['L'].double(), gs['F'].double(), dim=0).item()
            row['cos_cross_lazy'] = F.cosine_similarity(gs['Llazy'].double(), gs['Flazy'].double(), dim=0).item()
            row['cos_cross_gradalign'] = float(ga_rows[k]['cos_cross'])
            assert abs(row['cos_cross'] - row['cos_cross_gradalign']) < 2e-3, (k, row['cos_cross'], row['cos_cross_gradalign'])
            if k == 0:
                for side in ('L', 'F'):
                    assert abs(row[f'cos_g_lazy_{side}'] - 1) < 1e-6 and row[f'L0_{side}'] == row[f'Lk_{side}'], row
            row['seconds'] = time.time() - t
            wr.writerow(row)
            fh.flush()
            print(f"step {k}: L nonlin {row['nonlin_frac_L']:.3f} share {row['linear_share_L']:.3f} cos(g,g_lazy) "
                  f"{row['cos_g_lazy_L']:.3f} | F nonlin {row['nonlin_frac_F']:.3f} share {row['linear_share_F']:.3f} "
                  f"cos(g,g_lazy) {row['cos_g_lazy_F']:.3f} | cos_cross {row['cos_cross']:.4f} (gradalign "
                  f"{row['cos_cross_gradalign']:.4f}) lazy {row['cos_cross_lazy']:.4f} | {row['seconds']:.0f} s", flush=True)
            del gs
    print("LAZY RICH DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora_dir", required=True)
    ap.add_argument("--fft_dir", required=True)
    ap.add_argument("--gradalign_dir", required=True, help="grad_alignment.py output of the same pair (cos_cross check)")
    ap.add_argument("--steps", required=True, help="comma-separated checkpoint steps, or 'all'")
    ap.add_argument("--output_csv", required=True)
    ap.add_argument("--micro_batch", type=int, required=True)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    main(lora_dir=a.lora_dir, fft_dir=a.fft_dir, gradalign_dir=a.gradalign_dir, steps=a.steps, output_csv=a.output_csv,
         micro_batch=a.micro_batch, threads=a.threads, check=a.check)
