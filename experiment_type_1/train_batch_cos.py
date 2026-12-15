"""Gradient cosines on the training batches themselves: at checkpoint k, the batch the
runs are about to train on (0-based batch index k, the training step k + 1) instead of the fixed 64-sequence validation probe.
Runs with the same seed and data order share the batch. Full-weight gradients of the batch loss (token mean, as training)
w.r.t. the 196 linear matrices, float32, TF32 off, CPU. Per checkpoint and run pair: cos on batch k ('next'), and the mean and
minimum over batches k .. k + n_next - 1 (the smoother line); the mismatched floor, cos(run A on batch k + j, run B on batch
k + j + 1), first (j = 0) and mean over j (what two gradients share without sharing data). Per run: 'self' = cos with the gradient at W_0 on the same
batch (how far that batch's gradient has turned since the start).
The batch check: a LoRA monitor run's probe_loss_cur at step k + 1 is its float32 loss at W_k on batch k, asserted equal
(1e-3 relative, as grad_alignment.py's probe check); an FFT run's metrics.csv loss at step k + 1 is its bf16 training loss
on that batch, reported. The last checkpoint (k = num_steps) has no next batch and is skipped.
Usage: train_batch_cos.py --runs L_x=<LoRA monitor run> F_x=<FFT ckpt run> ... --pairs A:B ... --steps <k,...> --n_next <int>
       --micro_batch <int> --threads <int> --output_csv <file>
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import grad_alignment as ga
from lazy_rich import load_weights, logits_of, ce_sum, flat_add


def build_train_ids(spec, tokenizer):
    """The shuffled training examples of a Type 1 run, as type1b_effective_updates.py / train_fft_baseline.py build them."""
    from datasets import load_dataset
    from type1b_effective_updates import pack_examples
    dataset = load_dataset(spec['dataset'], spec['dataset_config'], split="train")
    dataset = dataset.filter(lambda ex: ex["text"].strip() != "")
    examples_needed = spec['num_steps'] * spec['batch_size']
    train_ids, _, _ = pack_examples(list(dataset["text"]), tokenizer, spec['seq_length'], examples_needed)
    assert len(train_ids) == examples_needed
    perm = torch.randperm(len(train_ids), generator=torch.Generator().manual_seed(spec['seed'] + 1)).tolist()
    return [train_ids[i] for i in perm]


def batch_grad(model, params, names, offsets, W, ids, micro_batch):
    """Gradient of the batch's token-mean loss at weights W (flat, the 196 matrices) and the loss."""
    ga.set_weights(params, W)
    n_tok = ids.shape[0] * (ids.shape[1] - 1)
    g, loss = torch.zeros(offsets[-1][1]), 0.0
    plist = [params[n] for n in names]
    for chunk in ids.split(micro_batch):
        l = ce_sum(logits_of(model, chunk), chunk)
        flat_add(g, torch.autograd.grad(l / n_tok, plist), offsets)
        loss += l.item()
    return g, loss / n_tok


def cos(a, b):
    return F.cosine_similarity(a.double(), b.double(), dim=0).item()


def main(runs, pairs, steps, n_next, micro_batch, threads, output_csv):
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from utils.model_utils import get_basemodel_loadstring
    specs = {k: json.load(open(Path(d) / "spec.json")) for k, d in runs.items()}
    for k in runs:
        assert k[:2] in ('L_', 'F_'), f"run key {k}: L_ = LoRA monitor run, F_ = FFT checkpoint run"
    ref = specs[next(iter(runs))]
    for k, s in specs.items():
        for key in ('model_name', 'dataset', 'dataset_config', 'num_steps', 'batch_size', 'seq_length', 'seed'):
            assert s[key] == ref[key], f"{k}: spec {key} {s[key]!r} vs {ref[key]!r}"
    for a, b in pairs:
        assert a in runs and b in runs, (a, b)
    ck_steps = {k: sorted(ga.read_ckpts(d)) for k, d in runs.items()}
    assert all(v == ck_steps[next(iter(runs))] for v in ck_steps.values()), "checkpoint steps differ between runs"
    assert set(steps) <= set(ck_steps[next(iter(runs))]) and max(steps) < ref['num_steps'], steps

    loadstring = get_basemodel_loadstring(ref['model_name'])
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
    train_ids = build_train_ids(ref, tokenizer)
    bs = ref['batch_size']
    mon = {k: {int(r['step']): float(r['probe_loss_cur']) for r in csv.DictReader(open(Path(d) / "monitor_global.csv"))}
           for k, d in runs.items() if k.startswith('L_')}
    met = {k: {int(r['step']): float(r['loss']) for r in csv.DictReader(open(Path(d) / "metrics.csv"))}
           for k, d in runs.items() if k.startswith('F_')}
    print(f"{len(runs)} runs, {len(pairs)} pairs, batch size {bs}, steps {steps}, n_next {n_next}", flush=True)

    assert n_next >= 2, "the mismatched floor needs at least two batches"
    fields = ['step'] + [f'{c}_{a}_vs_{b}' for a, b in pairs for c in ('cos_next', 'cos_mean', 'cos_min', 'mismatch_next',
                                                                        'mismatch_mean')] + \
             [f'{c}_{k}' for k in runs for c in ('self_next', 'self_mean', 'loss_next', 'loss_logged')] + ['loss_next_W0', 'n_batches']
    with open(output_csv, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        for k in steps:
            W = {r: load_weights(d, r[0], k, names, W0,
                                 specs[r]['lora_alpha'] / specs[r]['lora_rank'] if r[0] == 'L' else None)[0]
                 for r, d in runs.items()}
            if k == 0:
                assert all(torch.equal(W[r][n], W0[n]) for r in runs for n in names)
            js = [j for j in range(n_next) if k + j < ref['num_steps']]
            pc = {p: [] for p in pairs}
            mc = {p: [] for p in pairs}
            g_prev = None
            sc = {r: [] for r in runs}
            row = {'step': k, 'n_batches': len(js)}
            for j in js:
                ids = torch.tensor(train_ids[(k + j) * bs:(k + j + 1) * bs], dtype=torch.long)
                g0, l0 = batch_grad(model, params, names, offsets, W0, ids, micro_batch)
                g = {}
                for r in runs:
                    g[r], loss = batch_grad(model, params, names, offsets, W[r], ids, micro_batch)
                    sc[r].append(cos(g[r], g0))
                    if j == 0:
                        row[f'loss_next_{r}'] = loss
                        logged = mon[r][k + 1] if r.startswith('L_') else met[r][k + 1]
                        row[f'loss_logged_{r}'] = logged
                        if r.startswith('L_'):
                            assert abs(loss - logged) < 1e-3 * abs(loss), f"{r} step {k}: batch loss {loss} vs monitor {logged}"
                if j == 0:
                    row['loss_next_W0'] = l0
                for p in pairs:
                    pc[p].append(cos(g[p[0]], g[p[1]]))
                    if g_prev is not None:
                        mc[p].append(cos(g_prev[p[0]], g[p[1]]))
                g_prev = g
                del g0
            for a, b in pairs:
                v = pc[(a, b)]
                row[f'cos_next_{a}_vs_{b}'], row[f'cos_mean_{a}_vs_{b}'], row[f'cos_min_{a}_vs_{b}'] = v[0], sum(v) / len(v), min(v)
                m = mc[(a, b)]
                row[f'mismatch_next_{a}_vs_{b}'], row[f'mismatch_mean_{a}_vs_{b}'] = m[0], sum(m) / len(m)
            for r in runs:
                row[f'self_next_{r}'], row[f'self_mean_{r}'] = sc[r][0], sum(sc[r]) / len(sc[r])
            if k == 0:
                for p in pairs:
                    assert all(abs(c - 1) < 1e-6 for c in pc[p]), f"k = 0: {p} cosines {pc[p]}"
            wr.writerow(row)
            fh.flush()
            print(f"step {k}: " + "  ".join(f"{a}~{b} next {row[f'cos_next_{a}_vs_{b}']:.3f} mean {row[f'cos_mean_{a}_vs_{b}']:.3f} "
                                            f"mismatch {row[f'mismatch_mean_{a}_vs_{b}']:.3f}"
                                            for a, b in pairs), flush=True)
            del W, g_prev
    print("TRAIN BATCH COS DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs='+', required=True, help="key=run dir; keys L_<x> (LoRA monitor run) or F_<x> (FFT run)")
    ap.add_argument("--pairs", nargs='+', required=True, help="keyA:keyB")
    ap.add_argument("--steps", required=True, help="comma-separated checkpoint steps (each < num_steps)")
    ap.add_argument("--n_next", type=int, required=True)
    ap.add_argument("--micro_batch", type=int, required=True)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--output_csv", required=True)
    a = ap.parse_args()
    main(runs=dict(x.split('=') for x in a.runs), pairs=[tuple(x.split(':')) for x in a.pairs],
         steps=[int(s) for s in a.steps.split(',')], n_next=a.n_next, micro_batch=a.micro_batch, threads=a.threads,
         output_csv=a.output_csv)
