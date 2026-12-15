"""
Full fine-tuning (FFT) baseline for the Type 1B LoRA / DoRA runs.

Same data stream, schedule, optimizer and evaluation as `type1b_effective_updates.py`, so a
run here is directly comparable to a Type 1B run with the same seed / lr flags:
  - model loading (`load_model`, bf16), packing (`pack_examples`), lr schedule (`lr_multiplier`)
    and held-out evaluation (`evaluate_mean_loss`) are imported from that script;
  - the train/val split, shuffle and train-eval subset are the same calls on the same seeded
    generators (seed+1 / seed+2), copied from its run_type1b_experiment (inline there, not a function);
  - plain SGD (no momentum / weight decay), global-norm clipping over the trainable params; --optimizer
    adamw / muon use `make_optimizer` from that script (same AdamW / Muon as the LoRA runs) on the fp32 masters.

--save_tensors / --plot_every / --profile_from_step mirror the Type 1B flags for the tracked layers
(`get_target_layers`): the applied update ΔW = W_{t+1} − W_t (fp32 master) of each tracked matrix is saved
at the same checkpoint steps and file names (tensors/step{N}_{layer}.pt, key 'fft_delta'), and its per-step
row/col norm profiles for steps >= N go to profiles.pt, so a LoRA run and this run can be compared at
matched steps.

--train_scope picks what is trained: 'qv' = the full q_proj and v_proj weight of every layer (the
matrices LoRA adapts), 'linear' = every linear weight of every decoder layer (q/k/v/o_proj, gate/up/down_proj; the
matrices an all-linear LoRA adapts), 'all' = every parameter.

--oracle_rowcol (proposal's oracle row/column selection): at every step and for every trained matrix,
only the top-k_row rows and top-k_col columns by gradient L2 norm are updated (union of the selected rows
and columns, a cross shape; the gradient is zeroed elsewhere before clipping). Each count is the natural
standout count of that step's gradient norm profile on that axis, k = min(round(PR), Otsu) (the same k as
the top-k overlap metric). The per-step update has rank <= k_row + k_col. Off = plain FFT.
--oracle_rowcol_k K > 0 replaces the natural count with a fixed K rows and K columns (rank <= 2K, the
same per-step bound as a rank-K LoRA); 0 (default) = natural count.

Precision: the model stays bf16, as in the LoRA runs (PEFT computes y = bf16(W x) + fp32 adapter
path, cast back to bf16). An lr·grad step is far below the bf16 resolution of W, so each trainable
param has an fp32 master copy that the SGD optimizer steps; after every step the master is
copied (rounded) into the bf16 param the forward pass uses. Backward writes bf16 grads onto the
bf16 params, which are upcast to fp32 as the master grads before clipping.
"""

import sys
import csv
import json
import math
import random
import argparse
import torch
from torch.utils.data import DataLoader
from datasets import load_dataset, Dataset
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
from utils.model_utils import load_model
from type1b_effective_updates import (pack_examples, evaluate_mean_loss, lr_multiplier, participation_ratio, otsu_count,
                                      make_optimizer, get_target_layers)


def run_fft_baseline(output_dir, model_name, dataset_name, dataset_config, num_steps, batch_size, seq_length,
                     eval_frac, train_scope, lr, lr_schedule, warmup_steps, min_lr_ratio, grad_clip, seed, device,
                     save_step1_delta_param, oracle_rowcol, oracle_rowcol_k, optimizer_name, weight_decay,
                     muon_momentum, muon_ns_steps, muon_scale, save_tensors, plot_every, profile_from_step,
                     micro_batch_size, save_checkpoints, resume_from, spec):
    assert not oracle_rowcol or train_scope == "qv", "--oracle_rowcol needs --train_scope qv (2-D weights only)"
    assert oracle_rowcol or oracle_rowcol_k == 0, "--oracle_rowcol_k is only used with --oracle_rowcol"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "spec.json", "w") as f:
        json.dump(spec, f, indent=2)
    print(f"Wrote run spec to {output_dir / 'spec.json'}")

    print(f"Loading model: {model_name}")
    model_info = load_model(model_name, device_map=device, torch_dtype=torch.bfloat16)
    model = model_info["model"]
    tokenizer = model_info["tokenizer"]

    # named_parameters() lists a tied weight once (Qwen3-0.6B ties lm_head to embed_tokens).
    num_layers = len(model.model.layers)
    if train_scope == "qv":
        train_names = [f"model.layers.{i}.self_attn.{m}.weight" for i in range(num_layers) for m in ("q_proj", "v_proj")]
    elif train_scope == "linear":
        train_names = [f"model.layers.{i}.{m}.weight" for i in range(num_layers)
                       for m in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                                 "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")]
    elif train_scope == "all":
        train_names = [n for n, _ in model.named_parameters()]
    else:
        raise ValueError(f"Unknown train_scope {train_scope!r}")
    named = dict(model.named_parameters())
    for n, p in named.items():
        p.requires_grad_(n in train_names)
    params = [named[n] for n in train_names]
    master = [p.detach().float().clone() for p in params]
    print(f"Train scope {train_scope}: {len(params)} tensors, {sum(p.numel() for p in params):,} params "
          f"(model total {sum(p.numel() for p in named.values()):,}); fp32 master copies, bf16 forward")

    # ---- Data: identical to type1b_effective_updates.run_type1b_experiment ----
    print(f"Loading dataset: {dataset_name} ({dataset_config})")
    if dataset_config and dataset_config.lower() != "none":
        dataset = load_dataset(dataset_name, dataset_config, split="train")
    else:
        dataset = load_dataset(dataset_name, split="train")
    n_before = len(dataset)
    dataset = dataset.filter(lambda ex: ex["text"].strip() != "")
    print(f"Filtered empty rows: {n_before} -> {len(dataset)} non-empty rows")

    seq_len = seq_length
    examples_needed = num_steps * batch_size
    n_val = round(eval_frac * examples_needed)
    n_train_eval = round(eval_frac * examples_needed)
    assert n_val >= 1, f"eval_frac {eval_frac} rounds to 0 val examples for {examples_needed} train examples"

    ordered_texts = list(dataset["text"])
    train_ids, train_texts, train_rows = pack_examples(ordered_texts, tokenizer, seq_len, examples_needed)
    assert len(train_ids) == examples_needed, f"Ran out of tokens: packed {len(train_ids)}/{examples_needed}"

    avg_tok_per_row = examples_needed * seq_len / train_rows
    tail_rows = math.ceil(n_val * seq_len / avg_tok_per_row * 3)
    val_start = len(ordered_texts) - tail_rows
    assert val_start >= train_rows, f"val tail ({tail_rows} rows) overlaps the {train_rows} training rows"
    tail_ids, _, _ = pack_examples(ordered_texts[val_start:], tokenizer, seq_len, 10 ** 9)
    assert len(tail_ids) >= n_val, f"tail packed {len(tail_ids)} < {n_val} val examples; raise the margin"
    val_ids = tail_ids[-n_val:]
    print(f"Packed {len(train_ids)} train examples (first {train_rows} rows) and "
          f"{len(val_ids)} val examples (last {tail_rows} rows).")

    perm = torch.randperm(len(train_ids), generator=torch.Generator().manual_seed(seed + 1)).tolist()
    train_ids = [train_ids[i] for i in perm]
    te_perm = torch.randperm(len(train_ids), generator=torch.Generator().manual_seed(seed + 2)).tolist()
    train_eval_ids = [train_ids[i] for i in te_perm[:n_train_eval]]

    tokenized_dataset = Dataset.from_dict({"input_ids": train_ids})
    tokenized_dataset.set_format("torch")
    dataloader = DataLoader(tokenized_dataset, batch_size=batch_size, shuffle=False)

    optimizer = make_optimizer([{"params": master, "lr": lr}], optimizer_name, weight_decay, muon_momentum,
                               muon_ns_steps, muon_scale)
    print(f"Optimizer: {optimizer_name}  lr={lr}  weight_decay={weight_decay}"
          + (f"  muon momentum={muon_momentum} ns_steps={muon_ns_steps} scale={muon_scale}" if optimizer_name == "muon" else "")
          + f"  LR schedule: {lr_schedule}  warmup_steps={warmup_steps}  min_lr_ratio={min_lr_ratio}  grad_clip={grad_clip}")
    assert optimizer_name == "sgd" or save_step1_delta_param == "none", "the step-1 delta check assumes the SGD step -lr*grad"

    target_layers = get_target_layers(num_layers)
    tracked = {key: train_names.index(f"{path}.weight") for key, path in target_layers.items()}
    tensors_dir = output_dir / "tensors"
    if save_tensors:
        tensors_dir.mkdir(exist_ok=True)
    profiles = {key: {'step': [], 'fft_row': [], 'fft_col': []} for key in tracked}

    metrics_csv = output_dir / "metrics.csv"
    metrics_file = open(metrics_csv, "w", newline="")
    # With --oracle_rowcol, also the mean / min / max selected row and column counts over the trained matrices.
    oracle_cols = ['k_row_mean', 'k_row_min', 'k_row_max', 'k_col_mean', 'k_col_min', 'k_col_max'] if oracle_rowcol else []
    metrics_writer = csv.DictWriter(metrics_file, fieldnames=['step', 'loss', 'lr', 'grad_norm'] + oracle_cols)
    metrics_writer.writeheader()

    micro_bs = batch_size if micro_batch_size is None else micro_batch_size
    assert batch_size % micro_bs == 0, f"--micro_batch_size {micro_bs} does not divide --batch_size {batch_size}"
    n_micro = batch_size // micro_bs
    assert n_micro == 1 or not oracle_rowcol, "--micro_batch_size with --oracle_rowcol is not supported"
    eval_batch = max(micro_bs, 8)  # bs64 one pass at eval can run out of memory
    # --save_checkpoints: 15 full resumable checkpoints (fp32 masters, optimizer state, RNG states, step) at these steps
    # of a 10k-step run, scaled to num_steps, each with the full validation loss (checkpoints.csv).
    ckpt_steps = (sorted({round(s * num_steps / 10000) for s in
                          (0, 50, 100, 200, 400, 700, 1000, 1500, 2000, 3000, 4000, 5500, 7000, 8500, 10000)})
                  if save_checkpoints else [])

    def save_checkpoint(step_done):
        (output_dir / "checkpoints").mkdir(exist_ok=True)
        path = output_dir / "checkpoints" / f"step{step_done:05d}.pt"
        torch.save({'step': step_done, 'tokens_seen': step_done * batch_size * seq_len,
                    'master': [m.detach().clone() for m in master], 'optimizer': optimizer.state_dict(),
                    'rng': {'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all(),
                            'numpy': np.random.get_state(), 'python': random.getstate()},
                    'profiles': profiles}, path)
        return path

    if save_checkpoints:
        ckpt_file = open(output_dir / "checkpoints.csv", "w", newline="")
        ckpt_writer = csv.writer(ckpt_file)
        ckpt_writer.writerow(['step', 'tokens_seen', 'val_loss', 'file'])
        print(f"Checkpoints at steps {ckpt_steps}")
    start_step = 0
    if resume_from:
        # on the CPU: optimizer.load_state_dict moves the state to each parameter's device and keeps 'step' as saved
        ck = torch.load(resume_from, map_location='cpu', weights_only=False)
        start_step = ck['step']
        assert len(ck['master']) == len(master)
        with torch.no_grad():
            for m, p, saved in zip(master, params, ck['master']):
                m.copy_(saved)
                p.copy_(m)
        optimizer.load_state_dict(ck['optimizer'])
        torch.set_rng_state(ck['rng']['torch'])
        torch.cuda.set_rng_state_all(ck['rng']['cuda'])
        np.random.set_state(ck['rng']['numpy'])
        random.setstate(ck['rng']['python'])
        for key in profiles:
            for k in profiles[key]:
                profiles[key][k].extend(ck['profiles'][key][k])
        print(f"Resumed from {resume_from} at step {start_step} ({ck['tokens_seen']} tokens seen)")

    model.train()
    for step, batch in enumerate(dataloader):
        if step >= num_steps:
            break
        if step < start_step:
            continue
        if step in ckpt_steps:
            path = save_checkpoint(step) if not (resume_from and step == start_step) else resume_from
            ckpt_val_loss = evaluate_mean_loss(model, val_ids, device, eval_batch)
            ckpt_writer.writerow([step, step * batch_size * seq_len, ckpt_val_loss, str(path)])
            ckpt_file.flush()
            print(f"Checkpoint step {step}: val loss {ckpt_val_loss:.4f} ({path})")
        input_ids = batch["input_ids"].to(device)
        if n_micro == 1:
            outputs = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), labels=input_ids.clone())
            outputs.loss.backward()
            loss = outputs.loss.item()
            for m, p in zip(master, params):
                m.grad = p.grad.float()
                p.grad = None
        else:
            # Equal-length sequences: the batch's mean loss is the mean of the micro-batch means. Each micro-batch's
            # bf16 gradient is added to the fp32 master gradient (no bf16 accumulation).
            loss = 0.0
            for j in range(n_micro):
                ids = input_ids[j * micro_bs:(j + 1) * micro_bs]
                outputs = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids.clone())
                (outputs.loss / n_micro).backward()
                loss += outputs.loss.item() / n_micro
                for m, p in zip(master, params):
                    m.grad = p.grad.float() if j == 0 else m.grad + p.grad.float()
                    p.grad = None
        if oracle_rowcol:
            k_rows, k_cols = [], []
            for m in master:
                g = m.grad
                rn, cn = g.norm(dim=1), g.norm(dim=0)
                if oracle_rowcol_k > 0:
                    k_row = k_col = oracle_rowcol_k
                else:
                    k_row = min(round(participation_ratio(rn)), otsu_count(rn)[0])
                    k_col = min(round(participation_ratio(cn)), otsu_count(cn)[0])
                assert k_row >= 1 and k_col >= 1, (step, k_row, k_col)
                keep = torch.zeros_like(g, dtype=torch.bool)
                keep[torch.topk(rn, k_row).indices, :] = True
                keep[:, torch.topk(cn, k_col).indices] = True
                g.mul_(keep)
                k_rows.append(k_row)
                k_cols.append(k_col)
        # Global L2 norm of all trainable grads before clipping; --grad_clip 0 leaves them unscaled.
        grad_norm = torch.nn.utils.clip_grad_norm_(master, grad_clip if grad_clip > 0 else math.inf).item()
        step_lr = lr * lr_multiplier(step, num_steps, lr_schedule, warmup_steps, min_lr_ratio)
        optimizer.param_groups[0]["lr"] = step_lr
        if step == 0 and save_step1_delta_param != "none":
            i_save = train_names.index(save_step1_delta_param)
            w_before = master[i_save].detach().clone()
            applied_update = (-step_lr * master[i_save].grad.double()).cpu()
        checkpoint = (step % plot_every == 0) or (step == num_steps - 1)
        track_step = (save_tensors and checkpoint) or (profile_from_step > 0 and step + 1 >= profile_from_step)
        if track_step:
            w_track = {key: master[i].detach().clone() for key, i in tracked.items()}
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if track_step:
            for key, i in tracked.items():
                delta = (master[i].detach() - w_track[key]).float()
                if save_tensors and checkpoint:
                    torch.save({'fft_delta': delta.cpu()}, tensors_dir / f"step{step + 1:03d}_{key}.pt")
                if profile_from_step > 0 and step + 1 >= profile_from_step:
                    profiles[key]['step'].append(step + 1)
                    profiles[key]['fft_row'].append(delta.norm(dim=1).cpu())
                    profiles[key]['fft_col'].append(delta.norm(dim=0).cpu())
        with torch.no_grad():
            for m, p in zip(master, params):
                p.copy_(m)
        if step == 0 and save_step1_delta_param != "none":
            torch.save({'param': save_step1_delta_param, 'lr': step_lr, 'applied_update': applied_update,
                        'master_delta': (master[i_save].double() - w_before.double()).cpu(),
                        'bf16_param_delta': (params[i_save].detach().double() - w_before.bfloat16().double()).cpu()},
                       output_dir / f"step001_delta_{save_step1_delta_param}.pt")
            print(f"Saved step-1 delta of {save_step1_delta_param}")

        row = {'step': step + 1, 'loss': loss, 'lr': step_lr, 'grad_norm': grad_norm}
        if oracle_rowcol:
            row.update(k_row_mean=sum(k_rows) / len(k_rows), k_row_min=min(k_rows), k_row_max=max(k_rows),
                       k_col_mean=sum(k_cols) / len(k_cols), k_col_min=min(k_cols), k_col_max=max(k_cols))
        metrics_writer.writerow(row)
        metrics_file.flush()
        print(f"step {step + 1}/{num_steps}  loss={loss:.4f}  lr={step_lr:.3e}  grad_norm={grad_norm:.3e}"
              + (f"  k_row={row['k_row_mean']:.1f}  k_col={row['k_col_mean']:.1f}" if oracle_rowcol else ""))

    metrics_file.close()
    print(f"Wrote metrics to {metrics_csv}")
    if num_steps in ckpt_steps:
        final_ckpt = save_checkpoint(num_steps)
    if profile_from_step > 0:
        torch.save({key: {'step': torch.tensor(p['step']), 'fft_row': torch.stack(p['fft_row']),
                          'fft_col': torch.stack(p['fft_col'])} for key, p in profiles.items()},
                   output_dir / "profiles.pt")
        print(f"Wrote per-step row/col profiles (steps >= {profile_from_step}) to {output_dir / 'profiles.pt'}")
    print(f"Peak GPU memory allocated during training: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

    # ---------- Final losses: held-out validation (from dataset end) + train subset ----------
    val_loss = evaluate_mean_loss(model, val_ids, device, eval_batch)
    train_eval_loss = evaluate_mean_loss(model, train_eval_ids, device, eval_batch)
    print("\n===== Final losses =====")
    print(f"  train loss ({len(train_eval_ids)} train examples, {eval_frac:.0%} of train): {train_eval_loss:.4f}")
    print(f"  val   loss ({len(val_ids)} held-out examples from dataset end):        {val_loss:.4f}")
    eval_out = {
        'final_train_loss': train_eval_loss, 'val_loss': val_loss,
        'n_train_eval': len(train_eval_ids), 'n_val': len(val_ids),
        'eval_frac': eval_frac, 'seq_length': seq_len,
    }
    with open(output_dir / "eval.json", "w") as f:
        json.dump(eval_out, f, indent=2)
    print(f"Wrote {output_dir / 'eval.json'}")
    if num_steps in ckpt_steps:
        ckpt_writer.writerow([num_steps, num_steps * batch_size * seq_len, val_loss, str(final_ckpt)])
        ckpt_file.close()
    print(f"Peak GPU memory allocated (incl. eval): {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


def main():
    parser = argparse.ArgumentParser(description="FFT baseline with the Type 1B data stream / schedule / eval")
    parser.add_argument("--model_name", type=str, default="Qwen3-0.6B")
    parser.add_argument("--dataset", type=str, default="wikitext")
    parser.add_argument("--dataset_config", type=str, default="wikitext-2-raw-v1")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_steps", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--seq_length", type=int, default=256)
    parser.add_argument("--eval_frac", type=float, default=0.05)
    parser.add_argument("--train_scope", type=str, required=True,
                        help="'qv' = full q_proj and v_proj weights of every layer; 'linear' = every decoder-layer linear weight (q/k/v/o, gate/up/down); 'all' = every parameter")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr_schedule", type=str, default="constant", help="'constant', 'cosine' or 'linear'")
    parser.add_argument("--warmup_steps", type=int, default=0, help="linear lr warmup steps (0 = none)")
    parser.add_argument("--min_lr_ratio", type=float, default=0.0,
                        help="final lr as a fraction of the peak for cosine/linear")
    parser.add_argument("--grad_clip", type=float, default=0.0,
                        help="max global L2 norm of the trainable grads (0 = no clipping)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_step1_delta_param", type=str, default="none",
                        help="parameter name whose step-1 change is saved for the FFT-vs-Type 1B check "
                             "(e.g. model.layers.14.self_attn.q_proj.weight); 'none' = off")
    parser.add_argument("--oracle_rowcol", action="store_true",
                        help="update only the top-k rows and top-k columns (by grad norm) of each trained matrix per "
                             "step, k = min(round(PR), Otsu) per axis; off = plain FFT")
    parser.add_argument("--oracle_rowcol_k", type=int, default=0,
                        help="with --oracle_rowcol: fixed K rows and K columns instead of the natural count; 0 = natural")
    parser.add_argument("--optimizer", type=str, default="sgd", help="'sgd' (plain), 'adamw' or 'muon' (as in Type 1B)")
    parser.add_argument("--weight_decay", type=float, default=0.0, help="adamw/muon weight decay (sgd: must be 0)")
    parser.add_argument("--muon_momentum", type=float, default=0.95, help="muon Nesterov momentum")
    parser.add_argument("--muon_ns_steps", type=int, default=5, help="muon Newton-Schulz iterations")
    parser.add_argument("--muon_scale", type=str, default="keller", help="muon update scale: 'keller' or 'moonlight'")
    parser.add_argument("--save_tensors", action="store_true",
                        help="save the applied update of each tracked layer at checkpoint steps (tensors/)")
    parser.add_argument("--plot_every", type=int, default=250, help="checkpoint every N steps (as in Type 1B)")
    parser.add_argument("--profile_from_step", type=int, default=0,
                        help="save per-step row/col norm profiles of the tracked layers' updates for steps >= N (0 = off)")
    parser.add_argument("--micro_batch_size", type=int, default=None,
                        help="run each step's batch as micro-batches of this many sequences, gradients summed in fp32. "
                             "Default: --batch_size (one pass)")
    parser.add_argument("--save_checkpoints", action="store_true",
                        help="15 full resumable checkpoints (fp32 masters, optimizer state, RNG states, step) at steps 0, "
                             "50, 100, 200, 400, 700, 1000, 1500, 2000, 3000, 4000, 5500, 7000, 8500, 10000 of a 10k-step "
                             "run (the same fractions of other runs), each with the full validation loss")
    parser.add_argument("--resume_from", type=str, default=None,
                        help="checkpoint file (checkpoints/stepNNNNN.pt) to continue from; needs the same flags")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    run_fft_baseline(output_dir=args.output_dir, model_name=args.model_name, dataset_name=args.dataset,
                     dataset_config=args.dataset_config, num_steps=args.num_steps, batch_size=args.batch_size,
                     seq_length=args.seq_length, eval_frac=args.eval_frac, train_scope=args.train_scope, lr=args.lr,
                     lr_schedule=args.lr_schedule, warmup_steps=args.warmup_steps, min_lr_ratio=args.min_lr_ratio,
                     grad_clip=args.grad_clip, seed=args.seed, device=args.device,
                     save_step1_delta_param=args.save_step1_delta_param, oracle_rowcol=args.oracle_rowcol, oracle_rowcol_k=args.oracle_rowcol_k,
                     optimizer_name=args.optimizer, weight_decay=args.weight_decay, muon_momentum=args.muon_momentum,
                     muon_ns_steps=args.muon_ns_steps, muon_scale=args.muon_scale, save_tensors=args.save_tensors,
                     plot_every=args.plot_every, profile_from_step=args.profile_from_step,
                     micro_batch_size=args.micro_batch_size, save_checkpoints=args.save_checkpoints,
                     resume_from=args.resume_from, spec=vars(args))


if __name__ == "__main__":
    main()
