# LoRA vs full fine-tuning, one step at a time

Core code for the course project **"Bridging the Gap between LoRA and Full Weight Training in Per-step Updates"**
(NYU CSCI-GA.3033-134, Fall 2026). The write-up is the blog post submitted in
[Ced3-han/SDL26Fall-FinalProject#8](https://github.com/Ced3-han/SDL26Fall-FinalProject/pull/8).

The idea: train LoRA as usual, and at every step also compute the step full fine-tuning's optimizer would take from the
same weights on the same batch (the *shadow step*, never applied). Then compare the two steps in weight space, layer by
layer, and exactly in what they do to the model's hidden states and predictions.

This is research code, shared as it was used for the report, not a polished library.

## What is here

| File | What it does |
|---|---|
| `experiment_type_1/type1b_effective_updates.py` | The main training run: LoRA (rank, target modules, AdamW / Muon / SGD, LoRA variants), with `--shadow_fft --monitor` for the per-step comparison |
| `experiment_type_1/update_monitor.py` | The per-step measures: weight-space and per-layer comparisons, and the exact function-space ones |
| `experiment_type_1/exact_fs.py` | Exact evaluation of a step's effect on the model (applies the step and carries the difference through every layer) |
| `experiment_type_1/lora_variants.py` | Column scale, row and column scale, dual init |
| `experiment_type_1/muon.py` | Muon optimizer |
| `experiment_type_1/train_fft_baseline.py` | Full fine-tuning runs with the same data, seed and checkpoints |
| `experiment_type_1/match_dynamics.py` | Size matching (the report's Methods section) |
| `experiment_type_1/shadow_proj.py` | Copying full fine-tuning's step into LoRA's factors (Methods) |
| `experiment_type_1/grad_alignment.py`, `lazy_rich.py`, `probe_cross.py`, `train_batch_cos.py`, `step_alignment.py` | Gradient agreement between LoRA and full fine-tuning across checkpoints, and the lazy-vs-rich tests (Finding 1) |
| `experiment_type_2/sft_data.py` | MetaMathQA data for the instruction-tuning runs |
| `utils/model_utils.py` | Model loading |

## Running

Needs a GPU and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env
# Main setting: Qwen3-0.6B, LoRA rank 8 on all linear layers, AdamW at lr 5e-5, WikiText-103, 10,000 steps of batch 1,
# with the shadow step at full fine-tuning's best lr (2e-6) and the per-step measures on.
bash experiment_type_1/scripts/run_type1b.sh 0 Qwen3-0.6B 10000 outputs/adamw_lr5e-5 \
    q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj default wikitext-103-raw-v1 \
    --lr_schedule constant --warmup_steps 0 --grad_clip 0 --save_checkpoints --svd_every 1000 \
    --shadow_fft --monitor --fs_mode two_stream --sgd_ref_lr 1e-3 \
    --optimizer adamw --lr 5e-5 --shadow_lr 2e-6
```

For Muon use `--optimizer muon --muon_scale moonlight --lr 5e-5 --shadow_lr 3e-6`; for plain SGD
`--optimizer sgd --lr 4e-2 --shadow_lr 1e-3`. Per-step measures are written to `monitor_global.csv` and `monitor_layers/`
in the output directory, validation losses to `checkpoints.csv` and `eval.json`.
