"""
Type 1B Experiment: Canonical LoRA with per-step *effective-update* comparison

Same setup as Type 1, but instead of comparing gradients, it compares the actual
weight-space UPDATE each method applies in one optimization step (the per-step
"task vectors"). Both sides use plain SGD, so the comparison is apples-to-apples:

  - FFT effective update:  ΔW_fft = −lr · dL/dW           (exact SGD step on W_t)
  - LoRA effective update: Δ(BA)  = scaling·(B' A' − B A)  (SGD step on A, B, then re-merge)

Both are measured at the SAME pre-update merged weight W_t = W_base + scaling·(B A),
on the same mini-batch.

The LoRA side is any adapter that keeps the layer linear in its input: `--lora_type`
default (one PEFT LoRA), dual_lora (row + reversed-init column adapters), colscale_lora
(LoRA with a learnable column scale, `lora_variants.py`), rowcolscale_lora (learnable column
and row scales, `lora_variants.py`) or peft (any `LoraConfig` kwargs
via `--peft_config_json`, e.g. DoRA). The effective weight W_t of a tracked layer is read
off the PEFT layer itself (float64 probe, `probe_effective_weight`), and dL/dW_t from the
layer's input and output gradient, so neither depends on the variant's parametrisation.

For each tracked matrix we report / save, per step:
  - σ-normalized side-by-side heatmaps (inherited from Type 1)
  - full singular-value spectrum (image + printed to log)
  - cosine similarity, norm ratio ‖Δ(BA)‖/‖ΔW_fft‖, MSE
  - effective rank and stable rank of each delta

Note on the rank bound: Δ(BA) = B'A' − BA is a difference of two rank-r matrices,
so rank(Δ(BA)) ≤ 2r. With r=8 that is 16 — the ceiling LoRA cannot exceed per step.
"""

import os
import sys
import csv
import copy
import json
import math
import types
import random
import argparse
import torch
from torch.utils.data import DataLoader
from peft import LoraConfig, get_peft_model, TaskType
from datasets import load_dataset, Dataset
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

# Add parent directory to path for utils import, and this dir for the plotting helper.
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
from utils.model_utils import load_model
from plot_type1b_trends import plot_trends
from lora_variants import register_colscale_lora, register_rowcolscale_lora
from muon import Muon
from update_monitor import UpdateMonitor, make_full_precision
from match_dynamics import DynamicsMatcher
from shadow_proj import ShadowProjector
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm


def make_optimizer(param_groups, optimizer_name, weight_decay, muon_momentum, muon_ns_steps, muon_scale):
    """Optimizer over `param_groups` (each group carries its own lr). sgd = plain SGD (the
    original setup); adamw = torch AdamW with default betas/eps; muon = muon.Muon on the 2-D params,
    with any group of 1-D params (column / row scale vectors) stepped by Muon's AdamW path."""
    if optimizer_name == "sgd":
        assert weight_decay == 0.0, "--weight_decay is not used with plain SGD"
        return torch.optim.SGD(param_groups)
    elif optimizer_name == "adamw":
        return torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    elif optimizer_name == "muon":
        for group in param_groups:
            dims = {p.ndim for p in group["params"]}
            assert dims in ({1}, {2}), f"a param group mixes or has unexpected param dims {dims}"
            group["adamw"] = dims == {1}
        return Muon(param_groups, lr=param_groups[0]["lr"], momentum=muon_momentum, ns_steps=muon_ns_steps,
                    scale=muon_scale, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer {optimizer_name!r}")


def _rmsnorm_float32_weight(self, hidden_states):
    """Qwen3RMSNorm.forward for a float32 weight: weight x normalized states in float32, then one cast to the input dtype
    (the original multiplies the weight by the states already cast back to the input dtype)."""
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    return (self.weight * (hidden_states * torch.rsqrt(variance + self.variance_epsilon))).to(input_dtype)


def enable_norm_training(model):
    """--train_norms: every Qwen3RMSNorm weight of `model` (input_layernorm, post_attention_layernorm, q_norm, k_norm per
    layer and the final norm) becomes a trainable float32 parameter, like the float32 adapter in the bf16 model: a bf16
    weight near 1 moves in steps of 2^-8 to 2^-7, which would round away updates of order lr. Patches these instances'
    forward only. Returns [(name, parameter)]."""
    named = [(n, m) for n, m in model.named_modules() if isinstance(m, Qwen3RMSNorm)]
    for _, m in named:
        assert m.weight.dtype == torch.bfloat16 and not m.weight.requires_grad, "norm weights should be frozen bf16"
        m.weight = torch.nn.Parameter(m.weight.detach().float())
        m.forward = types.MethodType(_rmsnorm_float32_weight, m)
    cfg = model.config
    assert len(named) == 4 * cfg.num_hidden_layers + 1
    assert sum(m.weight.numel() for _, m in named) == cfg.num_hidden_layers * (2 * cfg.hidden_size + 2 * cfg.head_dim) + cfg.hidden_size
    return [(n + ".weight", m.weight) for n, m in named]


def lr_multiplier(step, num_steps, lr_schedule, warmup_steps, min_lr_ratio):
    """Factor applied to every param group's base lr at 0-based `step`: linear warmup from
    1/warmup_steps to 1 over the first warmup_steps steps, then constant 1, or a cosine / linear
    decay from 1 to min_lr_ratio over the remaining steps."""
    assert 0 <= warmup_steps < num_steps, f"--warmup_steps {warmup_steps} must be in [0, num_steps={num_steps})"
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / (num_steps - warmup_steps)
    if lr_schedule == "constant":
        return 1.0
    elif lr_schedule == "cosine":
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    elif lr_schedule == "linear":
        return min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - progress)
    else:
        raise ValueError(f"Unknown lr_schedule {lr_schedule!r}")


def get_target_layers(num_layers): 
    """Get bottom, middle, and top layer names for tracking."""
    bottom = 0
    middle = num_layers // 2
    top = num_layers - 1
    return {
        f"bottom_layer{bottom}_q_proj": f"model.layers.{bottom}.self_attn.q_proj",
        f"middle_layer{middle}_q_proj": f"model.layers.{middle}.self_attn.q_proj",
        f"top_layer{top}_q_proj": f"model.layers.{top}.self_attn.q_proj",
    }


def navigate(root, dotted_name):
    """Get a submodule by its dotted path."""
    module = root
    for part in dotted_name.split('.'):
        module = getattr(module, part)
    return module


def probe_effective_weight(module):
    """Effective weight W_eff (out, in) of a PEFT linear layer, in float64.

    Every adapter here keeps the layer linear in its input, y = W_eff x + b, so W_eff^T is
    read off the layer itself as f(I) − f(0) — no per-variant merge formula. The probe runs
    on a float64 deepcopy so that the per-step difference W_eff(t+1) − W_eff(t) (≈1e-8 per
    element against |W| ≈ 1e-2) is far above the rounding floor; the copy's forward hooks
    are dropped so the FFT-gradient capture below only sees the real forward pass.
    #TODO: Hanqi, check this for efficiency vs rederiving the effective update. 
    """
    probe = copy.deepcopy(module).double().eval()
    probe._forward_hooks.clear()
    device = module.base_layer.weight.device
    with torch.no_grad():
        eye = torch.eye(module.in_features, dtype=torch.float64, device=device)
        w_t = probe(eye) - probe(torch.zeros(1, module.in_features, dtype=torch.float64, device=device))
    return w_t.T


def effective_rank(sv):
    """Entropy-based effective rank: exp(-sum p_i log p_i), p_i = sv_i / sum(sv)."""
    sv = sv[sv > 0]
    if sv.numel() == 0:
        return 0.0
    p = sv / sv.sum()
    entropy = -(p * torch.log(p)).sum()
    return torch.exp(entropy).item()


def stable_rank(sv):
    """Energy-ratio stable rank: (sum sv_i^2) / (max sv)^2 = ||X||_F^2 / ||X||_2^2."""
    if sv.numel() == 0 or sv.max() == 0:
        return 0.0
    return ((sv ** 2).sum() / (sv.max() ** 2)).item()


def participation_ratio(profile):
    """Soft 'number of standout entries' of a magnitude profile: (Σe)²/Σe², e=profile².

    Equals m exactly for m equal spikes on a zero background; a natural, threshold-free
    count. Note it *over*counts when the other axis has standouts (their magnitude
    elevates every entry along this axis) — Otsu below is the robust hard count.
    """
    e = profile.double() ** 2
    denom = (e ** 2).sum()
    return (e.sum() ** 2 / denom).item() if denom > 0 else 0.0


def otsu_count(profile):
    """Otsu (max between-class variance) split of a magnitude profile.

    Sorts the profile and picks the split maximizing between-class variance
    σ_b²(t) = w0·w1·(μ0−μ1)². Returns (count_high, max_variance): how many entries
    land in the bright/upper class, and the variance at the optimal split. Robust to
    cross-axis elevation, so it recovers the true standout count where PR inflates.
    """
    x, _ = torch.sort(profile.double())
    n = x.numel()
    if n < 2:
        return 0, 0.0
    cs = torch.cumsum(x, 0)
    total = cs[-1]
    t = torch.arange(1, n, device=x.device).double()   # split after t entries
    w0 = t / n
    w1 = 1.0 - w0
    mu0 = cs[:-1] / t
    mu1 = (total - cs[:-1]) / (n - t)
    sigma_b = w0 * w1 * (mu0 - mu1) ** 2
    best = int(torch.argmax(sigma_b))
    return int(n - (best + 1)), float(sigma_b[best])


def axis_standouts(matrix, pr_cap_frac=0.3):
    """Per-axis (row / col) standout summary of an update matrix.

    Row profile r[i]=‖ΔW[i,:]‖, col profile c[j]=‖ΔW[:,j]‖. For each axis we report
    the participation ratio (soft count), the Otsu count (hard max-variance count),
    and the top-round(PR) index list used to mark the heatmap ticks. The PR count is
    zeroed ('diffuse', no real concentration) once round(PR) exceeds pr_cap_frac·dim.
    """
    out = {}
    for axis, dim_len, prof in (('row', matrix.shape[0], matrix.norm(dim=1)),
                                ('col', matrix.shape[1], matrix.norm(dim=0))):
        pr = participation_ratio(prof)
        pr_count = 0 if round(pr) > pr_cap_frac * dim_len else max(round(pr), 0)
        oc, ovar = otsu_count(prof)
        idx = sorted(torch.topk(prof, pr_count).indices.tolist()) if pr_count > 0 else []
        out[axis] = {'pr': pr, 'pr_count': pr_count, 'otsu_count': oc,
                     'otsu_var': ovar, 'standout_idx': idx}
    return out


# CSV columns produced from the two axis_standouts() dicts (LoRA + FFT), in order.
STANDOUT_COLS = ['lora_row_pr', 'lora_col_pr', 'fft_row_pr', 'fft_col_pr',
                 'lora_row_otsu', 'lora_col_otsu', 'fft_row_otsu', 'fft_col_otsu']


def standout_row(lora_so, fft_so):
    """Flatten LoRA/FFT axis_standouts() dicts into the STANDOUT_COLS CSV fields."""
    return {
        'lora_row_pr': lora_so['row']['pr'], 'lora_col_pr': lora_so['col']['pr'],
        'fft_row_pr': fft_so['row']['pr'], 'fft_col_pr': fft_so['col']['pr'],
        'lora_row_otsu': lora_so['row']['otsu_count'], 'lora_col_otsu': lora_so['col']['otsu_count'],
        'fft_row_otsu': fft_so['row']['otsu_count'], 'fft_col_otsu': fft_so['col']['otsu_count'],
    }


def pct_label(frac):
    """'0.05' -> '5', '0.1' -> '10', '0.005' -> '0.5' (for capture column names)."""
    return f"{frac * 100:g}"


def capture_columns(topk_fracs):
    """Ordered CSV column names produced by magnitude_capture(), for a fracs list.

    General (size-independent) similarity columns first, then one top-k capture
    column per axis per fraction. Kept in sync with magnitude_capture()'s dict.
    """
    cols = ['row_profile_cos', 'col_profile_cos', 'row_profile_corr', 'col_profile_corr']
    for f in topk_fracs:
        cols.append(f'row_capture_top{pct_label(f)}')
    for f in topk_fracs:
        cols.append(f'col_capture_top{pct_label(f)}')
    return cols


def magnitude_capture(lora_delta, fft_delta, topk_fracs):
    """
    Quantify how much of FFT's high-magnitude row/column structure LoRA reproduces.

    First flatten each update matrix down to two magnitude *profiles*:
      row profile r[i] = ‖ΔW[i,:]‖  (length out_dim; one output feature's update)
      col profile c[j] = ‖ΔW[:,j]‖  (length in_dim;  one input  feature's update)
    then compare FFT's profile against LoRA's along each axis. Motivation:
    empirically FFT's high-magnitude ROWS tend to be reproduced by LoRA while its
    high-magnitude COLUMNS are not — this turns that asymmetry into numbers.

    Two families of metric, both independent of the vector's length (they never
    grow/shrink just because out_dim ≠ in_dim, and are invariant to overall scale):

      GENERAL (threshold-free similarity of the whole profile vector):
        - profile_cos:  cosine similarity of the two magnitude vectors. Bounded
          [0,1] here (magnitudes are nonneg); a raw "same shape?" angle.
        - profile_corr: Pearson correlation = cosine of the *centered* vectors.
          Removes the shared nonneg baseline, so it isolates whether the SAME
          rows/cols are relatively strong. Bounded [-1,1]; the discriminating one.

      TOP-K CAPTURE (the literal "how many", swept over several k):
        - capture_top{p}: of FFT's top-k strongest rows/cols, the fraction that are
          also in LoRA's own top-k, for k = ceil(frac · dim). Reported at each of
          `topk_fracs` so you can see capture at the very tail (small k) vs broadly.

    Returns a dict keyed exactly as capture_columns(topk_fracs) lists, plus the k
    used per fraction (capture_k_row_{p} / capture_k_col_{p}) for reproducibility.
    """
    out_dim, in_dim = fft_delta.shape
    lr = lora_delta.norm(dim=1)   # per-row magnitude (length out_dim)
    fr = fft_delta.norm(dim=1)
    lc = lora_delta.norm(dim=0)   # per-col magnitude (length in_dim)
    fc = fft_delta.norm(dim=0)

    def cosine(a, b):
        return torch.nn.functional.cosine_similarity(a, b, dim=0).item()

    def pearson(a, b):
        a = a - a.mean()
        b = b - b.mean()
        denom = a.norm() * b.norm()
        if denom == 0:
            print("Warning: denom == 0 for pearson")
        return (a @ b / denom).item() if denom > 0 else 0.0

    def topk_capture(fft_prof, lora_prof, k):
        k = max(1, min(k, fft_prof.numel()))
        top_fft = set(torch.topk(fft_prof, k).indices.tolist())
        top_lora = set(torch.topk(lora_prof, k).indices.tolist())
        return len(top_fft & top_lora) / k

    out = {
        'row_profile_cos': cosine(fr, lr),
        'col_profile_cos': cosine(fc, lc),
        'row_profile_corr': pearson(fr, lr),
        'col_profile_corr': pearson(fc, lc),
    }
    for f in topk_fracs:
        p = pct_label(f)
        k_row = math.ceil(f * out_dim)
        out[f'row_capture_top{p}'] = topk_capture(fr, lr, k_row)
        out[f'capture_k_row_{p}'] = k_row
    for f in topk_fracs:
        p = pct_label(f)
        k_col = math.ceil(f * in_dim)
        out[f'col_capture_top{p}'] = topk_capture(fc, lc, k_col)
        out[f'capture_k_col_{p}'] = k_col
    return out


def truncate_text(s, n=90):
    """Collapse whitespace and truncate for figure captions / previews."""
    s = " ".join(s.split())
    return (s[:n] + "…") if len(s) > n else s


def _mark_standout_ticks(ax, disp_rows, disp_cols, step_h, step_w, standouts):
    """Overlay bold, label-less tick marks at the natural (PR-count) standout rows/cols.

    Normal *major* ticks keep numeric labels (a sparse, readable axis scale). The
    standout positions are added as *minor* ticks — long/thick, no number — so many
    of them can be shown without the labels overlapping. Full-res standout indices
    are mapped onto the (possibly subsampled) display grid via the step factors.
    """
    # Major numbered ticks: ~6 evenly spaced, labeled with the original (full-res) index.
    ry = np.unique(np.linspace(0, disp_rows - 1, min(6, disp_rows)).astype(int))
    ax.set_yticks(ry + 0.5)
    ax.set_yticklabels([str(int(v * step_h)) for v in ry], fontsize=7)
    rx = np.unique(np.linspace(0, disp_cols - 1, min(6, disp_cols)).astype(int))
    ax.set_xticks(rx + 0.5)
    ax.set_xticklabels([str(int(v * step_w)) for v in rx], fontsize=7, rotation=0)

    # Minor ticks = standout marks (no labels). Empty lists -> no marks (e.g. diffuse cols).
    ax.set_yticks([idx / step_h + 0.5 for idx in standouts['row']['standout_idx']], minor=True)
    ax.set_xticks([idx / step_w + 0.5 for idx in standouts['col']['standout_idx']], minor=True)
    # Standout marks: short but thick (bold) so they don't run into the major-tick numbers.
    ax.tick_params(axis='both', which='minor', length=4, width=2.2, color='black')
    ax.tick_params(axis='both', which='major', length=6, width=1.0)


def _standout_caption(so):
    """One-line raw-number summary of a matrix's row/col standout counts."""
    r, c = so['row'], so['col']
    return (f"rows: PR={r['pr']:.1f}→{r['pr_count']} Otsu={r['otsu_count']}   "
            f"cols: PR={c['pr']:.1f}→{c['pr_count']} Otsu={c['otsu_count']}")


def save_comparison_heatmap(lora_delta, fft_delta, layer_name, step, output_dir,
                            caption=None, lora_standouts=None, fft_standouts=None):
    """
    Side-by-side σ-normalized heatmap comparison (visualization inherited from Type 1).

    Each panel is scaled by its own std (no centering: zero and sign preserved so the
    RdBu_r diverging map reads correctly), then a shared symmetric color scale from the
    99th percentile of the scaled values avoids heavy-tail saturation.

    If lora_standouts / fft_standouts (from axis_standouts()) are given, each panel's
    natural standout rows/cols are marked with bold label-less tick marks and the raw
    PR/Otsu counts are printed as a text line under the panel — no overlay on the data.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.4))

    lora_np = lora_delta.detach().cpu().float().numpy()
    fft_np = fft_delta.detach().cpu().float().numpy()

    # Scale each matrix independently by its own std.
    lora_np = lora_np / (lora_np.std() + 1e-12)
    fft_np = fft_np / (fft_np.std() + 1e-12)

    # Subsample if too large (for visualization). step_h/step_w map full-res -> display.
    max_size = 256
    step_h = max(1, lora_np.shape[0] // max_size)
    step_w = max(1, lora_np.shape[1] // max_size)
    if step_h > 1 or step_w > 1:
        lora_np = lora_np[::step_h, ::step_w]
        fft_np = fft_np[::step_h, ::step_w]
    disp_rows, disp_cols = lora_np.shape

    # Shared symmetric color scale from a robust percentile of the scaled values.
    vlim = float(np.percentile(np.abs(np.concatenate([lora_np.ravel(), fft_np.ravel()])), 99))
    vlim = vlim if vlim > 0 else 1.0
    vmin, vmax = -vlim, vlim

    panels = [(axes[0], lora_np, 'LoRA effective update Δ(BA) (σ-normalized)', lora_standouts),
              (axes[1], fft_np, 'FFT effective update ΔW (σ-normalized)', fft_standouts)]
    for ax, data, title, so in panels:
        sns.heatmap(data, ax=ax, cmap='RdBu_r', center=0, vmin=vmin, vmax=vmax, cbar=True)
        ax.set_title(title)
        ax.set_ylabel('Output Features (rows)')
        xlabel = 'Input Features (columns)'
        if so is not None:
            _mark_standout_ticks(ax, disp_rows, disp_cols, step_h, step_w, so)
            xlabel += f"\n{_standout_caption(so)}"
        ax.set_xlabel(xlabel, fontsize=8)

    fig.suptitle(f'Type 1B: {layer_name} | Step {step}   '
                 f'(bold ticks = natural PR-count standout rows/cols)', fontsize=13)
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    if caption:
        fig.text(0.5, 0.01, f"batch: {caption}", ha='center', va='bottom',
                 fontsize=8, style='italic', wrap=True)

    output_path = output_dir / f"step{step:03d}_{layer_name}.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    return output_path


def save_dual_comparison_heatmap(row_delta, col_delta, combined_delta, fft_delta,
                                 layer_name, step, output_dir, caption=None):
    """Four-panel σ-normalized heatmap for dual_lora (same normalization as the 2-panel).

    Panels: rowcapture Δ(BA) | colcapture Δ(BA) | combined dual-LoRA Δ | FFT ΔW. Each panel
    is scaled by its own std (no centering, sign preserved), then a shared symmetric color
    scale from the 99th percentile across all four panels avoids heavy-tail saturation. Each
    panel's own natural PR-count standout rows/cols are marked with bold, label-less ticks and
    its raw PR/Otsu counts are printed underneath — so the row/col split (rowcapture should
    reproduce FFT's standout ROWS, colcapture its standout COLUMNS) reads off directly.
    """
    deltas = [row_delta, col_delta, combined_delta, fft_delta]
    titles = ['rowcapture Δ(BA) (σ-normalized)', 'colcapture Δ(BA) (σ-normalized)',
              'combined dual-LoRA Δ (σ-normalized)', 'FFT effective update ΔW (σ-normalized)']

    fig, axes = plt.subplots(1, 4, figsize=(30, 6.4))

    # Scale each panel independently by its own std.
    nps = [d.detach().cpu().float().numpy() for d in deltas]
    nps = [a / (a.std() + 1e-12) for a in nps]

    # Subsample if too large (same grid for every panel; they share a shape).
    max_size = 256
    step_h = max(1, nps[0].shape[0] // max_size)
    step_w = max(1, nps[0].shape[1] // max_size)
    if step_h > 1 or step_w > 1:
        nps = [a[::step_h, ::step_w] for a in nps]
    disp_rows, disp_cols = nps[0].shape

    # Shared symmetric color scale from a robust percentile across all four scaled panels.
    vlim = float(np.percentile(np.abs(np.concatenate([a.ravel() for a in nps])), 99))
    vlim = vlim if vlim > 0 else 1.0
    vmin, vmax = -vlim, vlim

    for ax, data, title, delta in zip(axes, nps, titles, deltas):
        so = axis_standouts(delta)   # standouts on the full-res delta, like the 2-panel path
        sns.heatmap(data, ax=ax, cmap='RdBu_r', center=0, vmin=vmin, vmax=vmax, cbar=True)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel('Output Features (rows)')
        _mark_standout_ticks(ax, disp_rows, disp_cols, step_h, step_w, so)
        ax.set_xlabel('Input Features (columns)\n' + _standout_caption(so), fontsize=8)

    fig.suptitle(f'Type 1B dual_lora: {layer_name} | Step {step}   '
                 f'(bold ticks = natural PR-count standout rows/cols)', fontsize=13)
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    if caption:
        fig.text(0.5, 0.01, f"batch: {caption}", ha='center', va='bottom',
                 fontsize=8, style='italic', wrap=True)

    output_path = output_dir / f"step{step:03d}_{layer_name}.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    return output_path


def save_spectrum_plot(lora_sv, fft_sv, layer_name, step, output_dir, rank_bound, caption=None):
    """Plot the full singular-value spectra of both deltas on a log-y axis."""
    fig, ax = plt.subplots(figsize=(9, 6))

    lora_sv_np = lora_sv.detach().cpu().float().numpy()
    fft_sv_np = fft_sv.detach().cpu().float().numpy()

    ax.semilogy(np.arange(1, len(fft_sv_np) + 1), fft_sv_np,
                label='FFT ΔW', color='#c0392b', lw=1.5)
    ax.semilogy(np.arange(1, len(lora_sv_np) + 1), lora_sv_np,
                label='LoRA Δ(BA)', color='#2471a3', lw=1.5)
    ax.axvline(rank_bound, color='gray', ls='--', lw=1,
               label=f'LoRA rank bound 2r={rank_bound}')

    ax.set_xlabel('Singular value index')
    ax.set_ylabel('Singular value (log scale)')
    ax.set_title(f'Type 1B singular-value spectrum: {layer_name} | Step {step}')
    ax.legend()
    ax.grid(True, which='both', alpha=0.3)
    if caption:
        fig.text(0.5, 0.005, f"batch: {caption}", ha='center', va='bottom',
                 fontsize=8, style='italic', wrap=True)
    plt.tight_layout(rect=[0, 0.05, 1, 1])

    output_path = output_dir / f"step{step:03d}_{layer_name}_spectrum.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    return output_path


def pack_examples(texts, tokenizer, seq_len, n_examples):
    """Pack up to n_examples full seq_len-token blocks from an ordered list of row texts.

    Rows are tokenized (no special tokens, no padding) and concatenated into one stream;
    every seq_len-token block is one example. Streams forward and STOPS as soon as
    n_examples blocks are produced (so it never tokenizes more of a huge corpus than needed).
    Returns (ids_list, joined_texts_list, n_rows_consumed). A row straddling a block boundary
    is reported in both blocks it touches (its text is thus a slight superset of the tokens).
    """
    input_ids, ex_texts = [], []
    buf, segments = [], []
    rows_consumed = 0
    for t in texts:
        rows_consumed += 1
        ids = tokenizer(t, add_special_tokens=False)["input_ids"]
        buf.extend(ids)
        segments.append([t, len(ids)])
        while len(buf) >= seq_len:
            input_ids.append(buf[:seq_len])
            buf = buf[seq_len:]
            rows_here, need = [], seq_len
            while need > 0 and segments:
                row_text, cnt = segments[0]
                rows_here.append(row_text)
                if cnt > need:
                    segments[0][1] = cnt - need
                    need = 0
                else:
                    need -= cnt
                    segments.pop(0)
            ex_texts.append(" ".join(rows_here))
            if len(input_ids) >= n_examples:
                return input_ids, ex_texts, rows_consumed
    return input_ids, ex_texts, rows_consumed


def evaluate_mean_loss(model, ids_list, device, batch_size):
    """Mean causal-LM loss over a list of equal-length (seq_len) token-id blocks.

    No padding (all blocks are seq_len), so attention is all ones; runs under no_grad in
    eval mode and restores train mode. Weights per example so a partial last batch is fair.
    """
    was_training = model.training
    model.eval()
    total_loss, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(ids_list), batch_size):
            chunk = ids_list[i:i + batch_size]
            input_ids = torch.tensor(chunk, dtype=torch.long, device=device)
            out = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), labels=input_ids)
            total_loss += out.loss.item() * len(chunk)
            n += len(chunk)
    if was_training:
        model.train()
    return total_loss / n


def run_type1b_experiment(args):
    """Run Type 1B: canonical LoRA with per-step effective-update comparison (SGD)."""

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    heatmaps_dir = output_dir / "heatmaps"
    heatmaps_dir.mkdir(exist_ok=True)
    spectra_dir = output_dir / "spectra"
    spectra_dir.mkdir(exist_ok=True)
    tensors_dir = output_dir / "tensors"
    if args.save_tensors:
        tensors_dir.mkdir(exist_ok=True)

    # Record the full run specification (num_steps and all config) for reproducibility.
    with open(output_dir / "spec.json", "w") as f:
        json.dump({**vars(args), **({"lora_lr_A": args.lr * args.lora_a_lr_mult, "lora_lr_B": args.lr}
                                    if args.lora_type == "default" else {})}, f, indent=2)
    print(f"Wrote run spec to {output_dir / 'spec.json'}")

    # Load model for LoRA training.
    print(f"Loading model: {args.model_name}")
    model_info = load_model(args.model_name, device_map=args.device, torch_dtype=torch.bfloat16)
    lora_model = model_info["model"]
    tokenizer = model_info["tokenizer"]

    # Configure LoRA.
    peft_kwargs = json.loads(args.peft_config_json)
    assert args.lora_type in ("colscale_lora", "rowcolscale_lora", "peft") or peft_kwargs == {}, (
        f"--peft_config_json is only used by --lora_type colscale_lora/rowcolscale_lora/peft, got {peft_kwargs} for {args.lora_type}"
    )
    if args.lora_type == "dual_lora":
        adapter_names = ["rowcapture", "colcapture"]
        target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]
        print(f"LoRA target modules: {target_modules}")
        # Each adapter's rank and learning rate are set independently (rowcapture vs colcapture);
        # the lr's live in the optimizer's per-adapter param groups below. Alpha is usually not
        # tuned: if left at the -1 sentinel it is auto-computed to keep the canonical alpha:rank
        # ratio from default mode (lora_alpha / lora_rank = 16/8 = 2), so each adapter's scaling
        # s = alpha/r stays fixed at that ratio regardless of its rank. A non-negative
        # --{row,col}capture_alpha overrides that adapter's alpha explicitly.
        alpha_ratio = args.lora_alpha / args.lora_rank
        rowcapture_alpha = alpha_ratio * args.rowcapture_rank if args.rowcapture_alpha < 0 else args.rowcapture_alpha
        colcapture_alpha = alpha_ratio * args.colcapture_rank if args.colcapture_alpha < 0 else args.colcapture_alpha
        print(f"dual_lora (auto alpha=ratio*rank when -1, ratio={alpha_ratio:g}): "
              f"rowcapture r={args.rowcapture_rank} alpha={rowcapture_alpha:g}  "
              f"colcapture r={args.colcapture_rank} alpha={colcapture_alpha:g}")
        lora_config_rowcapture = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.rowcapture_rank,
            lora_alpha=rowcapture_alpha,
            lora_dropout=0.0,
            target_modules=target_modules,
        )
        lora_model = get_peft_model(lora_model, lora_config_rowcapture, adapter_name="rowcapture")

        lora_config_colcapture = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.colcapture_rank,
            lora_alpha=colcapture_alpha,
            lora_dropout=0.0,
            target_modules=target_modules,
        )
        lora_model.add_adapter(adapter_name="colcapture", peft_config=lora_config_colcapture)
        print(f"Active Adapters Pre Activation: {lora_model.active_adapters}")
        print(f"All Model Layers:\n{lora_model}")

        # Reverse the initialization to set A = 0 instead for the colcapture adapter, so its
        # per-step update isolates the LEFT projection (BB^T)·G (FFT's *column* structure),
        # mirroring rowcapture's default init which isolates the RIGHT projection G·(A^T A).
        # TODO: We may not need to reverse the uniform init.
        n_reinit = 0
        for module in lora_model.modules():
            if hasattr(module, "lora_A") and "colcapture" in module.lora_A:
                torch.nn.init.zeros_(module.lora_A["colcapture"].weight)
                # TODO: We might be able to play with initialization to offset penalty of setting A to zero rather than B; e.g., Kaiming Normal vs Uniform, scaling, etc.
                # Fan-MATCH B to A. B is (d_out, r), transposed vs A=(r, d_in): kaiming on B
                # uses fan_in=r, making BB^T ~ d_out/r larger than A^T A (~512x here) so the
                # col path swamps the row path. Init B uniform on ±1/sqrt(d_out) instead, so
                # BB^T ~ A^T A and the two paths' per-step update magnitudes match (verified).
                d_out = module.lora_B["colcapture"].weight.shape[0]
                bound = 1.0 / math.sqrt(d_out)
                torch.nn.init.uniform_(module.lora_B["colcapture"].weight, -bound, bound)
                n_reinit += 1
        assert n_reinit > 0, "dual_lora: found no colcapture modules to reverse-initialize (naming mismatch?)"
        print(f"dual_lora: reverse-initialized {n_reinit} colcapture modules (A=0, B fan-matched to d_out)")

        lora_model.base_model.set_adapter(["rowcapture", "colcapture"])
        print(f"Active Adapters Post Activation: {lora_model.active_adapters}")

        for name, param in lora_model.named_parameters():
            if "lora_" in name:
                assert param.requires_grad, f"{name} parameter is frozen!"


    elif args.lora_type == "default":
        adapter_names = ["default"]
        target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]
        print(f"LoRA target modules: {target_modules}")
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            target_modules=target_modules,
        )
        lora_model = get_peft_model(lora_model, lora_config)
    elif args.lora_type in ("colscale_lora", "rowcolscale_lora", "peft"):
        # All build one PEFT adapter from the default-mode config plus any extra LoraConfig
        # kwargs given as JSON (e.g. '{"use_dora": true}' for DoRA, '{"use_rslora": true}').
        # colscale_lora additionally swaps PEFT's lora.Linear for ColScaleLoraLinear,
        # rowcolscale_lora for RowColScaleLoraLinear.
        adapter_names = ["default"]
        target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]
        print(f"LoRA target modules: {target_modules}")
        print(f"Extra LoraConfig kwargs: {peft_kwargs}")
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            target_modules=target_modules,
            **peft_kwargs,
        )
        if args.lora_type == "colscale_lora":
            register_colscale_lora(lora_config, args.colscale_param)
            print(f"colscale_lora: c parametrisation={args.colscale_param}  colscale lr={args.colscale_lr}")
        elif args.lora_type == "rowcolscale_lora":
            register_rowcolscale_lora(lora_config, args.colscale_param, args.rowscale_param)
            print(f"rowcolscale_lora: c parametrisation={args.colscale_param}  colscale lr={args.colscale_lr}  "
                  f"rw parametrisation={args.rowscale_param}  rowscale lr={args.rowscale_lr}")
        lora_model = get_peft_model(lora_model, lora_config)
        print(f"All Model Layers:\n{lora_model}")
    else:
        raise Exception(f"Lora Type {args.lora_type} Unknown")
    lora_model.print_trainable_parameters()
    norm_params = []
    if args.train_norms:
        norm_params = enable_norm_training(lora_model)
        print(f"--train_norms: {len(norm_params)} RMSNorm weights trainable in float32 "
              f"({sum(p.numel() for _, p in norm_params):,} params), lr = --lr, in the LoRA optimizer")

    # Compute Configs for Telemetry
    num_layers = len(lora_model.base_model.model.model.layers)
    target_layers = get_target_layers(num_layers)
    # Δ(BA)=B'A'-BA has rank <= 2r. dual_lora: each per-adapter delta is <= 2*r_adapter, so the
    # combined (rowcapture+colcapture) delta is bounded by 2*(r_row + r_col). colscale keeps
    # 2r (B'A'diag(c') − BA diag(c) is still a difference of two rank-r matrices), and so does
    # rowcolscale (diag(rw')B'A'diag(c') − diag(rw)BA diag(c)). DoRA has no
    # low-rank bound: its per-row magnitude rescales the full base weight, so the per-step delta
    # contains (m'/‖·‖' − m/‖·‖) ⊙ W, which is full rank.
    tracked_shape = tuple(navigate(lora_model.base_model.model, next(iter(target_layers.values()))).base_layer.weight.shape)
    if args.lora_type == "dual_lora":
        rank_bound = 2 * (args.rowcapture_rank + args.colcapture_rank)
    elif args.lora_type == "peft" and lora_config.use_dora:
        rank_bound = min(tracked_shape)
        print(f"DoRA: no low-rank bound on the per-step delta; rank_bound set to min(shape)={rank_bound}")
    else:
        rank_bound = 2 * args.lora_rank
    topk_fracs = [float(x) for x in args.capture_topk_fracs.split(",") if x.strip()]
    capture_cols = capture_columns(topk_fracs)  # ordered CSV column names for the capture metrics
    print(f"Row/col magnitude-capture top-k fractions: {topk_fracs}")
    print(f"Tracking layers: {list(target_layers.keys())}")
    print(f"LoRA per-step effective-update rank bound (2r): {rank_bound}")

    # Load dataset. Filter out empty/whitespace-only rows (wikitext is full of blank
    # section-separator lines) before packing.
    print(f"Loading dataset: {args.dataset} ({args.dataset_config})")
    # Datasets like TinyStories have no named config; pass "none" to skip the config arg.
    if args.dataset_config and args.dataset_config.lower() != "none":
        dataset = load_dataset(args.dataset, args.dataset_config, split="train")
    else:
        dataset = load_dataset(args.dataset, split="train")
    n_before = len(dataset)
    dataset = dataset.filter(lambda ex: ex["text"].strip() != "")
    print(f"Filtered empty rows: {n_before} -> {len(dataset)} non-empty rows")

    # Pack the corpus into fixed-length examples of exactly args.seq_length tokens (standard LM
    # packing): rows are tokenized (no per-row padding/truncation) and concatenated into one
    # token stream, and every seq_length-token block is one example (attention_mask all ones —
    # no padding, so no near-zero-gradient all-padding batches).
    #
    # Split: TRAIN is the packed prefix of the corpus (in corpus order, so blocks are coherent
    # continuous text); VALIDATION is packed from the END of the corpus, disjoint from training.
    seq_len = args.seq_length
    examples_needed = args.num_steps * args.batch_size
    n_val = round(args.eval_frac * examples_needed)
    n_train_eval = round(args.eval_frac * examples_needed)
    assert n_val >= 1, f"eval_frac {args.eval_frac} rounds to 0 val examples for {examples_needed} train examples"

    ordered_texts = list(dataset["text"])

    # Dataset TRAIN: first examples_needed blocks (streams from the front, stops early).
    train_ids, train_texts, train_rows = pack_examples(ordered_texts, tokenizer, seq_len, examples_needed)
    assert len(train_ids) == examples_needed, (
        f"Ran out of tokens: packed {len(train_ids)}/{examples_needed} training examples of "
        f"{seq_len} tokens. Use a larger dataset (e.g. wikitext-103), fewer steps, or a shorter "
        f"--seq_length."
    )

    # Dataset VAL: n_val blocks from the END of the corpus, disjoint from the training prefix. Size the
    # tail slice from the train packing's tokens/row (3x margin), pack it, take its last n_val.
    avg_tok_per_row = examples_needed * seq_len / train_rows
    tail_rows = math.ceil(n_val * seq_len / avg_tok_per_row * 3)
    val_start = len(ordered_texts) - tail_rows
    assert val_start >= train_rows, (
        f"Not enough held-out data for a {n_val}-example validation set from the end: training "
        f"used the first {train_rows} rows and validation needs ~{tail_rows} from the end, but "
        f"the corpus has only {len(ordered_texts)} rows. Use a larger dataset or fewer steps."
    )
    tail_ids, _, _ = pack_examples(ordered_texts[val_start:], tokenizer, seq_len, 10 ** 9)
    assert len(tail_ids) >= n_val, f"tail packed {len(tail_ids)} < {n_val} val examples; raise the margin"
    val_ids = tail_ids[-n_val:]   # the true end of the dataset
    print(f"Packed {len(train_ids)} train examples (first {train_rows} rows) and "
          f"{len(val_ids)} val examples (last {tail_rows} rows).")

    # Shuffle the TRAIN examples (order only, ids<->reporting-text aligned) so batches aren't
    # served in corpus order. DataLoader(shuffle=False) => batch `step` == examples
    # [step*bs : (step+1)*bs] of this shuffled order.
    perm = torch.randperm(len(train_ids), generator=torch.Generator().manual_seed(args.seed + 1)).tolist()
    train_ids = [train_ids[i] for i in perm]
    selected_texts = [train_texts[i] for i in perm]

    # A random eval_frac subset of the (shuffled) train examples for a final train-loss estimate.
    te_perm = torch.randperm(len(train_ids), generator=torch.Generator().manual_seed(args.seed + 2)).tolist()
    train_eval_ids = [train_ids[i] for i in te_perm[:n_train_eval]]

    tokenized_dataset = Dataset.from_dict({"input_ids": train_ids})
    tokenized_dataset.set_format("torch")
    dataloader = DataLoader(tokenized_dataset, batch_size=args.batch_size, shuffle=False)

    # Plain SGD (no momentum / weight decay) so the effective update is exactly -lr*grad.
    # Only the adapter tensors go in: the tracked base weights below carry requires_grad so
    # that backward writes dL/dW_t onto them, and the optimizer must never step those.
    #
    # In dual_lora each adapter gets its OWN learning rate via a separate SGD param group
    # (rowcapture at --rowcapture_lr, colcapture at --colcapture_lr); in colscale_lora the
    # column-scale vectors get --colscale_lr and the factors --lr (rowcolscale_lora: the
    # row-scale vectors additionally get --rowscale_lr); in default/peft mode all
    # adapter params share --lr. --lr is also the FFT reference lr for ΔW_fft = -lr*grad.
    lora_params = [p for n, p in lora_model.named_parameters() if "lora_" in n]
    assert args.lora_a_lr_mult == 1.0 or args.lora_type == "default", "--lora_a_lr_mult is for --lora_type default only"
    # --train_norms: one shared lr only; no clipping, since grad_norm (logged, and the clip) covers the adapter only.
    assert not args.train_norms or (args.lora_type == "default" and args.lora_a_lr_mult == 1.0 and args.grad_clip == 0), \
        "--train_norms: --lora_type default, --lora_a_lr_mult 1, --grad_clip 0"
    if args.lora_type == "colscale_lora":
        factor_params = [p for n, p in lora_model.named_parameters() if "lora_" in n and "lora_colscale" not in n]
        colscale_params = [p for n, p in lora_model.named_parameters() if "lora_colscale" in n]
        assert len(factor_params) + len(colscale_params) == len(lora_params)
        assert len(colscale_params) == len(factor_params) // 2, (
            f"expected one colscale vector per (A, B) pair, got {len(colscale_params)} vs {len(factor_params)} factors"
        )
        optimizer = make_optimizer([
            {"params": factor_params, "lr": args.lr},
            {"params": colscale_params, "lr": args.colscale_lr},
        ], args.optimizer, args.weight_decay, args.muon_momentum, args.muon_ns_steps, args.muon_scale)
        print(f"colscale_lora learning rates: factors lr={args.lr}  colscale lr={args.colscale_lr}  "
              f"({len(colscale_params)} colscale vectors)")
    elif args.lora_type == "rowcolscale_lora":
        factor_params = [p for n, p in lora_model.named_parameters()
                         if "lora_" in n and "lora_colscale" not in n and "lora_rowscale" not in n]
        colscale_params = [p for n, p in lora_model.named_parameters() if "lora_colscale" in n]
        rowscale_params = [p for n, p in lora_model.named_parameters() if "lora_rowscale" in n]
        assert len(factor_params) + len(colscale_params) + len(rowscale_params) == len(lora_params)
        assert len(colscale_params) == len(rowscale_params) == len(factor_params) // 2, (
            f"expected one colscale and one rowscale vector per (A, B) pair, got {len(colscale_params)} / "
            f"{len(rowscale_params)} vs {len(factor_params)} factors"
        )
        optimizer = make_optimizer([
            {"params": factor_params, "lr": args.lr},
            {"params": colscale_params, "lr": args.colscale_lr},
            {"params": rowscale_params, "lr": args.rowscale_lr},
        ], args.optimizer, args.weight_decay, args.muon_momentum, args.muon_ns_steps, args.muon_scale)
        print(f"rowcolscale_lora learning rates: factors lr={args.lr}  colscale lr={args.colscale_lr}  "
              f"rowscale lr={args.rowscale_lr}  ({len(colscale_params)} colscale + {len(rowscale_params)} rowscale vectors)")
    elif args.lora_type == "dual_lora":
        row_params = [p for n, p in lora_model.named_parameters() if "lora_" in n and "rowcapture" in n]
        col_params = [p for n, p in lora_model.named_parameters() if "lora_" in n and "colcapture" in n]
        assert len(row_params) + len(col_params) == len(lora_params), (
            "dual_lora: some lora params matched neither rowcapture nor colcapture "
            f"({len(row_params)}+{len(col_params)} != {len(lora_params)})"
        )
        optimizer = make_optimizer([
            {"params": row_params, "lr": args.rowcapture_lr},
            {"params": col_params, "lr": args.colcapture_lr},
        ], args.optimizer, args.weight_decay, args.muon_momentum, args.muon_ns_steps, args.muon_scale)
        print(f"dual_lora learning rates: rowcapture lr={args.rowcapture_lr}  "
              f"colcapture lr={args.colcapture_lr}  (FFT reference lr={args.lr})")
    elif args.lora_a_lr_mult == 1.0:
        # --train_norms: the norm weights are a second group at --lr; 1-D, so Muon steps them by its AdamW path.
        optimizer = make_optimizer([{"params": lora_params, "lr": args.lr}]
                                   + ([{"params": [p for _, p in norm_params], "lr": args.lr}] if norm_params else []),
                                   args.optimizer, args.weight_decay, args.muon_momentum, args.muon_ns_steps, args.muon_scale)
    else:
        # --lora_a_lr_mult: A at lr x mult, B at lr (the second LoRA hyperparameter, A's timescale init_A / lr_A).
        assert args.lora_type == "default", "--lora_a_lr_mult is implemented for --lora_type default only"
        a_params = [p for n, p in lora_model.named_parameters() if "lora_A" in n]
        b_params = [p for n, p in lora_model.named_parameters() if "lora_B" in n]
        assert len(a_params) == len(b_params) and len(a_params) + len(b_params) == len(lora_params), (
            f"{len(a_params)} lora_A + {len(b_params)} lora_B params vs {len(lora_params)} lora params")
        optimizer = make_optimizer([
            {"params": a_params, "lr": args.lr * args.lora_a_lr_mult},
            {"params": b_params, "lr": args.lr},
        ], args.optimizer, args.weight_decay, args.muon_momentum, args.muon_ns_steps, args.muon_scale)
    if args.lora_type == "default":
        print(f"LoRA learning rates: A lr={args.lr * args.lora_a_lr_mult}  B lr={args.lr}  "
              f"(--lora_a_lr_mult {args.lora_a_lr_mult})")
    print(f"Optimizer: {args.optimizer}  weight_decay={args.weight_decay}"
          + (f"  muon momentum={args.muon_momentum} ns_steps={args.muon_ns_steps} scale={args.muon_scale}"
             if args.optimizer == "muon" else ""))
    lora_param_ids = {id(p) for p in lora_params}
    # --lr_schedule / --warmup_steps scale every group's lr by the same per-step factor.
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    print(f"LR schedule: {args.lr_schedule}  warmup_steps={args.warmup_steps}  min_lr_ratio={args.min_lr_ratio}  "
          f"grad_clip={args.grad_clip}")

    # The FFT gradient needs no second model. Every tracked layer computes y = W_t x (+ b) for
    # its effective weight W_t, so dL/dW_t = Σ_tokens (dL/dy)_tok x_tok^T: a forward hook keeps
    # the layer's input x and a tensor hook on its output keeps dL/dy from the same backward
    # pass the LoRA side uses, and the outer product is taken in float32 below. (Reading
    # base_layer.weight.grad instead — as before — is exact only for adapters that ADD to the
    # base path, W_t = W_base + ΔW; DoRA rescales the base path, so its base-weight gradient is
    # dL/dW_t with each row scaled by m/‖W_t‖. The hook form is exact for both. The additive
    # case was checked against a merged FFT copy over 100 steps: fp32 cosine 1.000000, rel
    # err <= 7e-4.) Base weights never enter the optimizer, so they drift by exactly 0.
    tracked_modules = {layer_key: navigate(lora_model.base_model.model, layer_name)
                       for layer_key, layer_name in target_layers.items()}
    for module in tracked_modules.values():
        assert not any(id(p) in lora_param_ids for p in module.base_layer.parameters()), "base weight is in the optimizer"
    captured = {}   # layer_key -> {'x': input (tokens, in), 'grad_out': dL/dy (tokens, out)}
    capture_paused = {'on': False}   # set around forwards outside training steps (mid-run validation)
    capture_G = {}   # --micro_batch_size: layer_key -> dL/dW_t summed over the step's micro-batches (float64)

    def make_capture_hook(layer_key):
        def forward_hook(module, inputs, output):
            if capture_paused['on']:
                return
            captured[layer_key] = {'x': inputs[0].detach().reshape(-1, inputs[0].shape[-1])}

            def grad_hook(g):
                captured[layer_key]['grad_out'] = g.detach().reshape(-1, g.shape[-1])
                if n_micro > 1:
                    G = captured[layer_key]['grad_out'].double().T @ captured[layer_key]['x'].double()
                    capture_G[layer_key] = G if layer_key not in capture_G else capture_G[layer_key] + G
            output.register_hook(grad_hook)
        return forward_hook

    capture_handles = [module.register_forward_hook(make_capture_hook(layer_key))
                       for layer_key, module in tracked_modules.items()]

    lora_model.train()

    # W_t of each tracked layer before the first step; each step's post-update probe becomes
    # the next step's pre-update weight (nothing but optimizer.step() changes the adapter).
    w_eff = {layer_key: probe_effective_weight(module) for layer_key, module in tracked_modules.items()}

    # --shadow_fft: a second FFT reference that uses the run's own optimizer. One float64 copy of each
    # tracked W gets an optimizer built by the same make_optimizer call (same --optimizer and hyperparameters,
    # lr = --lr). Every step the copy is reset to LoRA's W_t, given the full-weight gradient dL/dW_t from the
    # hooks, and stepped; the step it takes is the reference, and only its optimizer state (Adam moments /
    # Muon momentum, built from the gradients along LoRA's path) carries over. It never changes the model.
    if args.shadow_fft:
        assert args.grad_clip == 0, "--shadow_fft has no FFT-side clipping; use --grad_clip 0"
        shadow_params = {layer_key: torch.nn.Parameter(w.clone()) for layer_key, w in w_eff.items()}
        shadow_opt = make_optimizer([{"params": list(shadow_params.values()), "lr": args.lr}], args.optimizer,
                                    args.weight_decay, args.muon_momentum, args.muon_ns_steps, args.muon_scale)

    # Stream metrics to disk as they are produced, so an interrupted run keeps every step up
    # to the last completed one.
    metrics_csv = output_dir / "metrics.csv"
    # colscale_lora only: the update splits as s·(B'A'−BA)diag(c') [the factor move, column-
    # rescaled] + s·BA·diag(c'−c) [the pure column-scale move]; both norms plus c's summary
    # statistics per tracked layer are logged so the page can show which term produces the
    # column pattern and whether c moves at all under --colscale_lr.
    # rowcolscale_lora: three terms, diag(rw')(B'A'−BA)diag(c') [factor] + diag(rw')BA diag(c'−c)
    # [colscale] + diag(rw'−rw)BA diag(c) [rowscale], plus rw's summary statistics.
    COLSCALE_COLS = ['norm_term_factor', 'norm_term_colscale', 'colscale_mean', 'colscale_std',
                     'colscale_min', 'colscale_max']
    ROWCOLSCALE_COLS = COLSCALE_COLS + ['norm_term_rowscale', 'rowscale_mean', 'rowscale_std',
                                        'rowscale_min', 'rowscale_max']
    # --shadow_fft: the same comparison against the shadow-optimizer reference, prefixed sh_.
    SHADOW_COLS = ['sh_cosine', 'sh_norm_ratio', 'sh_norm_fft'] + [f"sh_{c}" for c in capture_cols]
    fieldnames = (['step', 'layer', 'lora_loss', 'fft_loss', 'lr', 'grad_norm', 'cosine', 'norm_ratio', 'mse',
                   'norm_lora', 'norm_fft', 'lora_effective_rank', 'fft_effective_rank',
                   'lora_stable_rank', 'fft_stable_rank', 'rank_bound_2r']
                  + capture_cols
                  + STANDOUT_COLS
                  + (COLSCALE_COLS if args.lora_type == "colscale_lora" else [])
                  + (ROWCOLSCALE_COLS if args.lora_type == "rowcolscale_lora" else [])
                  + (SHADOW_COLS if args.shadow_fft else [])
                  + ['batch_n_chars', 'batch_text'])
    metrics_file = open(metrics_csv, "w", newline="")
    metrics_writer = csv.DictWriter(metrics_file, fieldnames=fieldnames)
    metrics_writer.writeheader()

    # batch_text is the same for all three layer rows of a step, and duplicating it
    # dominated the file size, so it is written on the bottom-layer row only.
    batch_text_layer = next(iter(target_layers))  # Picks of one the target layers by name
    batch_text_dup = f"(same as the {batch_text_layer} row for this step)"

    # Running sums for the end-of-run diagnostics, which no longer have the rows in memory.
    norm_sums = {layer_key: {'n': 0, 'lora': 0.0, 'fft': 0.0} for layer_key in target_layers}
    # --profile_from_step N > 0: per-step row/col norm profiles of both deltas for steps >= N, saved to
    # profiles.pt at the end, so a separately trained FFT run can be compared at matched steps.
    profiles = {layer_key: {'step': [], 'lora_row': [], 'lora_col': [], 'fft_row': [], 'fft_col': [],
                            **({'sh_row': [], 'sh_col': []} if args.shadow_fft else {})}
                for layer_key in target_layers}

    # --monitor: every-step metrics for every adapted layer from factored updates, and function-space metrics on the
    # next batch (update_monitor.py, METRICS_DESIGN.md). It replaces the dense per-step path in the loop below.
    assert args.monitor or (args.fs_mode == "jvp" and args.fs_dtype == "float32" and args.fs_every == 1 and args.fs_batch == 1
                            and args.shadow_lr is None and args.sgd_ref_lr is None), \
        "--fs_mode/--fs_dtype/--fs_every/--fs_batch/--shadow_lr/--sgd_ref_lr apply to --monitor only"
    monitor_v2 = args.monitor and args.fs_mode != "jvp"
    micro_bs = args.batch_size if args.micro_batch_size is None else args.micro_batch_size
    assert args.batch_size % micro_bs == 0, f"--micro_batch_size {micro_bs} does not divide --batch_size {args.batch_size}"
    n_micro = args.batch_size // micro_bs
    # Monitor v1 reads one forward's X and dL/dy; monitor v2's hooks and the dense 3-layer path's capture_G sum over
    # micro-batches.
    assert n_micro == 1 or monitor_v2 or not args.monitor, \
        "--micro_batch_size < --batch_size needs monitor v2 (--fs_mode two_stream/exact) or no --monitor"
    assert not (args.save_checkpoints or args.resume_from) or monitor_v2, "--save_checkpoints/--resume_from need monitor v2"
    # 15 checkpoint steps: these steps of a 10k-step run, scaled to --num_steps
    ckpt_steps = (sorted({round(s * args.num_steps / 10000) for s in
                          (0, 50, 100, 200, 400, 700, 1000, 1500, 2000, 3000, 4000, 5500, 7000, 8500, 10000)})
                  if args.save_checkpoints else [])
    eval_batch = max(micro_bs, 8)  # bs64 one pass at eval runs out of memory (check B, 26335898)
    assert args.match_dynamics == "none" or (args.monitor and args.fs_mode == "two_stream"), \
        "--match_dynamics needs --monitor --fs_mode two_stream"
    assert (args.lora_update == "shadow_proj") == (args.proj_space is not None), "--proj_space goes with --lora_update shadow_proj"
    assert args.lora_update == "shadow_proj" or not args.proj_error_feedback, "--proj_error_feedback goes with --lora_update shadow_proj"
    assert args.lora_update == "optimizer" or (
        args.monitor and args.fs_mode == "two_stream" and args.lora_type == "default" and args.lora_a_lr_mult == 1.0
        and args.match_dynamics == "none" and not args.train_norms), \
        "--lora_update shadow_proj: --monitor --fs_mode two_stream, --lora_type default, --lora_a_lr_mult 1, no --match_dynamics / --train_norms"
    if args.monitor:
        assert args.shadow_fft, "--monitor needs --shadow_fft (the run's-optimizer reference)"
        assert args.grad_clip == 0 and args.weight_decay == 0, "--monitor steps its shadows from zero: needs --grad_clip 0 --weight_decay 0"
        assert args.lora_type in ("default", "dual_lora", "colscale_lora"), f"--monitor has factored deltas for default/dual_lora/colscale_lora only, not {args.lora_type}"
        assert args.svd_every > 0, "--monitor needs --svd_every N"
        fs_dtype = {"float32": torch.float32, "float64": torch.float64}[args.fs_dtype]
        probe_model = load_model(args.model_name, device_map=args.device, torch_dtype=fs_dtype)["model"]
        probe_model.set_attn_implementation("eager")
        if fs_dtype == torch.float64:
            # transformers' Qwen3 rounds RMSNorm and the attention softmax to float32; keep the probe float64 throughout.
            n_norms = make_full_precision(probe_model)
            print(f"monitor: float64 probe made full precision ({n_norms} RMSNorms, eager_full_precision attention)")
        probe_model.eval()
        probe_model.requires_grad_(False)
        monitor = UpdateMonitor(
            lora_model=lora_model, probe_model=probe_model, adapter_names=adapter_names,
            make_shadow_optimizer=lambda params: make_optimizer(
                [{"params": params, "lr": args.lr}], args.optimizer, args.weight_decay,
                args.muon_momentum, args.muon_ns_steps, args.muon_scale),
            topk_fracs=topk_fracs, capture_cols=capture_cols, tracked_layers=target_layers, output_dir=output_dir,
            num_steps=args.num_steps, flush_every=100, chunk_every=1000, profile_from_step=args.profile_from_step,
            metrics_writer=metrics_writer, batch_text_layer=batch_text_layer, batch_text_dup=batch_text_dup,
            rank_bound=rank_bound, profiles=profiles, norm_sums=norm_sums,
            # Random baseline Δ_rp: rank = the adapter's rank r (rank_bound is 2r), own generator seeded with --seed.
            random_rank=rank_bound // 2, random_seed=args.seed,
            fs_mode=args.fs_mode, fs_dtype=fs_dtype, fs_every=args.fs_every, sgd_ref=True,
            colscale=args.lora_type == "colscale_lora", fs_batch=args.fs_batch, norm_params=norm_params)
        # Checkpoint asserts: the factored LoRA delta against the float64 probe, and the monitor's fp32 shadow against
        # the float64 3-layer shadow (Muon's Newton-Schulz runs in bf16, so its two shadows are not bit-equal).
        FACTORED_VS_PROBE_TOL = 1e-4
        SHADOW_F32_VS_F64_TOL = {"sgd": 1e-5, "adamw": 1e-4, "muon": 5e-2}[args.optimizer]
        monitor_next_ids = None
        # --match_dynamics (match_dynamics.py): LoRA's applied step matched to the FFT shadow's every step
        matcher = (DynamicsMatcher(monitor, args.match_dynamics, args.match_kappa_max, args.match_dynamics_check, output_dir)
                   if args.match_dynamics != "none" else None)
        # --lora_update shadow_proj (shadow_proj.py): LoRA's step is the shadow's step projected onto its factors
        projector = (ShadowProjector(monitor, args.proj_space, args.proj_damping, args.proj_error_feedback, output_dir)
                     if args.lora_update == "shadow_proj" else None)
        if monitor_v2:
            # Probe sequences: (ids, mask), mask[t] = position t has a next token in the sequence.
            probe_mask = torch.arange(seq_len, device=args.device) < seq_len - 1
            to_probe = lambda ids: [(row, probe_mask) for row in ids]
            # Fixed validation probe for the checkpoints: the first 64 validation sequences.
            val_probe = to_probe(torch.tensor(val_ids[:64], dtype=torch.long, device=args.device))
            layer_index = {dotted: (g, l) for g in monitor.groups for l, dotted in enumerate(g['names'])}

    # --save_checkpoints: checkpoints/stepNNNNN.pt and one checkpoints.csv row each (step, tokens seen, full validation
    # loss). Taken at the top of the loop, at W_step; the last one after the loop.
    def save_checkpoint(step_done):
        ckpt_dir = output_dir / "checkpoints"
        ckpt_dir.mkdir(exist_ok=True)
        path = ckpt_dir / f"step{step_done:05d}.pt"
        torch.save({'step': step_done, 'tokens_seen': step_done * args.batch_size * seq_len,
                    'adapter': {n: p.detach().clone() for n, p in lora_model.named_parameters() if "lora_" in n},
                    **({'norms': {n: p.detach().clone() for n, p in norm_params}} if norm_params else {}),
                    'optimizer': optimizer.state_dict(), 'monitor': monitor.state_dict(),
                    **({'shadow_proj': projector.state_dict()} if projector is not None else {}),
                    'shadow_opt64': shadow_opt.state_dict(),
                    'rng': {'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all(),
                            'numpy': np.random.get_state(), 'python': random.getstate()},
                    'norm_sums': norm_sums, 'profiles': profiles}, path)
        return path

    def checkpoint_val_loss():
        capture_paused['on'] = True
        with monitor.pause():
            loss = evaluate_mean_loss(lora_model, val_ids, args.device, eval_batch)
        capture_paused['on'] = False
        return loss

    if args.save_checkpoints:
        ckpt_file = open(output_dir / "checkpoints.csv", "w", newline="")
        ckpt_writer = csv.writer(ckpt_file)
        ckpt_writer.writerow(['step', 'tokens_seen', 'val_loss', 'file'])
        print(f"Checkpoints at steps {ckpt_steps}")
    start_step = 0
    if args.resume_from:
        # on the CPU: optimizer.load_state_dict moves the state to each parameter's device and keeps 'step' as saved
        ck = torch.load(args.resume_from, map_location='cpu', weights_only=False)
        start_step = ck['step']
        lora_named = {n: p for n, p in lora_model.named_parameters() if "lora_" in n}
        assert lora_named.keys() == ck['adapter'].keys(), "checkpoint adapter names differ"
        with torch.no_grad():
            for n, p in lora_named.items():
                p.copy_(ck['adapter'][n])
        assert ('norms' in ck) == bool(norm_params), "checkpoint and run differ in --train_norms"
        if norm_params:
            assert dict(norm_params).keys() == ck['norms'].keys(), "checkpoint norm names differ"
            with torch.no_grad():
                for n, p in norm_params:
                    p.copy_(ck['norms'][n])
        optimizer.load_state_dict(ck['optimizer'])
        monitor.load_state_dict(ck['monitor'])
        assert ('shadow_proj' in ck) == (projector is not None), "checkpoint and run differ in --lora_update shadow_proj"
        if projector is not None:
            projector.load_state_dict(ck['shadow_proj'])
        shadow_opt.load_state_dict(ck['shadow_opt64'])
        torch.set_rng_state(ck['rng']['torch'])
        torch.cuda.set_rng_state_all(ck['rng']['cuda'])
        np.random.set_state(ck['rng']['numpy'])
        random.setstate(ck['rng']['python'])
        for key in norm_sums:
            norm_sums[key].update(ck['norm_sums'][key])
            for k in profiles[key]:
                profiles[key][k].extend(ck['profiles'][key][k])
        monitor_next_ids = torch.tensor(train_ids[start_step * args.batch_size:(start_step + 1) * args.batch_size],
                                        dtype=torch.long, device=args.device)
        print(f"Resumed from {args.resume_from} at step {start_step} ({ck['tokens_seen']} tokens seen)")

    for step, batch in enumerate(dataloader):
        if step >= args.num_steps:
            break
        if step < start_step:
            continue
        if step in ckpt_steps:
            path = save_checkpoint(step) if not (args.resume_from and step == start_step) else args.resume_from
            ckpt_val_loss = checkpoint_val_loss()
            ckpt_writer.writerow([step, step * args.batch_size * seq_len, ckpt_val_loss, str(path)])
            ckpt_file.flush()
            print(f"Checkpoint step {step}: val loss {ckpt_val_loss:.4f} ({path})")

        print(f"\n=== Step {step + 1}/{args.num_steps} ===")

        # Texts that make up this batch (in order).
        bs = batch["input_ids"].shape[0]
        batch_texts = selected_texts[step * args.batch_size: step * args.batch_size + bs]
        batch_text_full = " ||| ".join(t.strip() for t in batch_texts)
        batch_n_chars = sum(len(t) for t in batch_texts)
        caption = "  |  ".join(f"[{j}] {truncate_text(t)}" for j, t in enumerate(batch_texts))
        print("Batch rows: " + "  |  ".join(f"[{j}] {truncate_text(t, 60)}" for j, t in enumerate(batch_texts)))

        # Make inputs to the model. Packed examples have no padding, so attention is all ones.
        input_ids = batch["input_ids"].to(args.device)
        attention_mask = torch.ones_like(input_ids)
        labels = input_ids.clone()

        # ---------- One forward/backward, yielding BOTH effective updates ----------
        optimizer.zero_grad()
        captured.clear()
        capture_G.clear()
        if n_micro == 1:
            outputs = lora_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            lora_loss = loss.item()
        else:
            # Equal-length sequences: the batch's mean loss is the mean of the micro-batch means.
            lora_loss = 0.0
            for j in range(n_micro):
                sl = slice(j * micro_bs, (j + 1) * micro_bs)
                outputs = lora_model(input_ids=input_ids[sl], attention_mask=attention_mask[sl], labels=labels[sl])
                (outputs.loss / n_micro).backward()
                lora_loss += outputs.loss.item() / n_micro
        # Global L2 norm of all adapter grads before clipping; --grad_clip 0 leaves them unscaled.
        grad_norm = torch.nn.utils.clip_grad_norm_(
            lora_params, args.grad_clip if args.grad_clip > 0 else math.inf).item()
        lr_mult = lr_multiplier(step, args.num_steps, args.lr_schedule, args.warmup_steps, args.min_lr_ratio)
        for group, base_lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base_lr * lr_mult
        step_lr = args.lr * lr_mult
        # --monitor references: the shadow optimizer's and the SGD reference step's lr, on the same schedule.
        shadow_step_lr = (args.lr if args.shadow_lr is None else args.shadow_lr) * lr_mult
        sgd_ref_step_lr = (args.lr if args.sgd_ref_lr is None else args.sgd_ref_lr) * lr_mult
        # Both sides are measured on this single pass at W_t, so there is one loss, not two.
        fft_loss = lora_loss
        print(f"Loss at W_t (shared by LoRA and FFT): {lora_loss:.4f}")

        if args.monitor:
            checkpoint = (step % args.plot_every == 0) or (step == args.num_steps - 1)
            svd_step = (step == 0) or ((step + 1) % args.svd_every == 0)
            if step > 0:
                assert torch.equal(input_ids, monitor_next_ids), f"step {step + 1}: batch is not the previous step's next batch"
            monitor_next_ids = (torch.tensor(train_ids[(step + 1) * args.batch_size:(step + 2) * args.batch_size],
                                             dtype=torch.long, device=args.device)
                                if step + 1 < args.num_steps else None)
            if checkpoint:
                w_pre = {layer_key: probe_effective_weight(module) for layer_key, module in tracked_modules.items()}
            monitor.before_step(step + 1, step_lr, shadow_step_lr, sgd_ref_step_lr, 0.0)
            # The float64 3-layer shadow, stepped from zero like the monitor's (weight decay 0), checks its fp32 shadow.
            # Its gradient: v1 from the hooks' X and dL/dy in float64; v2 the monitor's summed G (all micro-batches).
            for group in shadow_opt.param_groups:
                group["lr"] = shadow_step_lr
            with torch.no_grad():
                for layer_key, sp in shadow_params.items():
                    sp.zero_()
                    if monitor_v2:
                        g, l = layer_index[target_layers[layer_key]]
                        sp.grad = g['G'][l].double()
                    else:
                        sp.grad = captured[layer_key]['grad_out'].double().T @ captured[layer_key]['x'].double()
            shadow_opt.step()
            # --match_dynamics proj_fs_ls and --lora_update shadow_proj replace the LoRA optimizer's step; fs_ls rescales it
            if args.match_dynamics != "proj_fs_ls" and projector is None:
                optimizer.step()
            if projector is not None:
                projector.step(step + 1)
            if matcher is not None:
                matcher.step(step + 1, to_probe(input_ids))
            if monitor_v2:
                tracked = monitor.after_step_v2(
                    step + 1, lora_loss, grad_norm, to_probe(input_ids),
                    to_probe(monitor_next_ids) if monitor_next_ids is not None else None, svd_step, checkpoint,
                    batch_n_chars, batch_text_full, val_probe if step in ckpt_steps else None)
            else:
                tracked = monitor.after_step(step + 1, lora_loss, grad_norm, monitor_next_ids, svd_step, checkpoint,
                                             batch_n_chars, batch_text_full)
            if checkpoint:
                print("  monitor (function space): "
                      + "  ".join(f"{k}={tracked[batch_text_layer]['monitor_global'][k]:.4g}"
                                  for k in (('kl_sh', 'kl_rel_sh', 'logit_fcos_sh', 'hid_cos_sh', 'kl_rel_sgd', 'logit_fcos_sgd')
                                            if not monitor_v2 else
                                            ('ex_kl_sh_nxt', 'ex_kl_rel_m_sh_nxt', 'ex_logit_fcos_m_sh_nxt',
                                             'ex_hid_cos_m_sh_nxt', 'ex_dL_m_nxt', 'ex_dL_m_cur'))))
                for layer_key, module in tracked_modules.items():
                    t = tracked[layer_key]
                    lora_delta, fft_delta = t['lora_delta'], t['fft_delta']
                    probed = (probe_effective_weight(module) - w_pre[layer_key]).float()
                    factored_rel_err = ((lora_delta - probed).norm() / probed.norm()).item()
                    assert factored_rel_err < FACTORED_VS_PROBE_TOL, (
                        f"step {step + 1} {layer_key}: factored delta differs from probed W_t+1 − W_t (rel err {factored_rel_err:.3e})")
                    sh64 = shadow_params[layer_key].detach().float()
                    shadow_rel_err = ((t['shadow_delta'] - sh64).norm() / sh64.norm()).item()
                    assert shadow_rel_err < SHADOW_F32_VS_F64_TOL, (
                        f"step {step + 1} {layer_key}: fp32 shadow differs from float64 shadow (rel err {shadow_rel_err:.3e})")
                    lora_so, fft_so = axis_standouts(lora_delta), axis_standouts(fft_delta)
                    lora_sv, fft_sv = torch.linalg.svdvals(lora_delta), torch.linalg.svdvals(fft_delta)
                    m = t['monitor_metrics']
                    print(f"  {layer_key}:")
                    print(f"    vs SGD ref: cosine={m['cos_sgd']:.4f} norm_ratio={m['norm_ratio_sgd']:.4f} "
                          f"row/col corr={m['sgd_row_profile_corr']:.3f}/{m['sgd_col_profile_corr']:.3f}   "
                          f"vs shadow: cosine={m['cos_sh']:.4f} norm_ratio={m['norm_ratio_sh']:.4f} "
                          f"row/col corr={m['sh_row_profile_corr']:.3f}/{m['sh_col_profile_corr']:.3f}")
                    sfx = "_cur" if monitor_v2 else ""
                    print(f"    layer output: cos sgd/sh={m['out_cos_sgd' + sfx]:.4f}/{m['out_cos_sh' + sfx]:.4f}  "
                          f"rel err sgd/sh={m['out_rel_err_sgd' + sfx]:.3e}/{m['out_rel_err_sh' + sfx]:.3e}")
                    print(f"    factored-vs-probed delta rel err={factored_rel_err:.2e}  "
                          f"fp32-vs-float64 shadow rel err={shadow_rel_err:.2e}")
                    if args.lora_type == "dual_lora":
                        save_dual_comparison_heatmap(
                            t['per_adapter_delta']["rowcapture"], t['per_adapter_delta']["colcapture"],
                            lora_delta, fft_delta, layer_key, step + 1, heatmaps_dir, caption=caption)
                    else:
                        save_comparison_heatmap(lora_delta, fft_delta, layer_key, step + 1, heatmaps_dir,
                                                caption=caption, lora_standouts=lora_so, fft_standouts=fft_so)
                    save_spectrum_plot(lora_sv, fft_sv, layer_key, step + 1, spectra_dir, rank_bound, caption=caption)
                    if args.save_tensors:
                        torch.save({
                            'lora_delta': lora_delta.cpu(),
                            'fft_delta': fft_delta.cpu(),
                            'lora_singular_values': lora_sv.cpu(),
                            'fft_singular_values': fft_sv.cpu(),
                            'metrics': {
                                'cosine': m['cos_sgd'], 'norm_ratio': m['norm_ratio_sgd'], 'mse': m['mse_sgd'],
                                'norm_lora': m['norm_lora'], 'norm_fft': m['norm_sgd'],
                                'lora_effective_rank': effective_rank(lora_sv), 'fft_effective_rank': effective_rank(fft_sv),
                                'lora_stable_rank': stable_rank(lora_sv), 'fft_stable_rank': stable_rank(fft_sv),
                                'rank_bound_2r': rank_bound,
                            },
                            'shadow_delta': t['shadow_delta'].cpu(),
                            'shadow_delta_float64': shadow_params[layer_key].detach().cpu(),
                            'monitor_metrics': m,
                            'monitor_global': t['monitor_global'],
                        }, tensors_dir / f"step{step+1:03d}_{layer_key}.pt")
            metrics_file.flush()
            continue

        # Record pre-update A_t, B_t (float) per active adapter for tracked layers (and the
        # column scale c_t for colscale_lora, plus the row scale rw_t for rowcolscale_lora).
        # Used for the per-adapter / per-term
        # decompositions below; the combined delta itself comes from the W_t probe.
        # #TODO: Check scaling
        pre_update = {}
        for layer_key, module in tracked_modules.items():
            # Nested dict, one for each LoRA
            pre_update[layer_key] = {
                name: {
                    'A': module.lora_A[name].weight.detach().float().clone(),
                    'B': module.lora_B[name].weight.detach().float().clone(),
                    'scaling': module.scaling[name],
                }
                for name in adapter_names
            }
            if args.lora_type in ("colscale_lora", "rowcolscale_lora"):
                pre_update[layer_key]["default"]['c'] = module.col_scale("default").detach().float().clone()
            if args.lora_type == "rowcolscale_lora":
                pre_update[layer_key]["default"]['rw'] = module.row_scale("default").detach().float().clone()

        # ---------- FFT effective update: ΔW_fft = -lr * dL/dW_t ----------
        # dL/dW_t = grad_out^T x over the batch's tokens (see the hook comment above).
        # This is the weight change a plain-SGD FFT step would apply, and it is exact ONLY
        # for plain SGD at a constant lr: any lr schedule, momentum, or adaptive optimizer
        # transforms the gradient before it reaches the weight, and -lr*grad stops being the
        # move that optimizer would make. So don't add those without compensating here.
        # (--lr_schedule / --warmup_steps: compensated, the reference uses this step's scheduled
        # lr. --grad_clip clips only the adapter grads, not this reference, so clipping steps
        # shrink norm_ratio; cosine and profile correlations are unaffected.)
        # (--optimizer adamw/muon: the reference is still this plain-SGD step at --lr, by
        # decision 2026-10-03, so cosine/profile correlations compare LoRA's AdamW/Muon move
        # against the SGD direction, and norm_ratio is not a like-for-like step size.)
        # (--micro_batch_size: dL/dW_t summed over the micro-batches by the hooks.)
        fft_deltas = {
            layer_key: -step_lr * (cap['grad_out'].float().T @ cap['x'].float() if n_micro == 1
                                   else capture_G[layer_key].float())
            for layer_key, cap in captured.items()
        }
        assert fft_deltas.keys() == target_layers.keys(), f"hooks captured {list(captured)} for {list(target_layers)}"
        if args.shadow_fft:
            for group in shadow_opt.param_groups:
                group["lr"] = step_lr
            with torch.no_grad():
                for layer_key, sp in shadow_params.items():
                    sp.copy_(w_eff[layer_key])
                    sp.grad = (captured[layer_key]['grad_out'].double().T @ captured[layer_key]['x'].double()
                               if n_micro == 1 else capture_G[layer_key])
            shadow_opt.step()
            shadow_deltas = {layer_key: (sp.detach() - w_eff[layer_key]).float() for layer_key, sp in shadow_params.items()}

        # ---------- LoRA SGD step, then LoRA effective update Δ(BA) ----------
        optimizer.step()

        # Save the heavy per-step figures/log only at sampled checkpoints; metrics stay per-step.
        checkpoint = (step % args.plot_every == 0) or (step == args.num_steps - 1)

        for layer_key, module in tracked_modules.items():
            pre = pre_update[layer_key]
            # Combined LoRA effective update = W_{t+1} − W_t from the float64 probe of the
            # layer (variant-agnostic), then float32 like every other metric input.
            w_eff_new = probe_effective_weight(module)
            lora_delta = (w_eff_new - w_eff[layer_key]).float()
            w_eff[layer_key] = w_eff_new
            fft_delta = fft_deltas[layer_key]

            # Variant-specific decomposition of the same delta from the explicit factors, in
            # float32 (bf16 cancellation avoided): per adapter for default/dual_lora (the dual
            # 4-panel heatmap), the factor / column-scale (/ row-scale) terms for colscale_lora
            # (rowcolscale_lora). Each must
            # reproduce the probed delta; nothing explicit exists for a generic peft variant.
            colscale_terms = None
            if args.lora_type in ("default", "dual_lora"):
                per_adapter_delta = {}
                for name in adapter_names:
                    A_new = module.lora_A[name].weight.detach().float()
                    B_new = module.lora_B[name].weight.detach().float()
                    p = pre[name]
                    # TODO: Not essential: Should we do subtraction after the multiplication, couldn't we do the subtraction A-A, B-B before? Might want to find out which has better numerical properties.
                    per_adapter_delta[name] = p['scaling'] * (B_new @ A_new - p['B'] @ p['A'])
                explicit_delta = sum(per_adapter_delta.values())
                # float32 rounding floor of the explicit delta (the probed side is float64): each rank-r product
                # B A has elementwise error <= r u |B||A| (u = eps/2), the subtraction and scaling add ~u, and
                # || |B||A| ||_F <= ||B||_F ||A||_F; with eps for u this is a 2x-margin bound. It only matters when
                # the step is tiny against s B A (a cosine schedule decayed to ~1e-4: rel err ~1.6e-2, Dec 12).
                eps32 = torch.finfo(torch.float32).eps
                explicit_floor = sum(
                    pre[name]['scaling'] * (pre[name]['A'].shape[0] + 1) * eps32 * (
                        module.lora_B[name].weight.detach().float().norm() * module.lora_A[name].weight.detach().float().norm()
                        + pre[name]['B'].norm() * pre[name]['A'].norm())
                    for name in adapter_names).item()
            elif args.lora_type == "colscale_lora":
                p = pre["default"]
                A_new = module.lora_A["default"].weight.detach().float()
                B_new = module.lora_B["default"].weight.detach().float()
                c_new = module.col_scale("default").detach().float()
                colscale_terms = {
                    'factor': p['scaling'] * (B_new @ A_new - p['B'] @ p['A']) * c_new[None, :],
                    'colscale': p['scaling'] * (p['B'] @ p['A']) * (c_new - p['c'])[None, :],
                }
                explicit_delta = colscale_terms['factor'] + colscale_terms['colscale']
                explicit_floor = 0.0   # no rounding floor derived for this variant: relative test only, as before
            elif args.lora_type == "rowcolscale_lora":
                p = pre["default"]
                A_new = module.lora_A["default"].weight.detach().float()
                B_new = module.lora_B["default"].weight.detach().float()
                c_new = module.col_scale("default").detach().float()
                rw_new = module.row_scale("default").detach().float()
                BA_old = p['B'] @ p['A']
                colscale_terms = {
                    'factor': p['scaling'] * rw_new[:, None] * (B_new @ A_new - BA_old) * c_new[None, :],
                    'colscale': p['scaling'] * rw_new[:, None] * BA_old * (c_new - p['c'])[None, :],
                    'rowscale': p['scaling'] * (rw_new - p['rw'])[:, None] * BA_old * p['c'][None, :],
                }
                explicit_delta = colscale_terms['factor'] + colscale_terms['colscale'] + colscale_terms['rowscale']
                explicit_floor = 0.0   # no rounding floor derived for this variant: relative test only, as before
            elif args.lora_type == "peft":
                explicit_delta = None
            else:
                raise Exception(f"Lora Type {args.lora_type} Unknown")
            if explicit_delta is not None:
                explicit_rel_err = ((explicit_delta - lora_delta).norm() / lora_delta.norm()).item()
                explicit_err = (explicit_delta - lora_delta).norm().item()
                # Passes at 1e-2 relative, or within the float32 rounding floor of the explicit side.
                assert explicit_rel_err < 1e-2 or explicit_err <= explicit_floor, (
                    f"step {step + 1} {layer_key}: explicit delta differs from probed W_t+1 − W_t "
                    f"(rel err {explicit_rel_err:.3e}; abs err {explicit_err:.3e}, float32 floor {explicit_floor:.3e})"
                )

            # ---- Metrics ----
            cos = torch.nn.functional.cosine_similarity(
                lora_delta.flatten(), fft_delta.flatten(), dim=0).item()
            norm_lora = lora_delta.norm().item()
            norm_fft = fft_delta.norm().item()
            norm_ratio = norm_lora / (norm_fft + 1e-12)
            mse = torch.nn.functional.mse_loss(lora_delta, fft_delta).item()

            # ---- Singular value spectra (full) ----
            lora_sv = torch.linalg.svdvals(lora_delta)
            fft_sv = torch.linalg.svdvals(fft_delta)
            lora_erank, lora_srank = effective_rank(lora_sv), stable_rank(lora_sv)
            fft_erank, fft_srank = effective_rank(fft_sv), stable_rank(fft_sv)

            # ---- Row/col magnitude-capture: how much of FFT's high-magnitude
            #      row/column structure LoRA reproduces (general similarity + top-k) ----
            capture = magnitude_capture(lora_delta, fft_delta, topk_fracs)

            # ---- Natural standout rows/cols per matrix (PR soft count + Otsu hard count) ----
            lora_so = axis_standouts(lora_delta)
            fft_so = axis_standouts(fft_delta)

            # ---- Accumulate a row for metrics.csv (every step) ----
            # Some of these are constant across target layers (e.g., lora_loss, step)
            row = {
                'step': step + 1, 'layer': layer_key,
                'lora_loss': lora_loss, 'fft_loss': fft_loss,
                'lr': step_lr, 'grad_norm': grad_norm,
                'cosine': cos, 'norm_ratio': norm_ratio, 'mse': mse,
                'norm_lora': norm_lora, 'norm_fft': norm_fft,
                'lora_effective_rank': lora_erank, 'fft_effective_rank': fft_erank,
                'lora_stable_rank': lora_srank, 'fft_stable_rank': fft_srank,
                'rank_bound_2r': rank_bound,
            }
            row.update({c: capture[c] for c in capture_cols})
            row.update(standout_row(lora_so, fft_so))
            if args.shadow_fft:
                shadow_delta = shadow_deltas[layer_key]
                sh_capture = magnitude_capture(lora_delta, shadow_delta, topk_fracs)
                row.update({
                    'sh_cosine': torch.nn.functional.cosine_similarity(
                        lora_delta.flatten(), shadow_delta.flatten(), dim=0).item(),
                    'sh_norm_ratio': norm_lora / shadow_delta.norm().item(),
                    'sh_norm_fft': shadow_delta.norm().item(),
                    **{f"sh_{c}": sh_capture[c] for c in capture_cols},
                })
            if args.lora_type in ("colscale_lora", "rowcolscale_lora"):
                row.update({
                    'norm_term_factor': colscale_terms['factor'].norm().item(),
                    'norm_term_colscale': colscale_terms['colscale'].norm().item(),
                    'colscale_mean': c_new.mean().item(), 'colscale_std': c_new.std().item(),
                    'colscale_min': c_new.min().item(), 'colscale_max': c_new.max().item(),
                })
            if args.lora_type == "rowcolscale_lora":
                row.update({
                    'norm_term_rowscale': colscale_terms['rowscale'].norm().item(),
                    'rowscale_mean': rw_new.mean().item(), 'rowscale_std': rw_new.std().item(),
                    'rowscale_min': rw_new.min().item(), 'rowscale_max': rw_new.max().item(),
                })
            row.update({
                'batch_n_chars': batch_n_chars,
                'batch_text': batch_text_full if layer_key == batch_text_layer else batch_text_dup,
            })
            metrics_writer.writerow(row)

            if args.profile_from_step > 0 and step + 1 >= args.profile_from_step:
                prof = profiles[layer_key]
                prof['step'].append(step + 1)
                prof['lora_row'].append(lora_delta.norm(dim=1).cpu())
                prof['lora_col'].append(lora_delta.norm(dim=0).cpu())
                prof['fft_row'].append(fft_delta.norm(dim=1).cpu())
                prof['fft_col'].append(fft_delta.norm(dim=0).cpu())
                if args.shadow_fft:
                    prof['sh_row'].append(shadow_deltas[layer_key].norm(dim=1).cpu())
                    prof['sh_col'].append(shadow_deltas[layer_key].norm(dim=0).cpu())

            norm_sums[layer_key]['n'] += 1
            norm_sums[layer_key]['lora'] += norm_lora
            norm_sums[layer_key]['fft'] += norm_fft

            # ---- Log summary + figures (+ tensors if requested) only at checkpoints ----
            if checkpoint:
                print(f"  {layer_key}:")
                print(f"    cosine={cos:.4f}  norm_ratio(‖LoRA‖/‖FFT‖)={norm_ratio:.4f}  "
                      f"MSE={mse:.3e}  ‖LoRA‖={norm_lora:.3e}  ‖FFT‖={norm_fft:.3e}")
                print(f"    effective_rank: LoRA={lora_erank:.2f}  FFT={fft_erank:.2f}   "
                      f"stable_rank: LoRA={lora_srank:.2f}  FFT={fft_srank:.2f}   (bound 2r={rank_bound})")
                print(f"    profile similarity (FFT vs LoRA magnitude vec): "
                      f"row cos={capture['row_profile_cos']:.3f} corr={capture['row_profile_corr']:.3f}   "
                      f"col cos={capture['col_profile_cos']:.3f} corr={capture['col_profile_corr']:.3f}")
                print("    top-k capture (FFT's strongest also in LoRA's): "
                      + "  ".join(f"row@{pct_label(f)}%={capture[f'row_capture_top{pct_label(f)}']:.2f}"
                                  for f in topk_fracs))
                print("                                                    "
                      + "  ".join(f"col@{pct_label(f)}%={capture[f'col_capture_top{pct_label(f)}']:.2f}"
                                  for f in topk_fracs))
                print(f"    standout LoRA  {_standout_caption(lora_so)}")
                print(f"    standout FFT   {_standout_caption(fft_so)}")
                if explicit_delta is not None:
                    print(f"    explicit-vs-probed delta rel err={explicit_rel_err:.2e}")
                if args.lora_type in ("colscale_lora", "rowcolscale_lora"):
                    print(f"    colscale terms: ‖factor‖={row['norm_term_factor']:.3e}  "
                          f"‖colscale‖={row['norm_term_colscale']:.3e}   "
                          f"c: mean={row['colscale_mean']:.5f} std={row['colscale_std']:.2e} "
                          f"min={row['colscale_min']:.5f} max={row['colscale_max']:.5f}")
                if args.lora_type == "rowcolscale_lora":
                    print(f"    rowscale term:  ‖rowscale‖={row['norm_term_rowscale']:.3e}   "
                          f"rw: mean={row['rowscale_mean']:.5f} std={row['rowscale_std']:.2e} "
                          f"min={row['rowscale_min']:.5f} max={row['rowscale_max']:.5f}")
                if args.lora_type == "dual_lora":
                    save_dual_comparison_heatmap(
                        per_adapter_delta["rowcapture"], per_adapter_delta["colcapture"],
                        lora_delta, fft_delta, layer_key, step + 1, heatmaps_dir, caption=caption)
                else:
                    save_comparison_heatmap(lora_delta, fft_delta, layer_key, step + 1, heatmaps_dir,
                                            caption=caption, lora_standouts=lora_so, fft_standouts=fft_so)
                save_spectrum_plot(lora_sv, fft_sv, layer_key, step + 1, spectra_dir, rank_bound, caption=caption)
                if args.save_tensors:
                    torch.save({
                        'lora_delta': lora_delta.cpu(),
                        'fft_delta': fft_delta.cpu(),
                        'lora_singular_values': lora_sv.cpu(),
                        'fft_singular_values': fft_sv.cpu(),
                        'metrics': {
                            'cosine': cos, 'norm_ratio': norm_ratio, 'mse': mse,
                            'norm_lora': norm_lora, 'norm_fft': norm_fft,
                            'lora_effective_rank': lora_erank, 'fft_effective_rank': fft_erank,
                            'lora_stable_rank': lora_srank, 'fft_stable_rank': fft_srank,
                            'rank_bound_2r': rank_bound,
                        },
                        **({'col_scale': c_new.cpu()} if args.lora_type in ("colscale_lora", "rowcolscale_lora") else {}),
                        **({'row_scale': rw_new.cpu()} if args.lora_type == "rowcolscale_lora" else {}),
                        **({'shadow_delta': shadow_deltas[layer_key].cpu()} if args.shadow_fft else {}),
                    }, tensors_dir / f"step{step+1:03d}_{layer_key}.pt")

        metrics_file.flush()

    if args.num_steps in ckpt_steps:
        final_ckpt = save_checkpoint(args.num_steps)
    if args.monitor:
        monitor.finish()
        if matcher is not None:
            matcher.finish()
        if projector is not None:
            projector.finish()
    metrics_file.close()
    print(f"Wrote metrics to {metrics_csv}")
    # profile_from_step > num_steps (10-step checks with the 10k runs' flags): no step was profiled, nothing to save
    if 0 < args.profile_from_step <= args.num_steps:
        torch.save({layer_key: {'step': torch.tensor(p['step']), **{k: torch.stack(p[k]) for k in
                                                                    ('lora_row', 'lora_col', 'fft_row', 'fft_col')
                                                                    + (('sh_row', 'sh_col') if args.shadow_fft else ())}}
                    for layer_key, p in profiles.items()}, output_dir / "profiles.pt")
        print(f"Wrote per-step row/col profiles (steps >= {args.profile_from_step}) to {output_dir / 'profiles.pt'}")

    # The capture hooks register a gradient hook on every tracked forward, which the no_grad
    # evaluation passes below cannot do; training is over, so drop them.
    for handle in capture_handles:
        handle.remove()

    # ---------- Final losses: held-out validation (from dataset end) + train subset ----------
    # All eval blocks are exactly seq_len tokens, so no padding is needed; a small eval batch.
    val_loss = evaluate_mean_loss(lora_model, val_ids, args.device, eval_batch)
    train_eval_loss = evaluate_mean_loss(lora_model, train_eval_ids, args.device, eval_batch)
    print("\n===== Final losses =====")
    print(f"  train loss ({len(train_eval_ids)} train examples, {args.eval_frac:.0%} of train): {train_eval_loss:.4f}")
    print(f"  val   loss ({len(val_ids)} held-out examples from dataset end):        {val_loss:.4f}")
    eval_out = {
        'final_train_loss': train_eval_loss, 'val_loss': val_loss,
        'n_train_eval': len(train_eval_ids), 'n_val': len(val_ids),
        'eval_frac': args.eval_frac, 'seq_length': seq_len,
    }
    with open(output_dir / "eval.json", "w") as f:
        json.dump(eval_out, f, indent=2)
    if args.num_steps in ckpt_steps:
        ckpt_writer.writerow([args.num_steps, args.num_steps * args.batch_size * seq_len, val_loss, str(final_ckpt)])
        ckpt_file.close()
    print(f"Wrote {output_dir / 'eval.json'}")

    # ---------- End-of-run diagnostics: weight magnitude vs update magnitude ----------
    # The untrained base weights are free: LoRA never modifies base_layer.weight, so we
    # read them straight off the model (no reload). RMS/elt = ‖·‖_F / sqrt(numel) puts the
    # per-element scale of the weights and the updates in directly comparable units.
    print("\n===== Diagnostics: weight (untrained) vs update magnitude =====")
    for layer_key, layer_name in target_layers.items():
        W = navigate(lora_model.base_model.model, layer_name).base_layer.weight.detach().float().cpu()
        absW = W.abs()
        numel = W.numel()
        rms_W = W.norm().item() / math.sqrt(numel)

        sums = norm_sums[layer_key]
        mean_norm_lora = sums['lora'] / sums['n']
        mean_norm_fft = sums['fft'] / sums['n']
        rms_lora = mean_norm_lora / math.sqrt(numel)
        rms_fft = mean_norm_fft / math.sqrt(numel)

        print(f"\n  {layer_key}  (shape={tuple(W.shape)}, numel={numel})")
        print(f"    weight |W|: mean={absW.mean().item():.3e}  median={absW.median().item():.3e}  "
              f"std={W.std().item():.3e}  min={W.min().item():.3e}  max={W.max().item():.3e}")
        print(f"    weight    : ‖W‖_F={W.norm().item():.3e}   RMS/elt={rms_W:.3e}")
        print(f"    update (mean over {sums['n']} steps): "
              f"‖Δ(BA)‖={mean_norm_lora:.3e} (RMS/elt={rms_lora:.3e})   "
              f"‖ΔW‖={mean_norm_fft:.3e} (RMS/elt={rms_fft:.3e})")
        print(f"    update/weight RMS ratio: LoRA={rms_lora / rms_W:.3e}  FFT={rms_fft / rms_W:.3e}")

    # Generate the per-step metric-trend figure from the CSV we just wrote.
    try:
        plot_trends(str(metrics_csv), str(output_dir / "trends.png"), smooth_window=args.smooth_window)
    except Exception as e:
        print(f"Warning: trend plotting failed: {e}")

    print(f"\nExperiment complete! Results saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Type 1B: Canonical LoRA with per-step effective-update comparison (SGD)")
    parser.add_argument("--model_name", type=str, default="Qwen3-0.6B")
    parser.add_argument("--dataset", type=str, default="wikitext")
    parser.add_argument("--dataset_config", type=str, default="wikitext-2-raw-v1")
    parser.add_argument("--output_dir", type=str, default="outputs/type1b_experiment")
    parser.add_argument("--num_steps", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--seq_length", type=int, default=256,
                        help="Packed example length in tokens: rows are concatenated and cut "
                             "into blocks of exactly this many tokens (one block = one example)")
    parser.add_argument("--eval_frac", type=float, default=0.05,
                        help="Fraction of the training-example count used for BOTH the held-out "
                             "validation set (packed from the dataset end) and the final "
                             "train-loss subset")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="LoRA lr in 'default' mode; also the FFT reference lr for "
                             "ΔW_fft=-lr*grad in BOTH modes (dual_lora uses per-adapter lrs below)")
    parser.add_argument("--lora_a_lr_mult", type=float, default=1.0,
                        help="lora_type default: A's lr = --lr x this, B's lr = --lr (1 = one shared lr, one param group)")
    parser.add_argument("--match_dynamics", type=str, default="none", choices=["none", "fs_ls", "proj_fs_ls"],
                        help="match LoRA's step to the FFT shadow's every step (match_dynamics.py): fs_ls scales LoRA's "
                             "optimizer step by kappa; proj_fs_ls takes the shadow step projected onto LoRA's tangent space, "
                             "scaled by kappa and retracted to rank r. Needs --monitor --fs_mode two_stream")
    parser.add_argument("--match_kappa_max", type=float, default=10.0,
                        help="--match_dynamics: kappa is clamped to [0, this]")
    parser.add_argument("--match_dynamics_check", action="store_true",
                        help="--match_dynamics: re-measure kappa on the applied step and assert it is 1 (10-step checks)")
    parser.add_argument("--lora_update", type=str, default="optimizer", choices=["optimizer", "shadow_proj"],
                        help="optimizer: the LoRA optimizer steps A and B; shadow_proj: no LoRA optimizer step, (dA, dB) = the "
                             "least-squares projection of the monitor's shadow step (full fine-tuning's optimizer at the shadow "
                             "lr) onto LoRA's factors, every step (shadow_proj.py). Needs --monitor --fs_mode two_stream")
    parser.add_argument("--proj_space", type=str, default=None, choices=["weight", "output"],
                        help="--lora_update shadow_proj: least squares in the Frobenius norm (weight) or in the layer-output "
                             "norm on the trained batch, ‖(·)Xᵀ‖ (output)")
    parser.add_argument("--proj_error_feedback", action="store_true",
                        help="--lora_update shadow_proj: fit the shadow step plus the residual E of what LoRA has not absorbed "
                             "(E <- target − applied change; weight space, no decay); E is saved in checkpoints")
    parser.add_argument("--proj_damping", type=float, default=1e-6,
                        help="--proj_space output: A H Aᵀ + λI with λ = this × tr(A H Aᵀ) / r")
    parser.add_argument("--train_norms", action="store_true",
                        help="Also train every RMSNorm weight (float32, at --lr, in the LoRA optimizer; Muon: its AdamW path)")
    parser.add_argument("--target_modules", type=str, default="q_proj,v_proj",
                        help="Comma-separated module names to attach LoRA adapters to")
    parser.add_argument("--lora_type", type=str, default="default",
                        help="'default' = single rank-r adapter; 'dual_lora' = rowcapture "
                             "(std init, right projection) + colcapture (A=0/B fan-matched, "
                             "left projection), each with independent rank/alpha/lr below; "
                             "'colscale_lora' = rank-r adapter with a learnable column scale "
                             "(lora_variants.py, --colscale_lr/--colscale_param); 'rowcolscale_lora' = "
                             "colscale_lora plus a learnable row scale (--rowscale_lr/--rowscale_param); 'peft' = rank-r "
                             "PEFT adapter with extra LoraConfig kwargs from --peft_config_json "
                             "(e.g. DoRA)")
    parser.add_argument("--peft_config_json", type=str, default="{}",
                        help="JSON dict of extra LoraConfig kwargs for --lora_type colscale_lora/peft, "
                             "e.g. '{\"use_dora\": true}' or '{\"use_rslora\": true}'")
    # colscale_lora only: parametrisation and learning rate of the column-scale vector c.
    parser.add_argument("--colscale_param", type=str, default="raw",
                        help="'raw' = c itself (init 1); 'exp' = c=exp(gamma) (gamma init 0, c stays positive)")
    parser.add_argument("--colscale_lr", type=float, default=1e-4,
                        help="SGD lr of the colscale parameters (own param group); factors use --lr")
    # rowcolscale_lora only: parametrisation and learning rate of the row-scale vector rw
    # (the column scale reuses --colscale_param / --colscale_lr).
    parser.add_argument("--rowscale_param", type=str, default="raw",
                        help="'raw' = rw itself (init 1); 'exp' = rw=exp(gamma) (gamma init 0, rw stays positive)")
    parser.add_argument("--rowscale_lr", type=float, default=1e-4,
                        help="SGD lr of the rowscale parameters (own param group, rowcolscale_lora only)")
    parser.add_argument("--optimizer", type=str, default="sgd",
                        help="'sgd' (plain, the original setup), 'adamw' (torch AdamW, default betas/eps) or "
                             "'muon' (muon.py; 2-D params only). Every lr flag is this optimizer's lr. The FFT "
                             "reference stays -lr*grad (plain SGD) for all three")
    parser.add_argument("--weight_decay", type=float, default=0.0, help="adamw/muon weight decay (sgd: must be 0)")
    parser.add_argument("--muon_momentum", type=float, default=0.95, help="muon Nesterov momentum")
    parser.add_argument("--muon_ns_steps", type=int, default=5, help="muon Newton-Schulz iterations")
    parser.add_argument("--muon_scale", type=str, default="keller",
                        help="muon update scale: 'keller' = lr*sqrt(max(1,rows/cols)) (lr ~0.02); "
                             "'moonlight' = lr*0.2*sqrt(max(rows,cols)) (AdamW-matched, lr ~2e-4)")
    parser.add_argument("--lr_schedule", type=str, default="constant",
                        help="'constant', 'cosine' or 'linear' decay of every lr flag after warmup; the FFT "
                             "reference follows the same schedule")
    parser.add_argument("--warmup_steps", type=int, default=0, help="linear lr warmup steps (0 = none)")
    parser.add_argument("--min_lr_ratio", type=float, default=0.0,
                        help="final lr as a fraction of the peak for cosine/linear")
    parser.add_argument("--grad_clip", type=float, default=0.0,
                        help="max global L2 norm of the adapter grads (0 = no clipping)")
    parser.add_argument("--lora_rank", type=int, default=8, help="rank for 'default' mode")
    parser.add_argument("--lora_alpha", type=int, default=16, help="alpha for 'default' mode")
    # dual_lora only: each adapter's rank, alpha, and learning rate set independently.
    # alpha default -1 = auto-compute as (lora_alpha/lora_rank)*rank (keeps scaling fixed);
    # pass a non-negative value to override that adapter's alpha explicitly.
    parser.add_argument("--rowcapture_rank", type=int, default=4)
    parser.add_argument("--rowcapture_alpha", type=float, default=-1)
    parser.add_argument("--rowcapture_lr", type=float, default=1e-4)
    parser.add_argument("--colcapture_rank", type=int, default=4)
    parser.add_argument("--colcapture_alpha", type=float, default=-1)
    parser.add_argument("--colcapture_lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--plot_every", type=int, default=250,
                        help="Save per-step heatmap/spectrum figures every N steps (metrics stay per-step)")
    parser.add_argument("--capture_topk_fracs", type=str, default="0.01,0.05,0.1,0.25",
                        help="Comma-separated fractions of rows/cols for the top-k magnitude-capture "
                             "metric (e.g. 0.05 = FFT's top 5%% strongest rows/cols)")
    parser.add_argument("--save_tensors", action="store_true",
                        help="Also save per-step raw delta/SVD tensors as .pt files (off by default)")
    parser.add_argument("--shadow_fft", action="store_true",
                        help="add a second FFT reference: the step a full-weight copy would take with this run's "
                             "optimizer, its state fed the full-weight gradient at LoRA's W_t every step (sh_ columns)")
    parser.add_argument("--monitor", action="store_true",
                        help="every-step metrics for every adapted layer from factored updates vs the SGD and shadow "
                             "references, plus function-space metrics (KL, logits, last hidden) on the next batch "
                             "(update_monitor.py, METRICS_DESIGN.md); replaces the dense per-step path. Needs "
                             "--shadow_fft --grad_clip 0 --weight_decay 0 --svd_every N, --lora_type default|dual_lora")
    parser.add_argument("--fs_mode", type=str, default="jvp", choices=["jvp", "exact", "two_stream"],
                        help="--monitor: jvp = the original monitor (v1; first-order function space by forward-mode "
                             "jvp, on the next batch). two_stream / exact = monitor v2: every input-dependent metric on "
                             "the current and the next batch (_cur / _nxt), raw GPTQ terms, next-batch descent, and "
                             "exact function space (the update applied and the model run): two_stream propagates the "
                             "base activations and the exact differences together (float32 precise to ~1e-5, the "
                             "recommended mode); exact runs the model at W_t and at W_t + Δ (float64: the reference)")
    parser.add_argument("--fs_dtype", type=str, default="float32", choices=["float32", "float64"],
                        help="monitor v2: dtype of the probe model (function space and the next-batch gradient)")
    parser.add_argument("--fs_every", type=int, default=1,
                        help="monitor v2: exact function-space metrics at step 1 and every N steps (NaN elsewhere)")
    parser.add_argument("--fs_batch", type=int, default=1,
                        help="monitor v2, two_stream: exact function space on up to N sequences at once (1: one at a time)")
    parser.add_argument("--micro_batch_size", type=int, default=None,
                        help="run each step's batch as micro-batches of this many sequences, gradients summed "
                             "(monitor v2 or no --monitor/--shadow_fft only). Default: --batch_size (one pass)")
    parser.add_argument("--save_checkpoints", action="store_true",
                        help="monitor v2: 15 full resumable checkpoints (adapter, optimizer, shadow optimizers, RNG "
                             "states, step) at steps 0, 50, 100, 200, 400, 700, 1000, 1500, 2000, 3000, 4000, 5500, "
                             "7000, 8500, 10000 of a 10k-step run (the same fractions of other runs), each with the "
                             "full validation loss and the exact function-space values on 64 validation sequences")
    parser.add_argument("--resume_from", type=str, default=None,
                        help="checkpoint file (checkpoints/stepNNNNN.pt) to continue from; needs the same flags")
    parser.add_argument("--shadow_lr", type=float, default=None,
                        help="--monitor: learning rate of the shadow optimizer (scheduled like --lr). Default: --lr")
    parser.add_argument("--sgd_ref_lr", type=float, default=None,
                        help="--monitor: learning rate of the plain-gradient reference step −lr·G (scheduled like "
                             "--lr). Default: --lr")
    parser.add_argument("--svd_every", type=int, default=0,
                        help="--monitor: SVD-based metrics (ranks, singular values of s·BA) at step 1 and every N steps")
    parser.add_argument("--profile_from_step", type=int, default=0,
                        help="save per-step row/col norm profiles of the LoRA and FFT deltas for steps >= N to "
                             "profiles.pt (0 = off)")
    parser.add_argument("--smooth_window", type=int, default=1,
                        help="Block-average every N steps per layer in the end-of-run trends.png "
                             "figure (1 = off; e.g. 32 for a long run)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    run_type1b_experiment(args)


if __name__ == "__main__":
    main()
