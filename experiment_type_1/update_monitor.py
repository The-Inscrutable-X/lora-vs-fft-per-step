"""
Every-step monitor of LoRA's update against full-weight references, for
`type1b_effective_updates.py --monitor`. Definitions and design: METRICS_DESIGN.md.

Every step, for every adapted layer (batched over the layers of each module type, which share a shape):
  Δ_m   = W_{t+1} − W_t of the adapter, kept factored as U Vᵀ (rank <= 2r per adapter), built from differences of the
          fp32 adapter weights: s(B'A' − BA) = s(B'−B)A' + sB(A'−A)
  Δ_sgd = −lr·G with G = Γᵀ X (Γ = dL/dy, X = layer input on the batch), kept factored (rank <= tokens)
  Δ_sh  = the step a full-weight copy takes with the run's own optimizer, its state fed G along LoRA's path. It is a
          zero fp32 parameter stepped every step: with weight decay 0 the step does not depend on the parameter, so the
          parameter after the step IS the delta (no cancellation against W, so fp32 suffices).
  Δ_rp  = Δ_sh Q Qᵀ, the random rank-r baseline: the shadow step projected onto a random r-dimensional input subspace
          (Q: in × r orthonormal, a fresh Gaussian draw per layer and step from the monitor's own generator, so the
          training RNG is untouched). It is the closest rank-r matrix to Δ_sh among those with that row space, the
          analog of LoRA with a random A. Compared with Δ_sh like Δ_m is, to calibrate LoRA's agreement with the shadow.
and the change of the model's next-token distribution and last hidden state under each update.
fs_mode 'jvp' (monitor v1, the original): first-order, by forward-mode jvp of an fp32 copy of the model at W_t, on the next
batch; per-layer metrics from the factored X and dL/dy of the current batch (assumes ~256 tokens per step).
fs_mode 'two_stream' / 'exact' (monitor v2, Dec 11): the hooks sum each layer's dense gradient G = Γᵀ X and input Gram
K = Xᵀ X over the micro-batches of a step, so any batch size works and per-layer output metrics are exact on the whole
batch (⟨X Δ_aᵀ, X Δ_bᵀ⟩ = Σ (Δ_a K) ⊙ Δ_b). Every input-dependent quantity is measured on the current batch (_cur) and on
the next batch (_nxt; its G and K from one forward/backward of the probe at W_t): layer-output cosines, size ratios,
relative errors and raw GPTQ terms, descent ⟨G, Δ_u⟩ per layer and globally, and the exact function-space values (the
update applied and the model run: KL, loss change, Fisher cosine, hidden-state change) on both batches, plus, at
checkpoints, on 64 validation sequences. two_stream propagates the base activations and the four exact differences
together (exact_fs.py; float32 precise to ~1e-5 for every update, precision test Dec 11); exact runs the model at W_t and
at W_t + Δ_u and subtracts (float64: the reference).
SVD-based metrics (ranks of Δ_m / Δ_sgd, singular values of s·BA) run only on the steps the caller marks as svd steps.
Per-step values stay on the GPU and are written every `flush_every` steps.
"""

import csv
import math
import time
import contextlib
import types

import torch
from torch.func import functional_call, jvp, vmap
from torch.profiler import record_function
from peft.tuners.lora import LoraLayer
from transformers import AttentionInterface
from transformers.masking_utils import AttentionMaskInterface, eager_mask
from transformers.models.llama.modeling_llama import LlamaRMSNorm
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm, repeat_kv

import exact_fs


def eager_attention_full_precision(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """transformers' Qwen3 eager_attention_forward with the softmax kept in query.dtype (the original runs it in
    float32), so a float64 model stays float64 here. Llama's eager_attention_forward (and its repeat_kv) is the same code."""
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask[:, :, :, : key_states.shape[-2]]
    attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1)
    attn_weights = torch.nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    return attn_output.transpose(1, 2).contiguous(), attn_weights


AttentionInterface.register("eager_full_precision", eager_attention_full_precision)
AttentionMaskInterface.register("eager_full_precision", eager_mask)


def _rmsnorm_in_input_dtype(self, hidden_states):
    """Qwen3RMSNorm.forward (= LlamaRMSNorm.forward) without the round trip through float32 (identical ops for float32
    input)."""
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    return self.weight * (hidden_states * torch.rsqrt(variance + self.variance_epsilon))


def make_full_precision(model):
    """Make a float64 Qwen3 or Llama copy float64 throughout (config.model_type selects the RMSNorm class). In
    transformers 4.57 every Qwen3RMSNorm / LlamaRMSNorm casts to float32 and back,
    and eager attention runs its softmax in float32; both round each forward to float32 level, so the difference of two
    forwards would carry float32 rounding. Patches this instance only (never the class: the training model is
    untouched). Rotary cos/sin stay float32-computed: a fixed constant, identical in every forward."""
    norm_cls = {"qwen3": Qwen3RMSNorm, "llama": LlamaRMSNorm}[model.config.model_type]
    norms = [m for m in model.modules() if isinstance(m, norm_cls)]
    assert norms, f"make_full_precision: no {norm_cls.__name__} found"
    for m in norms:
        m.forward = types.MethodType(_rmsnorm_in_input_dtype, m)
    model.set_attn_implementation("eager_full_precision")
    return len(norms)


def factored_svdvals(U, V):
    """Singular values of U Vᵀ for batched U (L, m, k), V (L, n, k): QR of each factor on the GPU, then the SVD of the
    small k × k core R_U R_Vᵀ on the CPU (the GPU's batched Jacobi SVD takes ~2.5 s for 28 float64 256 × 256 cores,
    LAPACK ~0.1 s). Exact; the dense m × n matrix is never formed. Returns a CPU tensor."""
    _, RU = torch.linalg.qr(U)
    _, RV = torch.linalg.qr(V)
    return torch.linalg.svdvals((RU @ RV.transpose(1, 2)).cpu())


def batched_effective_rank(sv):
    """exp(entropy) of p_i = sv_i / Σ sv, per row (as effective_rank in type1b; xlogy makes zero sv contribute 0)."""
    p = sv / sv.sum(-1, keepdim=True)
    return torch.exp(-torch.xlogy(p, p).sum(-1))


def batched_stable_rank(sv):
    return (sv ** 2).sum(-1) / sv.max(-1).values ** 2


def batched_cos(a, b):
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1))


def batched_pearson(a, b):
    return batched_cos(a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True))


def batched_topk_capture(fft_prof, lora_prof, k):
    """Fraction of fft_prof's top-k entries that are also in lora_prof's top-k, per row (as magnitude_capture)."""
    k = max(1, min(k, fft_prof.shape[-1]))
    in_fft = torch.zeros_like(fft_prof, dtype=torch.bool).scatter_(-1, torch.topk(fft_prof, k, dim=-1).indices, True)
    in_lora = torch.zeros_like(lora_prof, dtype=torch.bool).scatter_(-1, torch.topk(lora_prof, k, dim=-1).indices, True)
    return (in_fft & in_lora).sum(-1).float() / k


def batched_participation_ratio(profile):
    e = profile.double() ** 2
    return e.sum(-1) ** 2 / (e ** 2).sum(-1)


def batched_otsu_count(profile):
    """Per-row Otsu count, the same split as otsu_count in type1b."""
    x, _ = torch.sort(profile.double(), dim=-1)
    n = x.shape[-1]
    cs = torch.cumsum(x, -1)
    t = torch.arange(1, n, device=x.device, dtype=torch.float64)
    w0 = t / n
    mu0 = cs[:, :-1] / t
    mu1 = (cs[:, -1:] - cs[:, :-1]) / (n - t)
    sigma_b = w0 * (1.0 - w0) * (mu0 - mu1) ** 2
    return n - (torch.argmax(sigma_b, dim=-1) + 1)


def capture_metrics(fft_row, fft_col, lora_row, lora_col, topk_fracs):
    """Batched magnitude_capture values, in capture_columns() order."""
    out_dim, in_dim = fft_row.shape[-1], fft_col.shape[-1]
    vals = [batched_cos(fft_row, lora_row), batched_cos(fft_col, lora_col),
            batched_pearson(fft_row, lora_row), batched_pearson(fft_col, lora_col)]
    vals += [batched_topk_capture(fft_row, lora_row, math.ceil(f * out_dim)) for f in topk_fracs]
    vals += [batched_topk_capture(fft_col, lora_col, math.ceil(f * in_dim)) for f in topk_fracs]
    return vals


def layer_metric_names(capture_cols):
    return (['norm_lora', 'norm_sgd', 'norm_sh', 'cos_sgd', 'cos_sh', 'norm_ratio_sgd', 'norm_ratio_sh', 'mse_sgd', 'mse_sh']
            + [f'sgd_{c}' for c in capture_cols] + [f'sh_{c}' for c in capture_cols]
            + ['lora_row_pr', 'lora_col_pr', 'sgd_row_pr', 'sgd_col_pr',
               'lora_row_otsu', 'lora_col_otsu', 'sgd_row_otsu', 'sgd_col_otsu']
            + ['out_cos_sgd', 'out_rel_err_sgd', 'out_norm_ratio_sgd', 'out_cos_sh', 'out_rel_err_sh', 'out_norm_ratio_sh']
            + ['grad_norm_layer', 'gdot_m', 'gdot_sgd', 'gdot_sh',
               'descent_per_norm_m', 'descent_per_norm_sgd', 'descent_per_norm_sh']
            + ['lora_effective_rank', 'lora_stable_rank', 'sgd_effective_rank', 'sgd_stable_rank']
            # Random rank-r baseline Δ_rp vs Δ_sh. Its norm ratio to Δ_sh equals cos_rp_sh (orthogonal projection).
            + ['cos_rp_sh', 'out_cos_rp_sh', 'out_rel_err_rp_sh', 'out_norm_ratio_rp_sh'])


FUNCTION_SPACE_NAMES = ['probe_loss', 'kl_m', 'kl_sgd', 'kl_sh', 'kl_m_sgd', 'kl_m_sh', 'kl_rel_sgd', 'kl_rel_sh',
                        'logit_fcos_sgd', 'logit_fcos_sh', 'dL_lin_m', 'dL_lin_sgd', 'dL_lin_sh',
                        'dL_quad_m', 'dL_quad_sgd', 'dL_quad_sh', 'hid_cos_sgd', 'hid_cos_sh',
                        'hid_rel_sgd', 'hid_rel_sh', 'hid_ratio_sgd', 'hid_ratio_sh',
                        # random rank-r baseline Δ_rp, defined like the Δ_m-vs-Δ_sh values above
                        'kl_rp', 'kl_rp_sh', 'kl_rel_rp_sh', 'logit_fcos_rp_sh',
                        'hid_cos_rp_sh', 'hid_rel_rp_sh', 'hid_ratio_rp_sh']
# Monitor v2 (fs_mode 'two_stream' or 'exact'): every input-dependent quantity on two batches. Suffixes: _cur = on the
# current (trained) batch b_t, _nxt = on the next (unseen) batch b_{t+1}, _val = on the fixed validation probe at the
# checkpoints; no suffix = weight space. Function-space values are exact (the update applied and the model run).
EXACT_UPDATES = ('m', 'sgd', 'sh', 'rp')
EXACT_PAIRS = (('m', 'sgd'), ('m', 'sh'), ('rp', 'sh'))
PAIR_QS = ('kl', 'kl_rel', 'logit_fcos', 'logit_ratio', 'hid_cos', 'hid_rel', 'hid_ratio')


def fs_names(b):
    return ([f'probe_loss_{b}'] + [f'ex_kl_{u}_{b}' for u in EXACT_UPDATES] + [f'ex_dL_{u}_{b}' for u in EXACT_UPDATES]
            + [f'ex_{q}_{a}_{r}_{b}' for a, r in EXACT_PAIRS for q in PAIR_QS])


EXACT_FS_NAMES = fs_names('cur') + fs_names('nxt')


def batch_layer_names(b):
    return ([f'grad_norm_layer_{b}'] + [f'gdot_{u}_{b}' for u in EXACT_UPDATES]
            + [f'descent_per_norm_{u}_{b}' for u in EXACT_UPDATES]
            + [f'out_{q}_{ref}_{b}' for ref in ('sgd', 'sh', 'rp_sh') for q in ('cos', 'rel_err', 'norm_ratio')]
            # raw GPTQ terms: ‖Y_u‖² and ‖Y_a − Y_ref‖², Y_u = X_b Δ_uᵀ the layer's output change on batch b
            + [f'out_sq_{u}_{b}' for u in EXACT_UPDATES] + [f'out_sqerr_{a}_{r}_{b}' for a, r in EXACT_PAIRS])


def layer_metric_names_v2(capture_cols):
    return (['norm_lora', 'norm_sgd', 'norm_sh', 'norm_rp', 'cos_sgd', 'cos_sh', 'cos_rp_sh',
             'norm_ratio_sgd', 'norm_ratio_sh', 'mse_sgd', 'mse_sh']
            + [f'sgd_{c}' for c in capture_cols] + [f'sh_{c}' for c in capture_cols]
            + ['lora_row_pr', 'lora_col_pr', 'sgd_row_pr', 'sgd_col_pr',
               'lora_row_otsu', 'lora_col_otsu', 'sgd_row_otsu', 'sgd_col_otsu']
            + ['lora_effective_rank', 'lora_stable_rank', 'sgd_effective_rank', 'sgd_stable_rank']
            + batch_layer_names('cur') + batch_layer_names('nxt'))


TRAIN_GLOBAL_NAMES_V2 = (['norm_m', 'norm_sgd', 'norm_sh', 'norm_rp', 'shadow_clip_coef']
                         + [f'gdot_{u}_{b}' for b in ('cur', 'nxt') for u in EXACT_UPDATES]
                         + [f'descent_per_norm_{u}_{b}' for b in ('cur', 'nxt') for u in EXACT_UPDATES])
TRAIN_GLOBAL_NAMES = ['gdot_m', 'gdot_sgd', 'gdot_sh', 'norm_m', 'norm_sgd', 'norm_sh',
                      'descent_per_norm_m', 'descent_per_norm_sgd', 'descent_per_norm_sh']


def group_metrics(U, V, X, Gam, S, lr, topk_fracs, Q):
    """Per-layer metrics for one module type, batched over its L layers, without forming Δ_m or Δ_sgd densely.
    U (L, out, k), V (L, in, k): Δ_m = U Vᵀ.  X (L, T, in), Gam (L, T, out): G = Gamᵀ X, Δ_sgd = −lr·G.
    S (L, out, in): Δ_sh. Q (L, in, r) orthonormal: Δ_rp = S Q Qᵀ. Returns (values (L, M) in layer_metric_names order
    with the rank columns NaN, sums of the global quantities over the L layers, row/col profiles, dense Δ_rp)."""
    L, out_dim, _ = U.shape
    in_dim = V.shape[1]
    numel = out_dim * in_dim
    UtU = U.transpose(1, 2) @ U
    VtV = V.transpose(1, 2) @ V
    XV = X @ V
    GU = Gam @ U
    KX = X @ X.transpose(1, 2)
    KG = Gam @ Gam.transpose(1, 2)
    KXG = KX @ Gam                      # X Gᵀ, so the SGD step's layer output is −lr·KXG
    Y_m = XV @ U.transpose(1, 2)        # X Δ_mᵀ
    Y_sgd = -lr * KXG
    Y_sh = X @ S.transpose(1, 2)        # X Δ_shᵀ

    sq_m = (UtU * VtV).sum((1, 2))
    sq_G = (KG * KX).sum((1, 2))
    sq_sh = (S * S).sum((1, 2))
    gdot_m = (GU * XV).sum((1, 2))      # ⟨G, Δ_m⟩
    gdot_sh = (Gam * Y_sh).sum((1, 2))  # ⟨G, Δ_sh⟩
    gdot_sgd = -lr * sq_G
    dot_m_sgd = -lr * gdot_m
    dot_m_sh = (U * (S @ V)).sum((1, 2))
    norm_m, norm_G, norm_sh = sq_m.sqrt(), sq_G.sqrt(), sq_sh.sqrt()
    norm_sgd = lr * norm_G

    m_row = ((U @ VtV) * U).sum(2).sqrt()
    m_col = ((V @ UtU) * V).sum(2).sqrt()
    sgd_row = lr * (KXG * Gam).sum(1).sqrt()
    sgd_col = lr * ((KG @ X) * X).sum(1).sqrt()
    sh_row = S.norm(dim=2)
    sh_col = S.norm(dim=1)

    SQ = S @ Q
    D_rp = SQ @ Q.transpose(1, 2)       # Δ_rp, dense (it is also a jvp tangent)
    Y_rp = (X @ Q) @ SQ.transpose(1, 2)  # X Δ_rpᵀ

    def out_metrics(Y_ref, Y_a=Y_m):
        n_a, n_ref = Y_a.norm(dim=(1, 2)), Y_ref.norm(dim=(1, 2))
        return [(Y_a * Y_ref).sum((1, 2)) / (n_a * n_ref), ((Y_a - Y_ref) ** 2).sum((1, 2)) / n_ref ** 2, n_a / n_ref]

    nan = torch.full((L,), float('nan'), device=U.device)
    cols = ([norm_m, norm_sgd, norm_sh, dot_m_sgd / (norm_m * norm_sgd), dot_m_sh / (norm_m * norm_sh),
             norm_m / (norm_sgd + 1e-12), norm_m / norm_sh,
             (sq_m + lr ** 2 * sq_G - 2 * dot_m_sgd) / numel, (sq_m + sq_sh - 2 * dot_m_sh) / numel]
            + capture_metrics(sgd_row, sgd_col, m_row, m_col, topk_fracs)
            + capture_metrics(sh_row, sh_col, m_row, m_col, topk_fracs)
            + [batched_participation_ratio(m_row), batched_participation_ratio(m_col),
               batched_participation_ratio(sgd_row), batched_participation_ratio(sgd_col),
               batched_otsu_count(m_row), batched_otsu_count(m_col), batched_otsu_count(sgd_row), batched_otsu_count(sgd_col)]
            + out_metrics(Y_sgd) + out_metrics(Y_sh)
            + [norm_G, gdot_m, gdot_sgd, gdot_sh, -gdot_m / norm_m, -gdot_sgd / norm_sgd, -gdot_sh / norm_sh]
            + [nan, nan, nan, nan]
            + [(D_rp * S).sum((1, 2)) / (D_rp.norm(dim=(1, 2)) * norm_sh)] + out_metrics(Y_sh, Y_rp))
    values = torch.stack([c.float() for c in cols], 1)
    sums = {'sq_m': sq_m.sum(), 'sq_sgd': lr ** 2 * sq_G.sum(), 'sq_sh': sq_sh.sum(),
            'gdot_m': gdot_m.sum(), 'gdot_sgd': gdot_sgd.sum(), 'gdot_sh': gdot_sh.sum()}
    profiles = {'lora_row': m_row, 'lora_col': m_col, 'fft_row': sgd_row, 'fft_col': sgd_col,
                'sh_row': sh_row, 'sh_col': sh_col}
    return values, sums, profiles, D_rp


def fisher_stats(z, dz, ids):
    """Function-space statistics on one batch. z (N, V): logits at W_t; dz (4, N, V): first-order logit changes of
    (Δ_m, Δ_sgd, Δ_sh, Δ_rp); ids (bs, T): the batch tokens (N = bs·T). For a logit perturbation d at a token,
    ½ dᵀ F d = ½ Var_p(d) with F the softmax Fisher at p = softmax(z). KL values average over all N tokens; loss values
    over the N − bs positions that have a next token. Returns (values in FUNCTION_SPACE_NAMES[:16] order, the Δ_rp
    values kl_rp, kl_rp_sh, kl_rel_rp_sh, logit_fcos_rp_sh)."""
    assert dz.shape[0] == 4, dz.shape
    logp = torch.log_softmax(z.double(), -1)
    p = logp.exp()
    S1 = torch.stack([(p * dz[u]).sum(-1) for u in range(4)])
    C = {(u, v): (p * dz[u] * dz[v]).sum(-1) - S1[u] * S1[v] for u in range(4) for v in range(u, 4)}
    T = ids.shape[1]
    pos = torch.arange(ids.numel(), device=ids.device)
    pos = pos[pos % T < T - 1]
    y = ids.reshape(-1)[pos + 1]
    probe_loss = -logp[pos, y].mean()
    kl = [0.5 * C[u, u].mean() for u in range(3)]
    kl_m_ref = [0.5 * (C[0, 0] + C[r, r] - 2 * C[0, r]).mean() for r in (1, 2)]
    kl_rel = [kl_m_ref[0] / kl[1], kl_m_ref[1] / kl[2]]
    fcos = [C[0, r].sum() / (C[0, 0].sum() * C[r, r].sum()).sqrt() for r in (1, 2)]
    dL_lin = [(S1[u, pos] - dz[u][pos, y].double()).mean() for u in range(3)]
    dL_quad = [dL_lin[u] + 0.5 * C[u, u][pos].mean() for u in range(3)]
    kl_rp = 0.5 * C[3, 3].mean()
    kl_rp_sh = 0.5 * (C[3, 3] + C[2, 2] - 2 * C[2, 3]).mean()
    fcos_rp_sh = C[2, 3].sum() / (C[3, 3].sum() * C[2, 2].sum()).sqrt()
    return (torch.stack([probe_loss] + kl + kl_m_ref + kl_rel + fcos + dL_lin + dL_quad),
            torch.stack([kl_rp, kl_rp_sh, kl_rp_sh / kl[2], fcos_rp_sh]))


def hidden_stats(dh):
    """dh (4, N, H): first-order change of the last hidden state under (Δ_m, Δ_sgd, Δ_sh, Δ_rp). Returns (values in
    FUNCTION_SPACE_NAMES[16:22] order: cos, relative error, norm ratio of LoRA's change vs each reference's; the same
    three for Δ_rp vs Δ_sh)."""
    assert dh.shape[0] == 4, dh.shape
    dh = dh.double()
    n = dh.norm(dim=(1, 2))
    cos = [(dh[0] * dh[r]).sum() / (n[0] * n[r]) for r in (1, 2)]
    rel = [(dh[0] - dh[r]).norm() / n[r] for r in (1, 2)]
    ratio = [n[0] / n[r] for r in (1, 2)]
    rp = [(dh[3] * dh[2]).sum() / (n[3] * n[2]), (dh[3] - dh[2]).norm() / n[2], n[3] / n[2]]
    return torch.stack(cos + rel + ratio), torch.stack(rp)


def dense_delta(op, dtype):
    """Δ as a dense matrix from an exact_fs update op ('dense', D) or ('fact', U, V) with Δ = U Vᵀ."""
    if op[0] == 'dense':
        return op[1].to(dtype)
    assert op[0] == 'fact', op[0]
    return op[1].to(dtype) @ op[2].to(dtype).T


def f64sum(x):
    return x.sum((1, 2), dtype=torch.float64)


def weight_metrics(U, V, S, SQ, G, c_sgd, topk_fracs):
    """Monitor v2, weight-space metrics for one module type, batched over its L layers. Δ_m = U Vᵀ (U (L, out, k),
    V (L, in, k)), Δ_sgd = c_sgd·G with G (L, out, in) the dense gradient on b_t (c_sgd = −lr, times the shadow's clip
    coefficient when clipping), Δ_sh = S, Δ_rp = SQ Qᵀ (Q orthonormal, so ‖Δ_rp‖ = ‖SQ‖ and ⟨Δ_rp, Δ_sh⟩ = ‖SQ‖²).
    Returns (columns in layer_metric_names_v2 order up to the rank columns, which are NaN; squared norms summed over
    the L layers; row/col profiles; per-layer norms by update)."""
    L, out_dim, _ = U.shape
    numel = out_dim * V.shape[1]
    UtU = U.transpose(1, 2) @ U
    VtV = V.transpose(1, 2) @ V
    sq_m = (UtU * VtV).sum((1, 2))
    sq_sgd = c_sgd ** 2 * (G * G).sum((1, 2))
    sq_sh = (S * S).sum((1, 2))
    sq_rp = (SQ * SQ).sum((1, 2))
    dot_m_sgd = c_sgd * (U * (G @ V)).sum((1, 2))
    dot_m_sh = (U * (S @ V)).sum((1, 2))
    norm_m, norm_sgd, norm_sh, norm_rp = sq_m.sqrt(), sq_sgd.sqrt(), sq_sh.sqrt(), sq_rp.sqrt()
    m_row = ((U @ VtV) * U).sum(2).sqrt()
    m_col = ((V @ UtU) * V).sum(2).sqrt()
    sgd_row = abs(c_sgd) * G.norm(dim=2)
    sgd_col = abs(c_sgd) * G.norm(dim=1)
    sh_row = S.norm(dim=2)
    sh_col = S.norm(dim=1)
    nan = torch.full((L,), float('nan'), device=U.device)
    cols = ([norm_m, norm_sgd, norm_sh, norm_rp, dot_m_sgd / (norm_m * norm_sgd), dot_m_sh / (norm_m * norm_sh),
             norm_rp / norm_sh, norm_m / (norm_sgd + 1e-12), norm_m / norm_sh,
             (sq_m + sq_sgd - 2 * dot_m_sgd) / numel, (sq_m + sq_sh - 2 * dot_m_sh) / numel]
            + capture_metrics(sgd_row, sgd_col, m_row, m_col, topk_fracs)
            + capture_metrics(sh_row, sh_col, m_row, m_col, topk_fracs)
            + [batched_participation_ratio(m_row), batched_participation_ratio(m_col),
               batched_participation_ratio(sgd_row), batched_participation_ratio(sgd_col),
               batched_otsu_count(m_row), batched_otsu_count(m_col), batched_otsu_count(sgd_row), batched_otsu_count(sgd_col)]
            + [nan, nan, nan, nan])
    sq = {'m': sq_m.sum(), 'sgd': sq_sgd.sum(), 'sh': sq_sh.sum(), 'rp': sq_rp.sum()}
    profiles = {'lora_row': m_row, 'lora_col': m_col, 'fft_row': sgd_row, 'fft_col': sgd_col,
                'sh_row': sh_row, 'sh_col': sh_col}
    norms = {'m': norm_m, 'sgd': norm_sgd, 'sh': norm_sh, 'rp': norm_rp}
    return cols, sq, profiles, norms


def batch_metrics(U, V, S, Q, SQ, Gc, c_sgd, Gb, Kb, norms):
    """Monitor v2, per-layer metrics of the four updates on one batch b, from that batch's dense gradient Gb = Γ_bᵀ X_b
    (L, out, in) and input Gram Kb = X_bᵀ X_b (L, in, in), so any number of tokens costs the same. The layer output
    changes Y_u = X_b Δ_uᵀ enter only through ⟨Y_a, Y_r⟩ = Σ (Δ_a Kb) ⊙ Δ_r. Δ_m = U Vᵀ, Δ_sgd = c_sgd·Gc (Gc: the
    gradient on b_t), Δ_sh = S, Δ_rp = SQ Qᵀ. norms: per-layer weight norms by update. Sums in float64. Returns
    ((L,) columns in batch_layer_names order, per-layer ⟨Gb, Δ_u⟩ by update)."""
    Ut = U.transpose(1, 2)
    SQt = SQ.transpose(1, 2)
    VK = V.transpose(1, 2) @ Kb
    QK = Q.transpose(1, 2) @ Kb
    yy = {('m', 'm'): f64sum((Ut @ U) * (VK @ V)),
          ('sgd', 'sgd'): c_sgd ** 2 * f64sum((Gc @ Kb) * Gc),
          ('sh', 'sh'): f64sum((S @ Kb) * S),
          ('rp', 'rp'): f64sum((SQt @ SQ) * (QK @ Q)),
          ('m', 'sgd'): c_sgd * f64sum(VK * (Ut @ Gc)),
          ('m', 'sh'): f64sum(VK * (Ut @ S)),
          ('rp', 'sh'): f64sum(QK * (SQt @ S))}
    gdot = {'m': f64sum(U * (Gb @ V)), 'sgd': c_sgd * f64sum(Gb * Gc), 'sh': f64sum(Gb * S),
            'rp': f64sum(SQ * (Gb @ Q))}
    out = []
    for a, r in EXACT_PAIRS:
        aa, rr, ar = yy[a, a], yy[r, r], yy[a, r]
        out += [ar / (aa * rr).sqrt(), (aa + rr - 2 * ar) / rr, (aa / rr).sqrt()]
    cols = ([f64sum(Gb * Gb).sqrt()] + [gdot[u] for u in EXACT_UPDATES]
            + [-gdot[u] / norms[u].double() for u in EXACT_UPDATES] + out
            + [yy[u, u] for u in EXACT_UPDATES] + [yy[a, a] + yy[r, r] - 2 * yy[a, r] for a, r in EXACT_PAIRS])
    return cols, gdot


PAIR_IDX = [(EXACT_UPDATES.index(a), EXACT_UPDATES.index(r)) for a, r in EXACT_PAIRS]


def seq_fs_sums(z, dz, dh, y, mask, chunk):
    """Exact function-space sums for one sequence, in float64. z (T, V): logits at W_t; dz (4, T, V) and dh (4, T, H):
    the exact changes of the logits and the last hidden state under each update (EXACT_UPDATES order); y (T,): y[t] is
    the token after t (any valid id where mask is False); mask (T,) bool: the positions that count, for the next-token
    loss, the KL and the hidden change. KL(p_t ‖ p_u) = log1p(E_p[e^w − 1 − w]) with w the centered score change, the
    loss change is E_p[dz] − dz_y + KL, and KL(p_r ‖ p_a) the same at p_r (exact_fs.exact_stats' forms, no
    cancellation). C: Fisher covariances at p_t. Rows are processed `chunk` positions at a time."""
    n = len(EXACT_UPDATES)
    dev = z.device
    zeros = lambda *shape: torch.zeros(*shape, dtype=torch.float64, device=dev)
    S = {'n': mask.sum().double(), 'loss0': zeros(()), 'kl': zeros(n), 'dL': zeros(n), 'C': zeros(n, n),
         'kl_pair': zeros(len(PAIR_IDX))}
    for t0 in range(0, z.shape[0], chunk):
        sl = slice(t0, t0 + chunk)
        m = mask[sl].double()
        yy = y[sl]
        rows = torch.arange(yy.shape[0], device=dev)
        zc = z[sl].double()
        logp = torch.log_softmax(zc, -1)
        p = logp.exp()
        S['loss0'] += -(logp[rows, yy] * m).sum()
        ws = []
        for u in range(n):
            d = dz[u, sl].double()
            w, c = exact_fs.centered(p, d)
            k = torch.log1p((p * exact_fs.phi(w)).sum(-1))
            S['kl'][u] += (k * m).sum()
            S['dL'][u] += ((c - d[rows, yy] + k) * m).sum()
            ws.append(w)
        for u in range(n):
            for v in range(u, n):
                S['C'][u, v] += ((p * ws[u] * ws[v]).sum(-1) * m).sum()
        del ws
        for i, (a, r) in enumerate(PAIR_IDX):
            dr = dz[r, sl].double()
            pr = torch.softmax(zc + dr, -1)
            w, _ = exact_fs.centered(pr, dz[a, sl].double() - dr)
            S['kl_pair'][i] += (torch.log1p((pr * exact_fs.phi(w)).sum(-1)) * m).sum()
    S['C'] = S['C'].triu() + S['C'].triu(1).T
    hd = dh.double() * mask.double()[None, :, None]
    S['H'] = torch.einsum('uth,vth->uv', hd, hd)
    S['Hd'] = torch.stack([((hd[a] - hd[r]) ** 2).sum() for a, r in PAIR_IDX])
    return S


def fs_values(S):
    """Values in fs_names order from seq_fs_sums sums added over a batch's sequences: means over the counted positions;
    Fisher cosine and size ratio from C, hidden cosine / relative error / size ratio from the hidden Gram H."""
    kl = S['kl'] / S['n']
    C, H = S['C'], S['H']
    vals = [S['loss0'] / S['n']] + list(kl) + list(S['dL'] / S['n'])
    for i, (a, r) in enumerate(PAIR_IDX):
        kl_ar = S['kl_pair'][i] / S['n']
        vals += [kl_ar, kl_ar / kl[r], C[a, r] / (C[a, a] * C[r, r]).sqrt(), (C[a, a] / C[r, r]).sqrt(),
                 H[a, r] / (H[a, a] * H[r, r]).sqrt(), (S['Hd'][i] / H[r, r]).sqrt(), (H[a, a] / H[r, r]).sqrt()]
    return torch.stack(vals)


class UpdateMonitor:
    """Hooks every adapted layer of `lora_model`, keeps the all-layer shadow optimizer, and computes / buffers / writes
    the per-step metrics. Call before_step() after backward and before optimizer.step(), after_step() right after it."""

    def factor_A(self, m, a):
        """The adapter's right factor: A, or A diag(c) for colscale_lora."""
        if self.colscale:
            return m.lora_A[a].weight.detach() * m.col_scale(a).detach()[None, :]
        return m.lora_A[a].weight.detach()

    def __init__(self, lora_model, probe_model, adapter_names, make_shadow_optimizer, topk_fracs, capture_cols,
                 tracked_layers, output_dir, num_steps, flush_every, chunk_every, profile_from_step,
                 metrics_writer, batch_text_layer, batch_text_dup, rank_bound, profiles, norm_sums,
                 random_rank, random_seed, fs_mode, fs_dtype, fs_every, sgd_ref, colscale, fs_batch=1, norm_params=()):
        assert fs_mode in ('jvp', 'exact', 'two_stream'), fs_mode
        assert not norm_params or fs_mode == 'two_stream', "--train_norms: the norm change enters the two_stream pass only"
        # sgd_ref False (v2 only): no plain-gradient reference; every column with 'sgd' in its name is NaN (the step is
        # set to NaN, so nothing is computed against a zero or arbitrary SGD step) and before_step takes sgd_ref_lr None.
        assert sgd_ref or fs_mode != 'jvp', "the SGD reference can be switched off in monitor v2 only"
        self.sgd_ref = sgd_ref
        assert fs_mode != 'jvp' or (fs_dtype == torch.float32 and fs_every == 1), "jvp mode: float32, every step"
        # 'jvp' keeps the original monitor (v1, unsuffixed names); 'exact' and 'two_stream' are monitor v2.
        self.v2 = fs_mode != 'jvp'
        self.paused = False
        self.probe_active = False
        self.token_mask = None
        root = lora_model.base_model.model
        self.adapter_names = adapter_names
        # colscale_lora (lora_variants.py): Δ = s B A diag(c), so the factors are B and A_eff = A diag(c); the factored delta
        # s(B'A'_eff - B A_eff) and the probe's W_t = base + s B A_eff then hold as for default LoRA.
        self.colscale = colscale
        by_type = {}
        for name, module in root.named_modules():
            if isinstance(module, LoraLayer):
                assert name.startswith("model."), f"unexpected adapted module name {name}"
                by_type.setdefault(name.split(".")[-1], []).append((name, module))
        self.groups = []
        offset = 0
        for mtype, entries in by_type.items():
            names = [n for n, _ in entries]
            modules = [m for _, m in entries]
            shapes = {tuple(m.base_layer.weight.shape) for m in modules}
            assert len(shapes) == 1, f"{mtype}: adapted layers of one type have different shapes {shapes}"
            out_dim, in_dim = shapes.pop()
            for m in modules:
                for a in adapter_names:
                    assert m.lora_A[a].weight.dtype == torch.float32 and m.lora_B[a].weight.dtype == torch.float32
                    assert (not colscale) or m.lora_colscale[a].dtype == torch.float32
                    assert m.scaling[a] == modules[0].scaling[a]
            device = modules[0].base_layer.weight.device
            S = torch.zeros(len(modules), out_dim, in_dim, dtype=torch.float32, device=device)
            shadow_params = [torch.nn.Parameter(S[l]) for l in range(len(modules))]
            for l, p in enumerate(shadow_params):
                assert p.data_ptr() == S[l].data_ptr(), "shadow parameter does not share storage with its group buffer"
            probe_names = [n.removeprefix("model.") + ".weight" for n in names]
            base = [probe_model.model.get_parameter(pn) for pn in probe_names]
            for b, m in zip(base, modules):
                assert b.dtype == fs_dtype and tuple(b.shape) == (out_dim, in_dim)
                # v2 overwrites the probe's adapted weights with W_t every step, built from this base weight.
                assert not self.v2 or torch.equal(b, m.base_layer.weight.to(fs_dtype)), f"probe/base weight differ"
            group = {'type': mtype, 'names': names, 'modules': modules, 'S': S, 'shadow_params': shadow_params,
                     'probe_names': probe_names, 'base': base, 'offset': offset, 'L': len(modules)}
            if self.v2:
                # Dense gradient and input Gram per layer, summed over the micro-batches of a step by the hooks:
                # G, K on b_t from the training model; Gn, Kn on b_{t+1} from the probe at W_t.
                for k, shape in (('G', (out_dim, in_dim)), ('K', (in_dim, in_dim)),
                                 ('Gn', (out_dim, in_dim)), ('Kn', (in_dim, in_dim))):
                    group[k] = torch.zeros(len(modules), *shape, dtype=torch.float32, device=device)
                group['probe_modules'] = [probe_model.model.get_submodule(pn.removesuffix('.weight'))
                                          for pn in probe_names]
            self.groups.append(group)
            offset += len(modules)
        self.layer_names = [n for g in self.groups for n in g['names']]
        self.n_layers = offset
        self.device = self.groups[0]['S'].device
        # Δ_rp's random subspaces come from this generator only, never from the global RNG that training uses.
        self.random_rank = random_rank
        self.rp_gen = torch.Generator(device=self.device).manual_seed(random_seed)
        self.shadow_opt = make_shadow_optimizer([p for g in self.groups for p in g['shadow_params']])
        self.tracked = {}
        for key, dotted in tracked_layers.items():
            gi = next(i for i, g in enumerate(self.groups) if dotted in g['names'])
            self.tracked[key] = (gi, self.groups[gi]['names'].index(dotted))

        self.probe = probe_model
        self.probe_base = probe_model.model
        self.E = probe_model.lm_head.weight
        assert self.E.dtype == fs_dtype
        self.fs_mode, self.fs_dtype, self.fs_every = fs_mode, fs_dtype, fs_every
        # fs_batch > 1 (two_stream only): exact_fs.two_stream_batch on up to fs_batch right-padded sequences at once;
        # 1 is the per-sequence path of the Phase A runs
        assert fs_batch == 1 or fs_mode == 'two_stream', "fs_batch > 1 needs fs_mode two_stream"
        self.fs_batch = fs_batch

        self.captured = {}
        self.norm_slots = []
        if self.v2:
            all_names = sorted(pn for g in self.groups for pn in g['probe_names'])
            assert all_names == sorted(exact_fs.linear_names(probe_model.config.num_hidden_layers)), \
                "monitor v2 runs the whole model from W_t: every linear weight must be adapted (all-linear LoRA)"
            self.P = exact_fs.small_params(probe_model, fs_dtype)
            # --train_norms (norm_params: (name, parameter) of every trained RMSNorm weight of the training model): every
            # step the probe copies them, so it runs at the whole W_t, and Δ_m's function-space change includes their step
            # (the run's real step); Δ_sgd, Δ_sh and Δ_rp change the linear weights only. Weight-space and per-layer
            # metrics cover the linear layers only. self.P's norms are the probe's own tensors (asserted), so one copy
            # updates both.
            if norm_params:
                probe_named = dict(probe_model.named_parameters())
                keys = {'ln1': 'input_layernorm', 'ln2': 'post_attention_layernorm', 'qn': 'self_attn.q_norm',
                        'kn': 'self_attn.k_norm'}
                slots = [(('norm',), 'model.norm.weight')] + [(('layers', i, k), f'model.layers.{i}.{v}.weight')
                                                              for i in range(len(self.P['layers'])) for k, v in keys.items()]
                train_named = {n.removeprefix('base_model.model.'): p for n, p in norm_params}
                assert sorted(train_named) == sorted(pn for _, pn in slots), "trained norms differ from the probe's norms"
                for path, pn in slots:
                    target = self.P['norm'] if path[0] == 'norm' else self.P['layers'][path[1]][path[2]]
                    assert target.data_ptr() == probe_named[pn].data_ptr(), f"P does not share {pn} with the probe"
                    assert train_named[pn].dtype == torch.float32 and probe_named[pn].dtype == fs_dtype
                    self.norm_slots.append((path, train_named[pn], probe_named[pn]))
            self.rope = {}
            self.handles = [m.register_forward_hook(self._make_dense_hook(g['G'][l], g['K'][l], 'train'))
                            for g in self.groups for l, m in enumerate(g['modules'])]
            self.handles += [m.register_forward_hook(self._make_dense_hook(g['Gn'][l], g['Kn'][l], 'probe'))
                             for g in self.groups for l, m in enumerate(g['probe_modules'])]
        else:
            self.handles = [m.register_forward_hook(self._make_hook(n))
                            for g in self.groups for n, m in zip(g['names'], g['modules'])]

        self.topk_fracs = topk_fracs
        self.capture_cols = capture_cols
        self.metric_names = layer_metric_names_v2(capture_cols) if self.v2 else layer_metric_names(capture_cols)
        self.metric_idx = {n: i for i, n in enumerate(self.metric_names)}
        self.global_names = (EXACT_FS_NAMES + TRAIN_GLOBAL_NAMES_V2 if self.v2
                             else FUNCTION_SPACE_NAMES + TRAIN_GLOBAL_NAMES)
        self.sgd_layer_idx = [i for i, n in enumerate(self.metric_names) if 'sgd' in n]
        self.sgd_global_idx = [i for i, n in enumerate(self.global_names) if 'sgd' in n]
        self.sgd_val_idx = [i for i, n in enumerate(fs_names('val')) if 'sgd' in n]
        self.num_steps = num_steps
        self.flush_every = flush_every
        self.chunk_every = chunk_every
        self.profile_from_step = profile_from_step
        self.metrics_writer = metrics_writer
        self.batch_text_layer = batch_text_layer
        self.batch_text_dup = batch_text_dup
        self.rank_bound = rank_bound
        self.profiles = profiles
        self.norm_sums = norm_sums
        self.output_dir = output_dir
        (output_dir / "monitor_layers").mkdir(exist_ok=True)

        self.layer_buf = torch.full((flush_every, self.n_layers, len(self.metric_names)), float('nan'), device=self.device)
        self.global_buf = torch.full((flush_every, len(self.global_names)), float('nan'), dtype=torch.float64,
                                     device=self.device)
        self.rows = []
        self.prof_buf = {key: [] for key in self.tracked}
        self.chunk_steps, self.chunk_vals = [], []
        self.sv_steps, self.sv_vals = [], []
        self.global_file = open(output_dir / "monitor_global.csv", "w", newline="")
        self.global_writer = csv.writer(self.global_file)
        self.global_writer.writerow(['step', 'lora_loss', 'lr', 'grad_norm'] + self.global_names)
        if self.v2:
            # One row per checkpoint: the exact function-space values on the fixed validation probe, for the updates of
            # the step taken from the checkpoint's weights (row 'step' = the checkpoint's step).
            self.val_file = open(output_dir / "monitor_val.csv", "w", newline="")
            self.val_writer = csv.writer(self.val_file)
            self.val_writer.writerow(['step'] + fs_names('val'))
        self.t_flush = time.perf_counter()
        # v2: GPU-synchronized wall time per monitor section, summed between flushes and printed per step there.
        self.sections = {}
        type_counts = ", ".join(f"{g['type']} x{g['L']}" for g in self.groups)
        print(f"monitor: {self.n_layers} adapted layers ({type_counts}); {len(self.metric_names)} per-layer metrics")

    def _make_hook(self, name):
        def forward_hook(module, inputs, output):
            if self.paused:
                return
            self.captured[name] = {'x': inputs[0].detach().reshape(-1, inputs[0].shape[-1])}
            output.register_hook(
                lambda g: self.captured[name].__setitem__('grad_out', g.detach().reshape(-1, g.shape[-1])))
        return forward_hook

    def _make_dense_hook(self, G, K, model):
        """Monitor v2: adds this forward/backward's Γᵀ X to G and Xᵀ X to K (fp32), X the layer input and Γ = dL/dy,
        so the micro-batches of a step sum to the full batch's values. model 'train': the training model, counted
        unless paused, X rows masked by set_token_mask (pad positions out of K; their Γ is 0); 'probe': the probe, only
        inside probe_grads."""
        def forward_hook(module, inputs, output):
            if (self.paused if model == 'train' else not self.probe_active):
                return
            x = inputs[0].detach()
            mask = self.token_mask if model == 'train' else None

            def grad_hook(g):
                xf = x.reshape(-1, x.shape[-1]).float()
                if mask is not None:
                    xf = xf * mask.reshape(-1, 1)
                G.addmm_(g.detach().reshape(-1, g.shape[-1]).float().T, xf)
                K.addmm_(xf.T, xf)
            output.register_hook(grad_hook)
        return forward_hook

    @contextlib.contextmanager
    def timed(self, name):
        """v2: adds this section's synchronized wall time to self.sections[name]."""
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        yield
        torch.cuda.synchronize()
        self.sections[name] = self.sections.get(name, 0.0) + time.perf_counter() - t0

    @contextlib.contextmanager
    def pause(self):
        """Hooks on the training model off (forwards outside training steps, e.g. validation)."""
        assert not self.paused
        self.paused = True
        yield
        self.paused = False

    def set_token_mask(self, mask):
        """Monitor v2: (B, T) bool mask of the next micro-batch's real (non-pad) positions, or None (all real)."""
        self.token_mask = None if mask is None else mask.float()

    def state_dict(self):
        """What a resumed run needs to continue bit-identically: the shadow optimizer and the Δ_rp generator."""
        return {'shadow_opt': self.shadow_opt.state_dict(), 'rp_gen': self.rp_gen.get_state()}

    def load_state_dict(self, state):
        self.shadow_opt.load_state_dict(state['shadow_opt'])
        self.rp_gen.set_state(state['rp_gen'])

    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()

    @torch.no_grad()
    def before_step(self, step_num, step_lr, shadow_lr, sgd_ref_lr, shadow_max_norm):
        """After backward, before optimizer.step(): read each layer's dL/dW (v1: from X and dL/dy; v2: the hooks' dense
        G), the pre-update adapter weights, build W_t for the probe model, and step the all-layer shadow optimizer from
        zero with G at shadow_lr. step_lr is the training lr (logged); the SGD reference step is −sgd_ref_lr·G.
        shadow_max_norm > 0 (v2 only): the shadow and the SGD reference see G clipped to that global norm over all
        adapted matrices, as full fine-tuning with that clip would; 0 = no clipping. step_num is 1-based."""
        with record_function("monitor/before_step"), (self.timed('before_step') if self.v2 else contextlib.nullcontext()):
            assert self.v2 or shadow_max_norm == 0, "shadow clipping is monitor v2 only"
            self.step_lr, self.sgd_ref_lr = step_lr, sgd_ref_lr
            self.fs_step = self.fs_mode == 'jvp' or (step_num - 1) % self.fs_every == 0
            self.cur = []
            self.W_t = {}
            self.clip_coef = 1.0
            if shadow_max_norm > 0:
                g_norm = sum((g['G'].double() ** 2).sum() for g in self.groups).sqrt().item()
                self.clip_coef = min(1.0, shadow_max_norm / (g_norm + 1e-6))
            assert (sgd_ref_lr is None) == (not self.sgd_ref), "sgd_ref_lr must be None exactly when sgd_ref is off"
            self.c_sgd = -sgd_ref_lr * self.clip_coef if self.sgd_ref else float('nan')
            for g in self.groups:
                pre = {a: {'A': torch.stack([self.factor_A(m, a) for m in g['modules']]),
                           'B': torch.stack([m.lora_B[a].weight.detach() for m in g['modules']]),
                           's': g['modules'][0].scaling[a]} for a in self.adapter_names}
                if self.v2:
                    G = g['G']
                    # The probe's adapted weights become W_t = base + Σ s·BA, rebuilt from the bf16 base every step
                    # (no accumulation), in fs_dtype.
                    dt = self.fs_dtype
                    delta = sum(p['s'] * torch.bmm(p['B'].to(dt), p['A'].to(dt)) for p in pre.values())
                    for l, m in enumerate(g['modules']):
                        g['base'][l].copy_(m.base_layer.weight.to(dt) + delta[l])
                    self.cur.append({'pre': pre})
                else:
                    X = torch.stack([self.captured[n]['x'] for n in g['names']]).float()
                    Gam = torch.stack([self.captured[n]['grad_out'] for n in g['names']]).float()
                    G = torch.bmm(Gam.transpose(1, 2), X)
                    delta = sum(p['s'] * torch.bmm(p['B'], p['A']) for p in pre.values())
                    for l, pn in enumerate(g['probe_names']):
                        self.W_t[pn] = g['base'][l] + delta[l]
                    self.cur.append({'X': X, 'Gam': Gam, 'G': G, 'pre': pre})
                g['S'].zero_()
                for l, p in enumerate(g['shadow_params']):
                    p.grad = G[l] if self.clip_coef == 1.0 else G[l] * self.clip_coef
            if self.norm_slots:
                with torch.no_grad():
                    for _, p_train, p_probe in self.norm_slots:
                        p_probe.copy_(p_train)
                self.norm_pre = [p_train.detach().clone() for _, p_train, _ in self.norm_slots]
            for group in self.shadow_opt.param_groups:
                group['lr'] = shadow_lr
            self.shadow_opt.step()
            for g in self.groups:
                for p in g['shadow_params']:
                    p.grad = None
            self.captured.clear()

    @torch.no_grad()
    def after_step(self, step_num, lora_loss, grad_norm, next_ids, svd_step, checkpoint, batch_n_chars, batch_text):
        """Monitor v1 (fs_mode 'jvp'), right after optimizer.step(). step_num is 1-based. next_ids: the next training
        batch (None on the last step, whose function-space values are NaN). Returns, on checkpoint steps, dense deltas
        and metric values of the tracked layers; otherwise None."""
        assert not self.v2
        lr = self.sgd_ref_lr
        row = (step_num - 1) % self.flush_every
        tangents = {}
        tot = {k: torch.zeros((), dtype=torch.float64, device=self.device)
               for k in ('sq_m', 'sq_sgd', 'sq_sh', 'gdot_m', 'gdot_sgd', 'gdot_sh')}
        tracked_out = {}
        sv_ba = []
        with record_function("monitor/layer_metrics"):
            for gi, (g, cur) in enumerate(zip(self.groups, self.cur)):
                post = {a: {'A': torch.stack([self.factor_A(m, a) for m in g['modules']]),
                            'B': torch.stack([m.lora_B[a].weight.detach() for m in g['modules']])}
                        for a in self.adapter_names}
                U_a = {a: torch.cat([p['s'] * (post[a]['B'] - p['B']), p['s'] * p['B']], 2) for a, p in cur['pre'].items()}
                V_a = {a: torch.cat([post[a]['A'].transpose(1, 2), (post[a]['A'] - p['A']).transpose(1, 2)], 2)
                       for a, p in cur['pre'].items()}
                U = torch.cat([U_a[a] for a in self.adapter_names], 2)
                V = torch.cat([V_a[a] for a in self.adapter_names], 2)
                Q, _ = torch.linalg.qr(torch.randn(g['L'], g['S'].shape[2], self.random_rank, device=self.device,
                                                   generator=self.rp_gen))
                values, sums, prof, D_rp = group_metrics(U, V, cur['X'], cur['Gam'], g['S'], lr, self.topk_fracs, Q)
                if svd_step:
                    with record_function("monitor/svd"):
                        sv_m = factored_svdvals(U.double(), V.double())
                        sv_g = lr * factored_svdvals(cur['Gam'].transpose(1, 2).double(), cur['X'].transpose(1, 2).double())
                        for col, v in (('lora_effective_rank', batched_effective_rank(sv_m)),
                                       ('lora_stable_rank', batched_stable_rank(sv_m)),
                                       ('sgd_effective_rank', batched_effective_rank(sv_g)),
                                       ('sgd_stable_rank', batched_stable_rank(sv_g))):
                            values[:, self.metric_idx[col]] = v.float().to(self.device)
                        Uc = torch.cat([cur['pre'][a]['s'] * post[a]['B'] for a in self.adapter_names], 2)
                        Vc = torch.cat([post[a]['A'].transpose(1, 2) for a in self.adapter_names], 2)
                        sv_ba.append(factored_svdvals(Uc.double(), Vc.double()))
                self.layer_buf[row, g['offset']:g['offset'] + g['L']] = values
                for k in tot:
                    tot[k] += sums[k].double()
                # (L, 4, out, in): the tangents Δ_m, G (the SGD step is −lr·G), Δ_sh, Δ_rp, stacked for the vmapped jvp.
                tangent_stack = torch.stack([torch.bmm(U, V.transpose(1, 2)), cur['G'], g['S'], D_rp], 1)
                dm = tangent_stack[:, 0]
                for l, pn in enumerate(g['probe_names']):
                    tangents[pn] = tangent_stack[l]
                for key, (tgi, l) in self.tracked.items():
                    if tgi != gi:
                        continue
                    if 0 < self.profile_from_step <= step_num:
                        self.prof_buf[key].append((step_num, {k: v[l].clone() for k, v in prof.items()}))
                    if checkpoint:
                        tracked_out[key] = {
                            'lora_delta': dm[l].clone(), 'fft_delta': -lr * cur['G'][l], 'shadow_delta': g['S'][l].clone(),
                            'per_adapter_delta': {a: U_a[a][l] @ V_a[a][l].T for a in self.adapter_names},
                            'monitor_metrics': dict(zip(self.metric_names, values[l].tolist())),
                        }

        with record_function("monitor/function_space"):
            if next_ids is None:
                fs = torch.full((len(FUNCTION_SPACE_NAMES),), float('nan'), dtype=torch.float64, device=self.device)
            else:
                fs = self.function_space(next_ids, tangents, lr)
        norms = [tot['sq_m'].sqrt(), tot['sq_sgd'].sqrt(), tot['sq_sh'].sqrt()]
        gdots = [tot['gdot_m'], tot['gdot_sgd'], tot['gdot_sh']]
        train_global = torch.stack(gdots + norms + [-gd / n for gd, n in zip(gdots, norms)])
        self.global_buf[row] = torch.cat([fs, train_global])
        self.rows.append({'step': step_num, 'lora_loss': lora_loss, 'lr': self.step_lr, 'grad_norm': grad_norm,
                          'batch_n_chars': batch_n_chars, 'batch_text': batch_text})
        self.W_t, self.cur = None, None

        if svd_step:
            self.sv_steps.append(step_num)
            self.sv_vals.append(torch.cat(sv_ba).float().cpu())
            torch.save({'steps': torch.tensor(self.sv_steps), 'singular_values': torch.stack(self.sv_vals),
                        'layer_names': self.layer_names}, self.output_dir / "monitor_sv.pt")
        if checkpoint:
            last = dict(zip(self.global_names, self.global_buf[row].tolist()))
            for t in tracked_out.values():
                t['monitor_global'] = last
        if row == self.flush_every - 1 or step_num == self.num_steps:
            self.flush()
        return tracked_out if checkpoint else None

    def function_space(self, ids, tangents, lr):
        """First-order change of the last hidden state and the logits on `ids` under each update, by forward-mode
        jvp of the fp32 probe model at W_t (TF32 matmuls; the tangent is propagated separately from the primal, so
        its precision is relative to itself). tangents[name] is (4, out, in): Δ_m, G, Δ_sh, Δ_rp; one jvp is vmapped
        over the four (one dispatch pass; for three tangents it was 126 ms vs 324 ms for three jvps). The SGD tangent G
        is scaled by −lr afterwards. Returns values in FUNCTION_SPACE_NAMES order."""
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        attention_mask = torch.ones_like(ids)

        def last_hidden(params):
            return functional_call(self.probe_base, params, args=(),
                                   kwargs={'input_ids': ids, 'attention_mask': attention_mask, 'use_cache': False}
                                   ).last_hidden_state

        h = last_hidden(self.W_t)
        dh = vmap(lambda t: jvp(last_hidden, (self.W_t,), (t,))[1])(tangents)
        H = h.shape[-1]
        dh = dh.reshape(4, -1, H) * torch.tensor([1.0, -lr, 1.0, 1.0], device=dh.device)[:, None, None]
        z = h.reshape(-1, H) @ self.E.T
        dz = dh @ self.E.T
        torch.backends.cuda.matmul.allow_tf32 = tf32
        f_old, f_rp = fisher_stats(z, dz, ids)
        h_old, h_rp = hidden_stats(dh)
        return torch.cat([f_old, h_old, f_rp, h_rp])

    @torch.no_grad()
    def after_step_v2(self, step_num, lora_loss, grad_norm, cur_probe, nxt_probe, svd_step, checkpoint, batch_n_chars,
                      batch_text, val_probe):
        """Monitor v2, right after optimizer.step(). step_num is 1-based; the model was at W_t = W_{step_num−1}.
        cur_probe / nxt_probe / val_probe: lists of (ids (T,), mask (T,) bool) sequences, mask[t] True where the
        next-token prediction at t counts. cur_probe: from b_t; nxt_probe: from b_{t+1} (None on the last step: _nxt
        values NaN), which also gives the next batch's gradient and Gram for the per-layer _nxt metrics; val_probe: the
        validation probe on checkpoint steps (a monitor_val.csv row for step step_num − 1), else None. The exact
        function-space values run on steps 1, 1 + fs_every, ...; other steps get NaN. Returns, on checkpoint steps,
        dense deltas and metric values of the tracked layers; otherwise None."""
        c_sgd = self.c_sgd
        row = (step_num - 1) % self.flush_every
        has_nxt = nxt_probe is not None
        if has_nxt:
            with record_function("monitor/next_batch_grad"), self.timed('next_batch_grad'):
                self.probe_grads(nxt_probe)
        need_upd = (self.fs_step or val_probe is not None)
        zero = lambda: torch.zeros((), dtype=torch.float64, device=self.device)
        sq_tot = {u: zero() for u in EXACT_UPDATES}
        gdot_tot = {(u, b): zero() for b in ('cur', 'nxt') for u in EXACT_UPDATES}
        upd = {}
        tracked_out = {}
        sv_ba = []
        with record_function("monitor/layer_metrics"), self.timed('layer_metrics'):
            for gi, (g, cur) in enumerate(zip(self.groups, self.cur)):
                post = {a: {'A': torch.stack([self.factor_A(m, a) for m in g['modules']]),
                            'B': torch.stack([m.lora_B[a].weight.detach() for m in g['modules']])}
                        for a in self.adapter_names}
                U_a = {a: torch.cat([p['s'] * (post[a]['B'] - p['B']), p['s'] * p['B']], 2) for a, p in cur['pre'].items()}
                V_a = {a: torch.cat([post[a]['A'].transpose(1, 2), (post[a]['A'] - p['A']).transpose(1, 2)], 2)
                       for a, p in cur['pre'].items()}
                U = torch.cat([U_a[a] for a in self.adapter_names], 2)
                V = torch.cat([V_a[a] for a in self.adapter_names], 2)
                Q, _ = torch.linalg.qr(torch.randn(g['L'], g['S'].shape[2], self.random_rank, device=self.device,
                                                   generator=self.rp_gen))
                S, G = g['S'], g['G']
                SQ = S @ Q
                wcols, sq, prof, norms = weight_metrics(U, V, S, SQ, G, c_sgd, self.topk_fracs)
                bcur, gd_cur = batch_metrics(U, V, S, Q, SQ, G, c_sgd, G, g['K'], norms)
                if has_nxt:
                    bnxt, gd_nxt = batch_metrics(U, V, S, Q, SQ, G, c_sgd, g['Gn'], g['Kn'], norms)
                else:
                    nan = torch.full((g['L'],), float('nan'), dtype=torch.float64, device=self.device)
                    bnxt = [nan] * len(bcur)
                    gd_nxt = {u: nan for u in EXACT_UPDATES}
                values = torch.stack([c.float() for c in wcols + bcur + bnxt], 1)
                if not self.sgd_ref:
                    values[:, self.sgd_layer_idx] = float('nan')
                if svd_step:
                    with record_function("monitor/svd"):
                        sv_m = factored_svdvals(U.double(), V.double())
                        # singular values of c·G from the eigenvalues of the smaller Gram of G
                        Gd = G.double()
                        gram = Gd @ Gd.transpose(1, 2) if G.shape[1] <= G.shape[2] else Gd.transpose(1, 2) @ Gd
                        sv_g = abs(c_sgd) * torch.linalg.eigvalsh(gram).clamp(min=0).sqrt()
                        for col, v in (('lora_effective_rank', batched_effective_rank(sv_m)),
                                       ('lora_stable_rank', batched_stable_rank(sv_m)),
                                       ('sgd_effective_rank', batched_effective_rank(sv_g)),
                                       ('sgd_stable_rank', batched_stable_rank(sv_g))):
                            values[:, self.metric_idx[col]] = v.float().to(self.device)
                        Uc = torch.cat([cur['pre'][a]['s'] * post[a]['B'] for a in self.adapter_names], 2)
                        Vc = torch.cat([post[a]['A'].transpose(1, 2) for a in self.adapter_names], 2)
                        sv_ba.append(factored_svdvals(Uc.double(), Vc.double()))
                self.layer_buf[row, g['offset']:g['offset'] + g['L']] = values
                for u in EXACT_UPDATES:
                    sq_tot[u] += sq[u].double()
                    gdot_tot[u, 'cur'] += gd_cur[u].sum()
                    gdot_tot[u, 'nxt'] += gd_nxt[u].sum()
                if need_upd:
                    D_sgd = c_sgd * G
                    for l, pn in enumerate(g['probe_names']):
                        upd[pn] = [('fact', U[l], V[l]), ('dense', D_sgd[l]), ('dense', S[l]), ('fact', SQ[l], Q[l])]
                for key, (tgi, l) in self.tracked.items():
                    if tgi != gi:
                        continue
                    if 0 < self.profile_from_step <= step_num:
                        self.prof_buf[key].append((step_num, {k: v[l].clone() for k, v in prof.items()}))
                    if checkpoint:
                        tracked_out[key] = {
                            'lora_delta': U[l] @ V[l].T, 'fft_delta': c_sgd * G[l], 'shadow_delta': S[l].clone(),
                            'per_adapter_delta': {a: U_a[a][l] @ V_a[a][l].T for a in self.adapter_names},
                            'monitor_metrics': dict(zip(self.metric_names, values[l].tolist())),
                        }

        # --train_norms: the norms' step, in Δ_m's stream only
        dnorm = None
        if need_upd and self.norm_slots:
            dnorm = {'norm': None, 'layers': [{} for _ in self.P['layers']]}
            for (path, p_train, _), pre in zip(self.norm_slots, self.norm_pre):
                dw = torch.zeros(len(EXACT_UPDATES), pre.shape[0], dtype=self.fs_dtype, device=pre.device)
                dw[EXACT_UPDATES.index('m')] = (p_train.detach() - pre).to(self.fs_dtype)
                if path[0] == 'norm':
                    dnorm['norm'] = dw
                else:
                    dnorm['layers'][path[1]][path[2]] = dw
        self.norm_pre = None
        with record_function("monitor/function_space"):
            n_fs = len(fs_names('cur'))
            nan_fs = torch.full((n_fs,), float('nan'), dtype=torch.float64, device=self.device)
            with self.timed('fs_cur'):
                fs_cur = self.function_space_v2(cur_probe, upd, dnorm) if self.fs_step else nan_fs
            with self.timed('fs_nxt'):
                fs_nxt = self.function_space_v2(nxt_probe, upd, dnorm) if self.fs_step and has_nxt else nan_fs
            if val_probe is not None:
                with self.timed('fs_val'):
                    fs_val = self.function_space_v2(val_probe, upd, dnorm)
                if not self.sgd_ref:
                    fs_val[self.sgd_val_idx] = float('nan')
                self.val_writer.writerow([step_num - 1] + fs_val.tolist())
                self.val_file.flush()
        norms = {u: sq_tot[u].sqrt() for u in EXACT_UPDATES}
        train_global = ([norms[u] for u in EXACT_UPDATES] + [torch.tensor(self.clip_coef, dtype=torch.float64,
                                                                           device=self.device)]
                        + [gdot_tot[u, b] for b in ('cur', 'nxt') for u in EXACT_UPDATES]
                        + [-gdot_tot[u, b] / norms[u] for b in ('cur', 'nxt') for u in EXACT_UPDATES])
        self.global_buf[row] = torch.cat([fs_cur, fs_nxt, torch.stack(train_global)])
        if not self.sgd_ref:
            self.global_buf[row, self.sgd_global_idx] = float('nan')
        self.rows.append({'step': step_num, 'lora_loss': lora_loss, 'lr': self.step_lr, 'grad_norm': grad_norm,
                          'batch_n_chars': batch_n_chars, 'batch_text': batch_text})
        self.cur = None
        del upd
        for g in self.groups:
            g['G'].zero_()
            g['K'].zero_()

        if svd_step:
            self.sv_steps.append(step_num)
            self.sv_vals.append(torch.cat(sv_ba).float().cpu())
            torch.save({'steps': torch.tensor(self.sv_steps), 'singular_values': torch.stack(self.sv_vals),
                        'layer_names': self.layer_names}, self.output_dir / "monitor_sv.pt")
        if checkpoint:
            last = dict(zip(self.global_names, self.global_buf[row].tolist()))
            for t in tracked_out.values():
                t['monitor_global'] = last
        if row == self.flush_every - 1 or step_num == self.num_steps:
            self.flush()
        return tracked_out if checkpoint else None

    @contextlib.contextmanager
    def no_tf32(self):
        tf32, cudnn_tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        yield
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = cudnn_tf32

    def probe_grads(self, probe):
        """Gradient and input Gram of every adapted layer on the probe sequences at W_t (the probe's weights), into the
        groups' Gn / Kn, by one forward and backward of the probe model (TF32 off). The loss is the mean next-token loss
        over all counted positions of all sequences; sequences of equal length run 8 at a time. The logit gradient is
        formed a block of positions at a time (softmax − one-hot), never the whole (tokens × vocab) logit tensor."""
        for g in self.groups:
            g['Gn'].zero_()
            g['Kn'].zero_()
        n_count = sum(int(m.sum()) for _, m in probe)
        chunks = []
        for ids, mask in probe:
            if chunks and len(chunks[-1]) < 8 and chunks[-1][0][0].shape == ids.shape:
                chunks[-1].append((ids, mask))
            else:
                chunks.append([(ids, mask)])
        self.probe_active = True
        with self.no_tf32(), torch.enable_grad():
            for chunk in chunks:
                ids = torch.stack([i for i, _ in chunk])
                mask = torch.stack([m for _, m in chunk]).reshape(-1)
                emb = self.probe_base.embed_tokens(ids).detach().requires_grad_()
                h = self.probe_base(inputs_embeds=emb, attention_mask=torch.ones_like(ids),
                                    use_cache=False).last_hidden_state
                with torch.no_grad():
                    hf = h.reshape(-1, h.shape[-1])
                    y = torch.cat([ids[:, 1:], ids[:, :1]], 1).reshape(-1)    # position T−1 has no next token (masked)
                    gh = torch.empty_like(hf)
                    for t0 in range(0, hf.shape[0], 256):
                        sl = slice(t0, t0 + 256)
                        p = torch.softmax(hf[sl] @ self.E.T, -1)
                        p[torch.arange(p.shape[0], device=p.device), y[sl]] -= 1
                        gh[sl] = (p * (mask[sl, None].to(p.dtype) / n_count)) @ self.E
                h.backward(gh.reshape(h.shape))
        self.probe_active = False

    def function_space_v2(self, probe, upd, dnorm):
        """Exact function-space values (fs_names order, without the suffix) of the four updates on the probe sequences:
        per sequence the logits and last hidden state at W_t and their exact changes under W_t + Δ_u, summed by
        seq_fs_sums, averaged by fs_values. fs_mode 'two_stream': exact_fs.two_stream, the base activations and the four
        differences propagated together (difference forms without cancellation; float32 precision ~1e-5, REPORT.md of
        the precision test). fs_mode 'exact': the HF probe run at W_t and at W_t + Δ_u (dense), differences of the
        outputs; with fs_dtype float64 this is the reference. TF32 off. dnorm: None, or the updates' norm weight changes
        (exact_fs.two_stream; two_stream only)."""
        W = {pn: g['base'][l] for g in self.groups for l, pn in enumerate(g['probe_names'])}
        acc = None
        with self.no_tf32():
            if self.fs_mode == 'two_stream' and self.fs_batch > 1:
                return fs_values(self.batched_fs_sums(probe, W, upd, dnorm))
            if self.fs_mode == 'two_stream':
                outs = []
                for ids, mask in probe:
                    T = ids.shape[0]
                    if T not in self.rope:
                        self.rope[T] = exact_fs.rope_tables(self.probe, T, ids.device)
                    h0, dh = exact_fs.two_stream(self.P, W, upd, ids, *self.rope[T], 'stable', len(EXACT_UPDATES), dnorm)
                    outs.append((ids, mask, h0, dh))
            else:
                assert dnorm is None
                h0s = [self.probe_base(input_ids=ids[None], attention_mask=torch.ones_like(ids[None]),
                                       use_cache=False).last_hidden_state[0] for ids, _ in probe]
                dhs = [[] for _ in probe]
                for u in range(len(EXACT_UPDATES)):
                    params = {pn: W[pn] + dense_delta(ops[u], W[pn].dtype) for pn, ops in upd.items()}
                    for i, (ids, _) in enumerate(probe):
                        h = functional_call(self.probe_base, params, args=(),
                                            kwargs={'input_ids': ids[None], 'attention_mask': torch.ones_like(ids[None]),
                                                    'use_cache': False}).last_hidden_state[0]
                        dhs[i].append(h - h0s[i])
                    del params
                outs = [(ids, mask, h0s[i], torch.stack(dhs[i])) for i, (ids, mask) in enumerate(probe)]
            for ids, mask, h0, dh in outs:
                y = torch.cat([ids[1:], ids[:1]])
                S = seq_fs_sums(h0 @ self.E.T, dh @ self.E.T, dh, y, mask, 128)
                acc = S if acc is None else {k: acc[k] + S[k] for k in S}
        return fs_values(acc)

    def batched_fs_sums(self, probe, W, upd, dnorm):
        """seq_fs_sums totals over the probe with exact_fs.two_stream_batch: sequences fs_batch at a time, right-padded to
        the longest (pad id 0, outside the mask); the sums then run over the flattened real-and-pad positions, 512
        positions per logit block."""
        acc = None
        for b0 in range(0, len(probe), self.fs_batch):
            part = probe[b0:b0 + self.fs_batch]
            T = max(ids.shape[0] for ids, _ in part)
            ids_b = torch.zeros(len(part), T, dtype=part[0][0].dtype, device=part[0][0].device)
            mask_b = torch.zeros(len(part), T, dtype=torch.bool, device=ids_b.device)
            y_b = torch.zeros_like(ids_b)
            for i, (ids, mask) in enumerate(part):
                ids_b[i, :ids.shape[0]] = ids
                mask_b[i, :ids.shape[0]] = mask
                y_b[i, :ids.shape[0]] = torch.cat([ids[1:], ids[:1]])
            if T not in self.rope:
                self.rope[T] = exact_fs.rope_tables(self.probe, T, ids_b.device)
            with self.timed('fs_two_stream'):
                h0, dh = exact_fs.two_stream_batch(self.P, W, upd, ids_b, *self.rope[T], 'stable', len(EXACT_UPDATES), dnorm)
            with self.timed('fs_sums'):
                h0, dh = h0.flatten(0, 1), dh.flatten(1, 2)
                y, mask = y_b.flatten(), mask_b.flatten()
                for t0 in range(0, h0.shape[0], 512):
                    sl = slice(t0, t0 + 512)
                    S = seq_fs_sums(h0[sl] @ self.E.T, dh[:, sl] @ self.E.T, dh[:, sl], y[sl], mask[sl], 128)
                    acc = S if acc is None else {k: acc[k] + S[k] for k in S}
        return acc

    def flush(self):
        """Copy the buffered steps to the CPU once; write monitor_global.csv rows, the tracked layers' metrics.csv rows,
        profiles, and (every chunk_every steps) a monitor_layers chunk."""
        with record_function("monitor/flush"):
            n = len(self.rows)
            # buffer rows by step, (step − 1) % flush_every: a run resumed mid-block starts past row 0
            idx = torch.tensor([(r['step'] - 1) % self.flush_every for r in self.rows], device=self.device)
            layer_vals = self.layer_buf[idx].cpu()
            glob = self.global_buf[idx].cpu()
            self.layer_buf.fill_(float('nan'))
            self.global_buf.fill_(float('nan'))
            for i, r in enumerate(self.rows):
                self.global_writer.writerow([r['step'], r['lora_loss'], r['lr'], r['grad_norm']] + glob[i].tolist())
                # metrics_writer None (callers without Type 1's 3-layer metrics.csv): no legacy rows, no norm_sums
                for key, (gi, l) in (self.tracked.items() if self.metrics_writer is not None else ()):
                    v = dict(zip(self.metric_names, layer_vals[i, self.groups[gi]['offset'] + l].tolist()))
                    row = {
                        'step': r['step'], 'layer': key, 'lora_loss': r['lora_loss'], 'fft_loss': r['lora_loss'],
                        'lr': r['lr'], 'grad_norm': r['grad_norm'],
                        'cosine': v['cos_sgd'], 'norm_ratio': v['norm_ratio_sgd'], 'mse': v['mse_sgd'],
                        'norm_lora': v['norm_lora'], 'norm_fft': v['norm_sgd'],
                        'lora_effective_rank': v['lora_effective_rank'], 'fft_effective_rank': v['sgd_effective_rank'],
                        'lora_stable_rank': v['lora_stable_rank'], 'fft_stable_rank': v['sgd_stable_rank'],
                        'rank_bound_2r': self.rank_bound,
                        **{c: v[f'sgd_{c}'] for c in self.capture_cols},
                        'lora_row_pr': v['lora_row_pr'], 'lora_col_pr': v['lora_col_pr'],
                        'fft_row_pr': v['sgd_row_pr'], 'fft_col_pr': v['sgd_col_pr'],
                        'lora_row_otsu': int(v['lora_row_otsu']), 'lora_col_otsu': int(v['lora_col_otsu']),
                        'fft_row_otsu': int(v['sgd_row_otsu']), 'fft_col_otsu': int(v['sgd_col_otsu']),
                        'sh_cosine': v['cos_sh'], 'sh_norm_ratio': v['norm_ratio_sh'], 'sh_norm_fft': v['norm_sh'],
                        **{f'sh_{c}': v[f'sh_{c}'] for c in self.capture_cols},
                        'batch_n_chars': r['batch_n_chars'],
                        'batch_text': r['batch_text'] if key == self.batch_text_layer else self.batch_text_dup,
                    }
                    self.metrics_writer.writerow(row)
                    self.norm_sums[key]['n'] += 1
                    self.norm_sums[key]['lora'] += v['norm_lora']
                    self.norm_sums[key]['fft'] += v['norm_sgd']
            for key, entries in self.prof_buf.items():
                for step_num, prof in entries:
                    self.profiles[key]['step'].append(step_num)
                    for k, vec in prof.items():
                        self.profiles[key][k].append(vec.cpu())
                self.prof_buf[key] = []
            self.global_file.flush()
            self.chunk_steps += [r['step'] for r in self.rows]
            self.chunk_vals.append(layer_vals)
            last_step = self.rows[-1]['step']
            if last_step % self.chunk_every == 0 or last_step == self.num_steps:
                torch.save({'steps': torch.tensor(self.chunk_steps), 'values': torch.cat(self.chunk_vals),
                            'metric_names': self.metric_names, 'layer_names': self.layer_names},
                           self.output_dir / "monitor_layers" / f"chunk_{last_step:05d}.pt")
                self.chunk_steps, self.chunk_vals = [], []
            now = time.perf_counter()
            print(f"monitor: steps {self.rows[0]['step']}-{last_step}: {(now - self.t_flush) / n:.3f} s/step"
                  + ("".join(f"  {k} {v / n:.4f}" for k, v in self.sections.items()) if self.v2 else ""))
            self.sections = {}
            self.t_flush = now
            self.rows = []

    def finish(self):
        assert not self.rows, f"{len(self.rows)} buffered steps were never flushed"
        self.global_file.close()
        if self.v2:
            self.val_file.close()
        self.remove_hooks()
