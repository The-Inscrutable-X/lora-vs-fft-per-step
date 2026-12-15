"""Exact function-space evaluation of a weight update (Dec 11);
update_monitor.py uses two_stream, small_params and rope_tables (--fs_mode two_stream). Dec 13 (--train_norms): rms2,
two_stream and two_stream_batch take dnorm, per-update changes of the RMSNorm weights (None: the norms do not change).
Dec 13: Llama architecture too (SmolLM2, Llama 3.2). small_params sets P['qk_norm'] from config.model_type ("qwen3": q_norm
and k_norm RMSNorms on the per-head queries and keys; "llama": none); forward and the two-stream functions branch on it.

Exact (non-linearized) function-space change of one weight update for Qwen3 or Llama (all-linear adapted), standalone.

- forward():      plain functional Qwen3 / Llama forward in the dtype of the given tensors (float64 throughout when given
                  float64: unlike HF 4.57's Qwen3 and Llama, whose RMSNorm and eager softmax cast to float32).
- two_stream():   difference propagation. Runs the base activations a and the exact differences d_u = act(W+Δ_u) − act(W)
                  for several updates u together, never forming W+Δ_u and never subtracting two large outputs.
                  Linear: y_d = W d + Δ_u (a + d). Nonlinear pieces use cancellation-free algebraic forms (ew='stable') or
                  f(a+d) − f(a) evaluated in float64 (ew='f64').
- exact_stats():  exact per-token KL(p_t || p_u), exact loss change, Fisher covariances, from z and exact dz, in float64 with
                  cancellation-free forms.
Updates: per linear weight name, a list (one entry per update) of ('dense', D) or ('fact', U, V) with Δ = U Vᵀ.
"""
import torch

LINEAR = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def linear_names(n_layers):
    out = []
    for i in range(n_layers):
        out += [f"layers.{i}.self_attn.{m}.weight" for m in LINEAR[:4]]
        out += [f"layers.{i}.mlp.{m}.weight" for m in LINEAR[4:]]
    return out


def small_params(hf_model, dtype):
    """Embedding (tied lm_head), norm weights, config numbers. hf_model: Qwen3ForCausalLM or LlamaForCausalLM, chosen by
    config.model_type: P['qk_norm'] is True for Qwen3 (q_norm / k_norm per layer, in P's layers as 'qn' / 'kn'), False for
    Llama (no such norms). Rotary scaling (Llama 3's rope_scaling) lives in the model's rotary_emb, which rope_tables uses."""
    m = hf_model.model
    cfg = hf_model.config
    assert cfg.model_type in ("qwen3", "llama"), f"exact_fs is written for Qwen3 and Llama, not {cfg.model_type}"
    qk_norm = cfg.model_type == "qwen3"
    assert cfg.tie_word_embeddings and not cfg.attention_bias and cfg.hidden_act == "silu"
    if not qk_norm:
        assert not cfg.mlp_bias and cfg.pretraining_tp == 1
    P = {'embed': m.embed_tokens.weight.detach().to(dtype), 'norm': m.norm.weight.detach().to(dtype), 'layers': [],
         'nh': cfg.num_attention_heads, 'nkv': cfg.num_key_value_heads, 'hd': cfg.head_dim, 'eps': cfg.rms_norm_eps,
         'qk_norm': qk_norm}
    assert torch.equal(hf_model.lm_head.weight, m.embed_tokens.weight)
    for L in m.layers:
        norms = [('ln1', L.input_layernorm), ('ln2', L.post_attention_layernorm)]
        if qk_norm:
            assert L.self_attn.sliding_window is None
            norms += [('qn', L.self_attn.q_norm), ('kn', L.self_attn.k_norm)]
        else:
            assert not hasattr(L.self_attn, 'q_norm') and not hasattr(L.self_attn, 'k_norm')
        P['layers'].append({k: v.weight.detach().to(dtype) for k, v in norms})
    return P


def rope_tables(hf_model, T, device):
    """cos/sin exactly as HF computes them (float32); a constant shared by every forward, so its rounding is harmless."""
    x = torch.zeros(1, T, 1, device=device, dtype=torch.float32)
    cos, sin = hf_model.model.rotary_emb(x, torch.arange(T, device=device)[None])
    return cos[0], sin[0]


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), -1)


def rope(x, cos, sin):
    """x (..., T, heads, hd); cos/sin (T, hd)."""
    return x * cos[:, None, :] + rotate_half(x) * sin[:, None, :]


def rms(x, w, eps):
    return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))


def forward(P, W, ids, cos, sin):
    """Final hidden state (after the final norm), (T, H), for one sequence ids (T,). W: name -> weight."""
    T = ids.shape[0]
    nh, nkv, hd, eps = P['nh'], P['nkv'], P['hd'], P['eps']
    dt = P['embed'].dtype
    cos, sin = cos.to(dt), sin.to(dt)
    causal = torch.ones(T, T, dtype=torch.bool, device=ids.device).tril()
    x = P['embed'][ids]
    for i, Lp in enumerate(P['layers']):
        pre = f"layers.{i}."
        h = rms(x, Lp['ln1'], eps)
        q = (h @ W[pre + 'self_attn.q_proj.weight'].T).view(T, nh, hd)
        k = (h @ W[pre + 'self_attn.k_proj.weight'].T).view(T, nkv, hd)
        if P['qk_norm']:
            q, k = rms(q, Lp['qn'], eps), rms(k, Lp['kn'], eps)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        v = (h @ W[pre + 'self_attn.v_proj.weight'].T).view(T, nkv, hd)
        q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        k, v = k.repeat_interleave(nh // nkv, 0), v.repeat_interleave(nh // nkv, 0)
        S = (q @ k.transpose(1, 2)) * hd ** -0.5
        Pm = torch.softmax(S.masked_fill(~causal, float('-inf')), -1)
        o = (Pm @ v).transpose(0, 1).reshape(T, nh * hd)
        x = x + o @ W[pre + 'self_attn.o_proj.weight'].T
        h = rms(x, Lp['ln2'], eps)
        g = h @ W[pre + 'mlp.gate_proj.weight'].T
        u = h @ W[pre + 'mlp.up_proj.weight'].T
        x = x + (torch.nn.functional.silu(g) * u) @ W[pre + 'mlp.down_proj.weight'].T
    return rms(x, P['norm'], eps)


# ---------------------------------------------------------------- two-stream (difference propagation)

def apply_delta(op, x):
    """Δ x for one update, x (T, in)."""
    if op[0] == 'dense':
        return x @ op[1].to(x.dtype).T
    assert op[0] == 'fact', op[0]
    return (x @ op[2].to(x.dtype)) @ op[1].to(x.dtype).T


def lin2(W, ops, a, d):
    """a (T, in), d (n, T, in) -> base output (T, out), exact output differences (n, T, out)."""
    n, T, n_in = d.shape
    y = torch.cat([a[None], d]).reshape(-1, n_in) @ W.T
    y = y.view(n + 1, T, -1)
    ad = a[None] + d
    return y[0], y[1:] + torch.stack([apply_delta(ops[u], ad[u]) for u in range(n)])


def rms2(a, d, w, eps, ew, dw):
    """dw: None, or (n, dim) changes of the weight w, one per update (stream u is normalized with w + dw[u]). The exact
    difference is then w·(n(a+d) − n(a)) + dw·n(a+d), with n(x) = x / rms(x)."""
    ya = rms(a, w, eps)
    dwb = None if dw is None else dw.view(dw.shape[0], *[1] * (d.dim() - 2), dw.shape[-1])
    if ew == 'f64':
        a64, d64 = a.double(), d.double()
        w_new = w.double() if dw is None else w.double() + dwb.double()
        return ya, (rms(a64 + d64, w_new, eps) - rms(a64, w.double(), eps)).to(a.dtype)
    ms = a.pow(2).mean(-1, keepdim=True) + eps
    r = ms.sqrt()
    s = (d * (2 * a + d)).mean(-1, keepdim=True)      # r'^2 - r^2
    r2 = (ms + s).sqrt()                                # r'
    inv_diff = -s / (r * r2 * (r + r2))                 # 1/r' - 1/r
    if dw is None:
        return ya, w * (d / r2 + a * inv_diff)
    return ya, w * (d / r2 + a * inv_diff) + dwb * ((a + d) / r2)


def softmax2(S, dS, causal, ew):
    """S (h, T, T) base scores; dS (n, h, T, T) exact score differences. Returns P, dP."""
    P = torch.softmax(S.masked_fill(~causal, float('-inf')), -1)
    if ew == 'f64':
        S64 = S.double().masked_fill(~causal, float('-inf'))
        dS64 = dS.double().masked_fill(~causal, 0.0)
        return P, (torch.softmax(S64 + dS64, -1) - torch.softmax(S64, -1)).to(S.dtype)
    dSm = dS.masked_fill(~causal, 0.0)
    e = torch.expm1(dSm.clamp(max=80.0))
    m = (P * e).sum(-1, keepdim=True)
    dP = P * (e - m) / (1 + m)
    # A score change above 80 would overflow expm1 in float32 (inf - inf); such rows (a change this large has no
    # cancellation to avoid) take the plain difference. Other rows are unchanged.
    big = (dSm > 80.0).any(-1, keepdim=True)
    # When nearly all of a row's attention moves to keys whose scores drop, 1 + m = Σ P e^dS cancels: m near −1 is held
    # to ~6e-8, so 1 + m loses relative accuracy and at 3e-8 becomes 0 (0/0; Phase B bs64 val probe, Dec 12). Below 1e-2
    # the row changes by order one, so the plain difference has no cancellation either.
    big = big | (1 + m < 1e-2)
    if big.any():
        dP = torch.where(big, torch.softmax((S + dSm).masked_fill(~causal, float('-inf')), -1) - P, dP)
    return P, dP


def silu_mul2(g, dg, u, du, ew):
    """act = silu(g) u; returns base act and exact difference."""
    sa = torch.nn.functional.silu(g)
    if ew == 'f64':
        g64, dg64 = g.double(), dg.double()
        ds = (torch.nn.functional.silu(g64 + dg64) - torch.nn.functional.silu(g64)).to(g.dtype)
    else:
        sgp = torch.sigmoid(g + dg)
        dsig = -torch.expm1(-dg.clamp(min=-80.0)) * torch.sigmoid(-g) * sgp   # σ(g+dg) − σ(g)
        # dg < −80 would overflow expm1(−dg) in float32 (inf · 0 = NaN; a full-weight AdamW shadow step on a
        # massive-activation gate channel reached dg = −89.8, SFT test, Dec 11): there the equal form
        # (e^dg − 1) σ(g) σ(−(g+dg)), whose expm1 argument is negative. Other elements are unchanged.
        dsig = torch.where(dg < -80.0, torch.expm1(dg) * torch.sigmoid(g) * torch.sigmoid(-(g + dg)), dsig)
        ds = dg * sgp + g * dsig
    return sa * u, ds * (u + du) + sa * du


def two_stream(P, W, upd, ids, cos, sin, ew, n, dnorm):
    """Base final hidden state (T, H) and exact differences (n, T, H) for the n updates in upd. dnorm: None, or the norm
    weight changes of the n updates, shaped like P's norms with a leading n ({'norm': (n, H), 'layers': [{'ln1': ...}]})."""
    T = ids.shape[0]
    nh, nkv, hd, eps = P['nh'], P['nkv'], P['hd'], P['eps']
    dt = P['embed'].dtype
    cos, sin = cos.to(dt), sin.to(dt)
    causal = torch.ones(T, T, dtype=torch.bool, device=ids.device).tril()
    xa = P['embed'][ids]
    xd = torch.zeros(n, *xa.shape, dtype=dt, device=xa.device)
    rep = nh // nkv
    for i, Lp in enumerate(P['layers']):
        dL = {k: None for k in Lp} if dnorm is None else dnorm['layers'][i]
        pre = f"layers.{i}."
        nm = {k: pre + k + '.weight' for k in ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj',
                                               'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')}
        ha, hd_ = rms2(xa, xd, Lp['ln1'], eps, ew, dL['ln1'])
        qa, qd = lin2(W[nm['self_attn.q_proj']], upd[nm['self_attn.q_proj']], ha, hd_)
        ka, kd = lin2(W[nm['self_attn.k_proj']], upd[nm['self_attn.k_proj']], ha, hd_)
        va, vd = lin2(W[nm['self_attn.v_proj']], upd[nm['self_attn.v_proj']], ha, hd_)
        qa, qd, ka, kd = qa.view(T, nh, hd), qd.view(n, T, nh, hd), ka.view(T, nkv, hd), kd.view(n, T, nkv, hd)
        if P['qk_norm']:
            qa, qd = rms2(qa, qd, Lp['qn'], eps, ew, dL['qn'])
            ka, kd = rms2(ka, kd, Lp['kn'], eps, ew, dL['kn'])
        qa, qd, ka, kd = rope(qa, cos, sin), rope(qd, cos, sin), rope(ka, cos, sin), rope(kd, cos, sin)
        va, vd = va.view(T, nkv, hd), vd.view(n, T, nkv, hd)
        qa, ka, va = qa.transpose(0, 1), ka.transpose(0, 1).repeat_interleave(rep, 0), va.transpose(0, 1).repeat_interleave(rep, 0)
        qd, kd, vd = qd.transpose(1, 2), kd.transpose(1, 2).repeat_interleave(rep, 1), vd.transpose(1, 2).repeat_interleave(rep, 1)
        scale = hd ** -0.5
        S = (qa @ ka.transpose(1, 2)) * scale
        dS = (qd @ (ka + kd).transpose(-1, -2) + qa @ kd.transpose(-1, -2)) * scale
        Pa, dP = softmax2(S, dS, causal, ew)
        oa = (Pa @ va).transpose(0, 1).reshape(T, nh * hd)
        od = (dP @ (va + vd) + Pa @ vd).transpose(1, 2).reshape(n, T, nh * hd)
        ya, yd = lin2(W[nm['self_attn.o_proj']], upd[nm['self_attn.o_proj']], oa, od)
        xa, xd = xa + ya, xd + yd
        ha, hd_ = rms2(xa, xd, Lp['ln2'], eps, ew, dL['ln2'])
        ga, gd = lin2(W[nm['mlp.gate_proj']], upd[nm['mlp.gate_proj']], ha, hd_)
        ua, ud = lin2(W[nm['mlp.up_proj']], upd[nm['mlp.up_proj']], ha, hd_)
        aa, ad = silu_mul2(ga, gd, ua, ud, ew)
        ya, yd = lin2(W[nm['mlp.down_proj']], upd[nm['mlp.down_proj']], aa, ad)
        xa, xd = xa + ya, xd + yd
    return rms2(xa, xd, P['norm'], eps, ew, None if dnorm is None else dnorm['norm'])


def lin2b(W, ops, a, d):
    """lin2 with leading batch dims: a (..., in), d (n, ..., in) -> (..., out), (n, ..., out)."""
    n, n_in = d.shape[0], a.shape[-1]
    y = torch.cat([a[None], d]).reshape(-1, n_in) @ W.T
    y = y.view(n + 1, *a.shape[:-1], -1)
    ad = a[None] + d
    return y[0], y[1:] + torch.stack([apply_delta(ops[u], ad[u]) for u in range(n)])


def two_stream_batch(P, W, upd, ids, cos, sin, ew, n, dnorm):
    """two_stream on a batch of equal-length (right-padded) sequences ids (B, T): base final hidden states (B, T, H) and
    exact differences (n, B, T, H). Attention is causal, so right padding leaves the real positions unchanged. dnorm: as in
    two_stream."""
    B, T = ids.shape
    nh, nkv, hd, eps = P['nh'], P['nkv'], P['hd'], P['eps']
    dt = P['embed'].dtype
    cos, sin = cos.to(dt), sin.to(dt)
    causal = torch.ones(T, T, dtype=torch.bool, device=ids.device).tril()
    xa = P['embed'][ids]
    xd = torch.zeros(n, *xa.shape, dtype=dt, device=xa.device)
    rep = nh // nkv
    for i, Lp in enumerate(P['layers']):
        dL = {k: None for k in Lp} if dnorm is None else dnorm['layers'][i]
        pre = f"layers.{i}."
        nm = {k: pre + k + '.weight' for k in ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj',
                                               'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')}
        ha, hd_ = rms2(xa, xd, Lp['ln1'], eps, ew, dL['ln1'])
        qa, qd = lin2b(W[nm['self_attn.q_proj']], upd[nm['self_attn.q_proj']], ha, hd_)
        ka, kd = lin2b(W[nm['self_attn.k_proj']], upd[nm['self_attn.k_proj']], ha, hd_)
        va, vd = lin2b(W[nm['self_attn.v_proj']], upd[nm['self_attn.v_proj']], ha, hd_)
        qa, qd = qa.view(B, T, nh, hd), qd.view(n, B, T, nh, hd)
        ka, kd = ka.view(B, T, nkv, hd), kd.view(n, B, T, nkv, hd)
        if P['qk_norm']:
            qa, qd = rms2(qa, qd, Lp['qn'], eps, ew, dL['qn'])
            ka, kd = rms2(ka, kd, Lp['kn'], eps, ew, dL['kn'])
        qa, qd, ka, kd = rope(qa, cos, sin), rope(qd, cos, sin), rope(ka, cos, sin), rope(kd, cos, sin)
        va, vd = va.view(B, T, nkv, hd), vd.view(n, B, T, nkv, hd)
        qa, ka, va = qa.transpose(1, 2), ka.transpose(1, 2).repeat_interleave(rep, 1), va.transpose(1, 2).repeat_interleave(rep, 1)
        qd, kd, vd = qd.transpose(2, 3), kd.transpose(2, 3).repeat_interleave(rep, 2), vd.transpose(2, 3).repeat_interleave(rep, 2)
        scale = hd ** -0.5
        S = (qa @ ka.transpose(-1, -2)) * scale
        dS = (qd @ (ka + kd).transpose(-1, -2) + qa @ kd.transpose(-1, -2)) * scale
        Pa, dP = softmax2(S, dS, causal, ew)
        oa = (Pa @ va).transpose(1, 2).reshape(B, T, nh * hd)
        od = (dP @ (va + vd) + Pa @ vd).transpose(2, 3).reshape(n, B, T, nh * hd)
        ya, yd = lin2b(W[nm['self_attn.o_proj']], upd[nm['self_attn.o_proj']], oa, od)
        xa, xd = xa + ya, xd + yd
        ha, hd_ = rms2(xa, xd, Lp['ln2'], eps, ew, dL['ln2'])
        ga, gd = lin2b(W[nm['mlp.gate_proj']], upd[nm['mlp.gate_proj']], ha, hd_)
        ua, ud = lin2b(W[nm['mlp.up_proj']], upd[nm['mlp.up_proj']], ha, hd_)
        aa, ad = silu_mul2(ga, gd, ua, ud, ew)
        ya, yd = lin2b(W[nm['mlp.down_proj']], upd[nm['mlp.down_proj']], aa, ad)
        xa, xd = xa + ya, xd + yd
    return rms2(xa, xd, P['norm'], eps, ew, None if dnorm is None else dnorm['norm'])


# ---------------------------------------------------------------- exact statistics

def phi(w):
    """e^w − 1 − w without cancellation (float64)."""
    small = w.abs() < 1e-3
    ws = torch.where(small, w, torch.zeros_like(w))
    series = ws * ws * (0.5 + ws * (1 / 6 + ws * (1 / 24 + ws * (1 / 120 + ws / 720))))
    return torch.where(small, series, torch.expm1(w) - w)


def centered(p, dz):
    """w = dz − E_p[dz], c = E_p[dz] (float64)."""
    c = (p * dz).sum(-1, keepdim=True)
    return dz - c, c[..., 0]


def exact_stats(z, dz, ids, pairs):
    """z (T, V) logits at W_t; dz (n, T, V) exact logit changes; ids (T,). pairs: list of (u, v) for exact
    KL(p_v || p_u) between the two updated models. Returns per-token tensors (float64):
      kl (n, T) = KL(p_t || p_u); dL (n, T-1) = loss change at each position with a next token;
      C (n, n, T) Fisher covariances Cov_p(dz_u, dz_v); kl2 (n, T) = ½ Var_p(dz_u) (the second-order value);
      dL_lin (n, T-1) = (p − e_y)·dz_u; kl_pair {(u, v): (T,)}."""
    logp = torch.log_softmax(z.double(), -1)
    p = logp.exp()
    n, T = dz.shape[0], dz.shape[1]
    y = ids[1:]
    pos = torch.arange(T - 1, device=ids.device)
    ws, kl, dL, dL_lin = [], [], [], []
    for u in range(n):
        d = dz[u].double()
        w, c = centered(p, d)
        k = torch.log1p((p * phi(w)).sum(-1))
        dy = d[pos, y]
        kl.append(k)
        dL.append(c[:-1] - dy + k[:-1])
        dL_lin.append(c[:-1] - dy)
        ws.append(w)
    C = torch.zeros(n, n, T, dtype=torch.float64, device=z.device)
    for u in range(n):
        for v in range(u, n):
            C[u, v] = C[v, u] = (p * ws[u] * ws[v]).sum(-1)
    kl_pair = {}
    for (u, v) in pairs:
        pv = torch.softmax(z.double() + dz[v].double(), -1)
        w, _ = centered(pv, dz[u].double() - dz[v].double())
        kl_pair[(u, v)] = torch.log1p((pv * phi(w)).sum(-1))
    return {'kl': torch.stack(kl), 'dL': torch.stack(dL), 'C': C, 'kl2': 0.5 * torch.diagonal(C, 0, 0, 1).T,
            'dL_lin': torch.stack(dL_lin), 'kl_pair': kl_pair}


def naive_stats(z, z_new, ids):
    """KL(p_t || p_u) and loss change straight from two float64 logit tensors (log_softmax difference), as a
    cross-check of exact_stats' algebra when the change is large."""
    lp0 = torch.log_softmax(z.double(), -1)
    lp1 = torch.log_softmax(z_new.double(), -1)
    kl = (lp0.exp() * (lp0 - lp1)).sum(-1)
    y = ids[1:]
    pos = torch.arange(ids.shape[0] - 1, device=ids.device)
    return kl, -(lp1[pos, y] - lp0[pos, y])
