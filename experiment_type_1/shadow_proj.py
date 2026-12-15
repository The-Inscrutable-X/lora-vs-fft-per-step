"""LoRA trained by projecting full fine-tuning's optimizer step onto its factors every step. Runs inside a monitor v2 run, which already holds, per adapted matrix,
full fine-tuning's step at LoRA's weights W_0 + s·BA, Δ = Δ_sh (the all-layer fp32 shadow optimizer, its own Adam / Muon state,
fed the gradient at LoRA's weights, at the shadow lr), and the Gram H = XᵀX of the layer's input on the trained batch
(pad rows masked). The LoRA optimizer's step is not taken; instead, per matrix, with T = Δ / s,

  weight  dB = T Aᵀ (A Aᵀ)⁻¹,          dA = B⁺ (T − dB A)
  output  dB = T H Aᵀ (A H Aᵀ + λI)⁻¹,  dA = B⁺ (T − dB A),   λ = damping · tr(A H Aᵀ) / r

and A += dA, B += dB. The tangent part s(dB A + B dA) is the least-squares projection of Δ onto LoRA's tangent space at s·BA:
weight: in the Frobenius norm, P_B Δ + Δ P_A − P_B Δ P_A; output: in ‖(·) Xᵀ‖, i.e. the layer-output error on the trained
batch. Both are exact joint minimisers over (dA, dB), not just two stages: the right-side projector Q = H Aᵀ (A H Aᵀ)⁻¹ A
(weight: H = I) and the left-side P_B are self-adjoint idempotents in ⟨X, Y⟩ = tr(X H Yᵀ) and commute (one multiplies on the
right, the other on the left), so P_B + Q − P_B Q is the orthogonal projection onto {dB A} + {B dA}. B = 0 (init): B⁺ = 0,
so the step is dB only. The applied change is s(B'A' − BA) = tangent + s·dB·dA (second order, logged).
Error feedback (error_feedback True): a per-matrix residual E (fp32, weight shape, zero at start, no
decay, in weight space for both spaces) is added to the target, T = Δ_sh + E, the same least squares fits T, and after the
update E ← T − s(B'A' − BA) (second-order term included): what LoRA has not absorbed yet. Then Σ_t Δ_sh = s·BA + E exactly
(B = 0 at the start), so the cumulative capture needs no extra buffer. E is saved in checkpoints (state_dict).
Logged per step (shadow_proj.csv), over all adapted matrices; "target" = T (Δ_sh without error feedback):
  cap_{w,out}_{tan,full}  1 − ‖R‖² / ‖T‖² with R = (tangent part or applied change) − T, in the Frobenius norm (w) and in
                          the H norm tr(R H Rᵀ) (out): the fraction of the target captured (weight variant, tangent, w: the
                          projection's ‖P_T T‖² / ‖T‖²)
  cap_{w,out}_full_sh     the same for the applied change against Δ_sh (= cap_*_full without error feedback)
  so_rel_{w,out}          ‖s dB dA‖ / ‖tangent part‖ in each norm
  cap_out_tan_lmed, cap_w_tan_lmed, cap_out_tan_lmin  per-matrix median / minimum of the per-matrix captured fractions
  dA_rel_max              max over matrices of ‖dA‖ / ‖A‖
  error feedback only:    e_norm ‖E‖ (after the update), e_rel ‖E‖ / ‖Δ_sh‖, t_rel ‖T‖ / ‖Δ_sh‖, cum_ratio ‖s·BA‖ / ‖Σ Δ_sh‖,
                          cum_cos cos(s·BA, Σ Δ_sh) (Frobenius, all matrices concatenated); per matrix ‖E‖ and ‖Δ_sh‖ every
                          step in shadow_proj_layers.pt
Dense products in float32 with TF32 off (the monitor's no_tf32), sums accumulated in float64; the r × r solves and B⁺ in
float64. default LoRA only."""
import csv

import torch


def project(A, B, s, D, H, space, damping):
    """(dA, dB) for factors A (L, r, in), B (L, out, r), scale s, target step D (L, out, in), Gram H (L, in, in) or None
    (weight space). Dense products in the inputs' dtype (float32 in training, float64 in the unit test); the r × r solve
    and B⁺ in float64. Returns float64."""
    A64, B64 = A.double(), B.double()
    T = D / s
    if space == 'weight':
        TAt = (T @ A.transpose(1, 2)).double()                            # (L, out, r)
        M = A64 @ A64.transpose(1, 2)                                     # (L, r, r)
    else:
        assert space == 'output', space
        HAt = H @ A.transpose(1, 2)                                       # (L, in, r)
        TAt = (T @ HAt).double()
        M = A64 @ HAt.double()
        r = M.shape[-1]
        lam = damping * torch.diagonal(M, dim1=1, dim2=2).sum(-1) / r
        M = M + lam[:, None, None] * torch.eye(r, dtype=M.dtype, device=M.device)
    dB = torch.linalg.solve(M, TAt.transpose(1, 2)).transpose(1, 2)       # T H Aᵀ M⁻¹ (M symmetric)
    Bp = torch.linalg.pinv(B64)                                           # (L, r, out); B = 0 -> 0
    dA = (Bp.to(T.dtype) @ T).double() - (Bp @ dB) @ A64                  # B⁺ (T − dB A), never forming the residual
    return dA, dB


def capture_sums(A, B, dA, dB, s, T, D, H):
    """Per-matrix sums (shape (L,), float64 accumulation) for the logged fractions, against the fit target T and against Δ_sh
    = D: squares of T, D, the tangent and applied-change residuals, the tangent part and the second-order term, in the
    Frobenius (_w) and H (_out) norms. Also returns T − applied change (the error-feedback residual). Dense products in D's
    dtype."""
    dt = D.dtype
    dA_, dB_ = dA.to(dt), dB.to(dt)
    tan = s * (dB_ @ A + B @ dA_)                                         # (L, out, in)
    so = s * (dB_ @ dA_)
    Rt = tan - T
    Rf = Rt + so                                                          # applied change − T
    RfD = Rf + (T - D) if T is not D else Rf                              # applied change − Δ_sh
    sq = lambda X: (X * X).sum((1, 2), dtype=torch.float64)
    hq = lambda X: ((X @ H) * X).sum((1, 2), dtype=torch.float64)
    out = {'T_w': sq(T), 'T_out': hq(T), 'D_w': sq(D), 'D_out': hq(D), 'Rt_w': sq(Rt), 'Rt_out': hq(Rt),
           'Rf_w': sq(Rf), 'Rf_out': hq(Rf), 'RfD_w': sq(RfD), 'RfD_out': hq(RfD),
           'tan_w': sq(tan), 'tan_out': hq(tan), 'so_w': sq(so), 'so_out': hq(so),
           'dA_rel': dA.norm(dim=(1, 2)) / A.double().norm(dim=(1, 2))}
    return out, -Rf


class ShadowProjector:
    COLS = ['step', 'cap_w_tan', 'cap_out_tan', 'cap_w_full', 'cap_out_full', 'cap_w_full_sh', 'cap_out_full_sh',
            'so_rel_w', 'so_rel_out', 'cap_w_tan_lmed', 'cap_out_tan_lmed', 'cap_out_tan_lmin', 'dA_rel_max']
    EF_COLS = ['e_norm', 'e_rel', 't_rel', 'cum_ratio', 'cum_cos']

    def __init__(self, monitor, space, damping, error_feedback, output_dir):
        assert space in ('weight', 'output'), space
        assert monitor.v2, "--lora_update shadow_proj needs monitor v2"
        assert monitor.adapter_names == ['default'] and not monitor.colscale, "--lora_update shadow_proj: default LoRA only"
        assert not monitor.norm_slots, "--lora_update shadow_proj: not with --train_norms"
        assert damping >= 0
        self.mon, self.space, self.damping, self.ef = monitor, space, damping, error_feedback
        self.cols = self.COLS + (self.EF_COLS if error_feedback else [])
        self.E = [torch.zeros_like(g['S']) for g in monitor.groups] if error_feedback else None
        self.layer_steps, self.layer_e, self.layer_d = [], [], []
        self.output_dir = output_dir
        self.file = open(output_dir / "shadow_proj.csv", "w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(self.cols)

    def state_dict(self):
        """Error feedback: the residuals E (what a resumed run needs); otherwise nothing."""
        return {'E': [e.cpu() for e in self.E]} if self.ef else {}

    def load_state_dict(self, state):
        assert ('E' in state) == self.ef, "checkpoint and run differ in --proj_error_feedback"
        if self.ef:
            for e, x in zip(self.E, state['E'], strict=True):
                e.copy_(x)

    @torch.no_grad()
    def step(self, step_num):
        """Called where the LoRA optimizer's step would be: after monitor.before_step (shadow step g['S'] and the batch's
        Gram g['K'] ready, pre-update factors in monitor.cur). Writes A + dA, B + dB into the adapter."""
        tot = {}
        per = {'cap_w_tan': [], 'cap_out_tan': [], 'dA_rel': [], 'e': [], 'd': []}
        cum = {'aa': 0.0, 'ab': 0.0, 'bb': 0.0}
        with self.mon.no_tf32():
            for gi, (g, c) in enumerate(zip(self.mon.groups, self.mon.cur)):
                p = c['pre']['default']
                A, B, s, D, H = p['A'], p['B'], p['s'], g['S'], g['K']
                assert A.dtype == B.dtype == D.dtype == H.dtype == torch.float32, (A.dtype, B.dtype, D.dtype, H.dtype)
                T = D + self.E[gi] if self.ef else D
                dA, dB = project(A, B, s, T, H if self.space == 'output' else None, self.space, self.damping)
                assert torch.isfinite(dA).all() and torch.isfinite(dB).all(), f"step {step_num}: non-finite projection"
                cs, resid = capture_sums(A, B, dA, dB, s, T, D, H)
                for k, v in cs.items():
                    if k != 'dA_rel':
                        tot[k] = tot.get(k, 0.0) + v.sum().item()
                per['cap_w_tan'].append(1 - cs['Rt_w'] / cs['T_w'])
                per['cap_out_tan'].append(1 - cs['Rt_out'] / cs['T_out'])
                per['dA_rel'].append(cs['dA_rel'])
                for l, m in enumerate(g['modules']):
                    m.lora_A['default'].weight.add_(dA[l].float())
                    m.lora_B['default'].weight.add_(dB[l].float())
                if self.ef:
                    self.E[gi].copy_(resid)
                    # Σ_t Δ_sh = s·BA + E (B = 0 at the start); s·BA from the factors just written
                    sBA = s * torch.stack([m.lora_B['default'].weight @ m.lora_A['default'].weight for m in g['modules']])
                    tot_ = sBA + self.E[gi]
                    cum['aa'] += (sBA * sBA).sum(dtype=torch.float64).item()
                    cum['ab'] += (sBA * tot_).sum(dtype=torch.float64).item()
                    cum['bb'] += (tot_ * tot_).sum(dtype=torch.float64).item()
                    per['e'].append(self.E[gi].norm(dim=(1, 2)).cpu())
                    per['d'].append(D.norm(dim=(1, 2)).cpu())
                    del sBA, tot_
                del resid
        cw, co, dr = (torch.cat(per[k]) for k in ('cap_w_tan', 'cap_out_tan', 'dA_rel'))
        row = [step_num, 1 - tot['Rt_w'] / tot['T_w'], 1 - tot['Rt_out'] / tot['T_out'],
               1 - tot['Rf_w'] / tot['T_w'], 1 - tot['Rf_out'] / tot['T_out'],
               1 - tot['RfD_w'] / tot['D_w'], 1 - tot['RfD_out'] / tot['D_out'],
               (tot['so_w'] / tot['tan_w']) ** 0.5, (tot['so_out'] / tot['tan_out']) ** 0.5,
               cw.median().item(), co.median().item(), co.min().item(), dr.max().item()]
        if self.ef:
            e2 = sum((e.double() ** 2).sum().item() for e in per['e'])
            row += [e2 ** 0.5, (e2 / tot['D_w']) ** 0.5, (tot['T_w'] / tot['D_w']) ** 0.5,
                    (cum['aa'] / cum['bb']) ** 0.5, cum['ab'] / (cum['aa'] * cum['bb']) ** 0.5]
            self.layer_steps.append(step_num)
            self.layer_e.append(torch.cat(per['e']))
            self.layer_d.append(torch.cat(per['d']))
        self.writer.writerow(row)
        if step_num <= 10 or step_num % 100 == 0:
            self.file.flush()
            print("shadow_proj " + "  ".join(f"{k} {v:.4g}" for k, v in zip(self.cols, row)), flush=True)
        if self.ef and step_num % 1000 == 0:
            self.save_layers()
        return dict(zip(self.cols, row))

    def save_layers(self):
        torch.save({'steps': torch.tensor(self.layer_steps), 'e_norm': torch.stack(self.layer_e),
                    'delta_sh_norm': torch.stack(self.layer_d),
                    'layer_names': [n for g in self.mon.groups for n in g['names']]},
                   self.output_dir / "shadow_proj_layers.pt")

    def finish(self):
        if self.ef:
            self.save_layers()
        self.file.close()
