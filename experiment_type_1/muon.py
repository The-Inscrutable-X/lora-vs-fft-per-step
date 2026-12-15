"""
Muon (MomentUm Orthogonalized by Newton-Schulz) for 2-D parameters, following Keller Jordan's
reference implementation (github.com/KellerJordan/Muon). torch 2.4 in this venv has no
torch.optim.Muon, so it lives here.

Per step, for each 2-D parameter p with gradient g:
    buf    = lerp(buf, g, 1 - momentum)                   (momentum buffer)
    update = lerp(g, buf, momentum)                       (Nesterov)
    O      = NewtonSchulz5(update) ≈ U Vᵀ                 (all singular values ≈ 1)
    p     -= lr_eff · O,   p *= (1 − lr · weight_decay)

lr_eff depends on `scale`:
    'keller'    lr · sqrt(max(1, rows/cols))      — reference recipe, lr ≈ 0.02
    'moonlight' lr · 0.2 · sqrt(max(rows, cols))  — Moonlight (Liu et al. 2025); matches AdamW's
                                                    update RMS, so AdamW learning rates carry over

A param group with "adamw": True holds 1-D parameters (e.g. the column / row scale vectors) and is
stepped with AdamW instead (betas (0.9, 0.999), eps 1e-8, bias-corrected, decoupled weight decay,
as torch.optim.AdamW), the usual Muon recipe for non-matrix parameters.
"""

import torch


def newton_schulz5(G, steps):
    """Approximate U Vᵀ of G (quintic Newton-Schulz, Keller Jordan's coefficients, bfloat16)."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr, momentum, ns_steps, scale, weight_decay):
        assert scale in ("keller", "moonlight"), f"unknown Muon scale {scale!r}"
        super().__init__(params, dict(lr=lr, momentum=momentum, ns_steps=ns_steps, scale=scale,
                                      weight_decay=weight_decay, adamw=False))
        for group in self.param_groups:
            for p in group["params"]:
                if group["adamw"]:
                    assert p.ndim == 1, f"Muon's AdamW groups take 1-D parameters, got shape {tuple(p.shape)}"
                else:
                    assert p.ndim == 2, f"Muon only handles 2-D parameters, got shape {tuple(p.shape)}"

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, momentum = group["lr"], group["momentum"]
            if group["adamw"]:
                beta1, beta2, eps = 0.9, 0.999, 1e-8
                for p in group["params"]:
                    assert p.grad is not None, f"parameter of shape {tuple(p.shape)} has no gradient"
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    state["exp_avg"].lerp_(p.grad, 1 - beta1)
                    state["exp_avg_sq"].mul_(beta2).addcmul_(p.grad, p.grad, value=1 - beta2)
                    m_hat = state["exp_avg"] / (1 - beta1 ** state["step"])
                    v_hat = state["exp_avg_sq"] / (1 - beta2 ** state["step"])
                    p.mul_(1 - lr * group["weight_decay"])
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
                continue
            for p in group["params"]:
                assert p.grad is not None, f"parameter of shape {tuple(p.shape)} has no gradient"
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p.grad)
                buf = state["momentum_buffer"]
                buf.lerp_(p.grad, 1 - momentum)
                update = p.grad.lerp(buf, momentum)
                O = newton_schulz5(update, group["ns_steps"]).to(p.dtype)
                rows, cols = p.shape
                if group["scale"] == "keller":
                    lr_eff = lr * max(1.0, rows / cols) ** 0.5
                elif group["scale"] == "moonlight":
                    lr_eff = lr * 0.2 * max(rows, cols) ** 0.5
                else:
                    raise ValueError(group["scale"])
                p.mul_(1 - lr * group["weight_decay"])
                p.add_(O, alpha=-lr_eff)
