"""LoRA steps that match full fine-tuning's per-step dynamics. Runs inside a monitor v2 run (two_stream), which already
holds the full fine-tuning (FFT) optimizer's step at LoRA's weights, Δ_sh (the shadow), and the probe model at W_t.

Rule (from the Dec 13 metric study): the best constant LoRA lr makes LoRA's step roughly the least-squares multiple of
FFT's step in function space, κ = ⟨Δh_m, Δh_sh⟩ / ‖Δh_m‖² ≈ 1, with Δh the exact change of the last hidden state on the
trained batch b_t. Here κ = 1 is enforced every step:

  fs_ls       LoRA's own optimizer proposes (A', B'); κ_t is measured on b_t by one exact two-stream forward of the two
              updates (Δ_m, Δ_sh); the applied step is p <- p + κ (p' − p) for every factor. Only the applied step is
              scaled: the LoRA optimizer's moments / momentum are not touched. LoRA's lr drops out (up to the
              second-order term dB·dA); the step size comes from the shadow's lr (FFT's tuned lr).
  proj_fs_ls  no LoRA optimizer step: FFT's step S = Δ_sh is projected onto LoRA's tangent space at s·BA,
              P_T(S) = P_B S + S P_A − P_B S P_A (Frobenius; P_B = B(BᵀB)⁺Bᵀ, P_A = Aᵀ(AAᵀ)⁻¹A), scaled by κ and retracted
              to rank r: s·BA + κ P_T(S) = [sB + κY, κB] [A; Z] (rank ≤ 2r), QR of both factors, SVD of the 2r × 2r core,
              top r kept, split balanced (sB = U√σ, A = √σ Vᵀ). κ is measured on the κ = 1 candidate's realized step.

κ is clamped to [0, kappa_max] (raw and clamped values logged). Oracle methods: they need the FFT optimizer state and the
dense gradient, which the monitor already pays for. default LoRA (one adapter, no column scale) only."""
import csv

import torch

import exact_fs


class DynamicsMatcher:
    def __init__(self, monitor, mode, kappa_max, check, output_dir):
        assert mode in ('fs_ls', 'proj_fs_ls'), mode
        assert monitor.v2 and monitor.fs_mode == 'two_stream' and monitor.fs_batch == 1, \
            "--match_dynamics needs monitor v2 with --fs_mode two_stream and --fs_batch 1"
        assert monitor.adapter_names == ['default'] and not monitor.colscale, "--match_dynamics: default LoRA only"
        assert not monitor.norm_slots, "--match_dynamics: not with --train_norms"
        assert kappa_max > 0
        self.mon, self.mode, self.kappa_max, self.check = monitor, mode, kappa_max, check
        self.file = open(output_dir / "match_dynamics.csv", "w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(['step', 'kappa_raw', 'kappa', 'clamped', 'hid_cos', 'hid_ratio']
                             + (['kappa_after'] if check else []))
        self.n_steps, self.n_clamped = 0, 0

    def fs_kappa(self, probe, ops_m):
        """κ = Σ⟨Δh_m, Δh_sh⟩ / Σ‖Δh_m‖² over the counted positions of the probe sequences (exact two-stream, float32,
        TF32 off); also the cosine and the size ratio ‖Δh_m‖/‖Δh_sh‖. ops_m[probe name]: the LoRA update op."""
        mon = self.mon
        W = {pn: g['base'][l] for g in mon.groups for l, pn in enumerate(g['probe_names'])}
        upd = {pn: [ops_m[pn], ('dense', g['S'][l])] for g in mon.groups for l, pn in enumerate(g['probe_names'])}
        mm = ms = ss = torch.zeros((), dtype=torch.float64, device=mon.device)
        with mon.no_tf32():
            for ids, mask in probe:
                T = ids.shape[0]
                if T not in mon.rope:
                    mon.rope[T] = exact_fs.rope_tables(mon.probe, T, ids.device)
                _, dh = exact_fs.two_stream(mon.P, W, upd, ids, *mon.rope[T], 'stable', 2, None)
                dh = dh.double()[:, mask]
                mm = mm + (dh[0] * dh[0]).sum()
                ms = ms + (dh[0] * dh[1]).sum()
                ss = ss + (dh[1] * dh[1]).sum()
        return (ms / mm).item(), (ms / (mm * ss).sqrt()).item(), (mm / ss).sqrt().item()

    def ops(self, pre, post):
        """LoRA update ops Δ = s(B'A' − BA) = U Vᵀ, U = s[B' − B | B], V = [A'ᵀ | (A' − A)ᵀ] (the monitor's form)."""
        out = {}
        for g, p, q in zip(self.mon.groups, pre, post):
            U = torch.cat([p['s'] * (q['B'] - p['B']), p['s'] * p['B']], 2)
            V = torch.cat([q['A'].transpose(1, 2), (q['A'] - p['A']).transpose(1, 2)], 2)
            for l, pn in enumerate(g['probe_names']):
                out[pn] = ('fact', U[l], V[l])
        return out

    def factors(self):
        return [{'A': torch.stack([m.lora_A['default'].weight.detach().clone() for m in g['modules']]),
                 'B': torch.stack([m.lora_B['default'].weight.detach().clone() for m in g['modules']])}
                for g in self.mon.groups]

    def write(self, post):
        with torch.no_grad():
            for g, q in zip(self.mon.groups, post):
                for l, m in enumerate(g['modules']):
                    m.lora_A['default'].weight.copy_(q['A'][l])
                    m.lora_B['default'].weight.copy_(q['B'][l])

    def clamp(self, k):
        return min(max(k, 0.0), self.kappa_max)

    def retract(self, p, S, kappa):
        """Balanced rank-r factors (A (L, r, in), B (L, out, r)) of s·BA + κ P_T(S), in float64."""
        s = p['s']
        A, B, Sd = p['A'].double(), p['B'].double(), S.double()
        r = A.shape[1]
        AAt_inv = torch.linalg.inv(A @ A.transpose(1, 2))
        SAt = Sd @ A.transpose(1, 2)
        Y = SAt @ AAt_inv                                            # S P_A = Y A
        BtS = B.transpose(1, 2) @ Sd
        Z = torch.linalg.pinv(B.transpose(1, 2) @ B) @ (BtS - (BtS @ A.transpose(1, 2)) @ AAt_inv @ A)  # P_B S (I − P_A) = B Z
        Lf = torch.cat([s * B + kappa * Y, kappa * B], 2)            # (L, out, 2r)
        Rf = torch.cat([A.transpose(1, 2), Z.transpose(1, 2)], 2)    # (L, in, 2r)
        Q1, R1 = torch.linalg.qr(Lf)
        Q2, R2 = torch.linalg.qr(Rf)
        u, sig, vh = torch.linalg.svd(R1 @ R2.transpose(1, 2))
        rs = sig[:, :r].sqrt()
        sB = (Q1 @ u[:, :, :r]) * rs[:, None, :]
        A_new = rs[:, :, None] * (Q2 @ vh[:, :r, :].transpose(1, 2)).transpose(1, 2)
        if self.check:
            # the retraction keeps the best rank-r part: s·B'A' equals the truncated SVD of s·BA + κ P_T(S)
            P_T = B @ Z + Y @ A
            M = s * B @ A + kappa * P_T
            assert torch.allclose(sB @ A_new, M - (Q1 @ u[:, :, r:]) * sig[:, None, r:] @ (Q2 @ vh[:, r:, :].transpose(1, 2)).transpose(1, 2),
                                  rtol=1e-6, atol=1e-12 * M.abs().max().item()), "retraction is not the rank-r truncation"
        return {'A': A_new.float(), 'B': (sB / s).float()}

    @torch.no_grad()
    def step(self, step_num, cur_probe):
        """Called where the LoRA optimizer's step would be applied: after monitor.before_step (shadow S and W_t ready) and,
        for fs_ls, after optimizer.step(). Writes the matched factors into the adapter."""
        pre = [{'A': c['pre']['default']['A'], 'B': c['pre']['default']['B'], 's': c['pre']['default']['s']}
               for c in self.mon.cur]
        if self.mode == 'fs_ls':
            prop = self.factors()
            k_raw, cos, ratio = self.fs_kappa(cur_probe, self.ops(pre, prop))
            k = self.clamp(k_raw)
            post = [{'A': p['A'] + k * (q['A'] - p['A']), 'B': p['B'] + k * (q['B'] - p['B'])} for p, q in zip(pre, prop)]
        else:
            cand = [self.retract(p, g['S'], 1.0) for p, g in zip(pre, self.mon.groups)]
            k_raw, cos, ratio = self.fs_kappa(cur_probe, self.ops(pre, cand))
            k = self.clamp(k_raw)
            post = [self.retract(p, g['S'], k) for p, g in zip(pre, self.mon.groups)]
        self.write(post)
        row = [step_num, k_raw, k, int(k != k_raw), cos, ratio]
        if self.check:
            k_after, _, _ = self.fs_kappa(cur_probe, self.ops(pre, self.factors()))
            row.append(k_after)
            if k == k_raw:
                # the applied step is the least-squares multiple of the shadow's: κ = 1 up to the step's nonlinearity in
                # function space (κ is a linear rescaling of an exact, finite change; 10-step check: |κ_after − 1| up to
                # 0.05 at κ ≈ 3), plus fs_ls's second-order term (κ² − κ) s dB dA and, for proj, the retraction
                assert abs(k_after - 1) < 0.1, f"step {step_num}: κ after matching {k_after:.4f} (κ applied {k:.4f})"
            print(f"match_dynamics step {step_num}: kappa raw {k_raw:.4f} applied {k:.4f} after {k_after:.4f}  "
                  f"hid cos {cos:.4f} ratio {ratio:.4f}")
        self.n_steps += 1
        self.n_clamped += int(k != k_raw)
        self.writer.writerow(row)
        if step_num % 100 == 0:
            self.file.flush()
            print(f"match_dynamics: {self.n_clamped}/{self.n_steps} steps clamped so far")

    def finish(self):
        self.file.close()
        print(f"match_dynamics: {self.n_clamped}/{self.n_steps} steps clamped (kappa_max {self.kappa_max})")
