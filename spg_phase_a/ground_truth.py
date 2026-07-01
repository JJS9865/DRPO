"""
Contextual Quadratic Bandit ground truth.
Q*(s, a) = -0.5 * (a - a*(s))^T H(s) (a - a*(s))
True gradient g*(s, a) = -H(s)(a - a*(s)) is closed-form.
"""

import torch
import torch.nn as nn


class BanditGroundTruth:
    """
    Ground truth Q*, g*, a*, H generator.
    Fixed random seed => deterministic across runs.
    """

    def __init__(self, d, d_s, seed=0, eps_H=0.1, h_rank=None):
        self.d = d
        self.d_s = d_s
        self.eps_H = eps_H
        h_rank = h_rank or d

        g = torch.Generator().manual_seed(seed)
        # a*(s) = tanh(W_a s), W_a: [d, d_s]
        self.W_a = torch.randn(d, d_s, generator=g) / (d_s ** 0.5)
        # H(s) = L(s)L(s)^T + eps_H I, L(s) = reshape(W_H s, [d, h_rank])
        self.W_H = torch.randn(d * h_rank, d_s, generator=g) / (d_s ** 0.5)
        self.h_rank = h_rank

    def to(self, device):
        self.W_a = self.W_a.to(device)
        self.W_H = self.W_H.to(device)
        return self

    def a_star(self, s):
        """s: [B, d_s] -> [B, d]"""
        return torch.tanh(s @ self.W_a.T)

    def H(self, s):
        """s: [B, d_s] -> [B, d, d], PD by construction"""
        B = s.shape[0]
        L_flat = s @ self.W_H.T  # [B, d * h_rank]
        L = L_flat.view(B, self.d, self.h_rank)
        eye = torch.eye(self.d, device=s.device, dtype=s.dtype)
        return L @ L.transpose(-1, -2) + self.eps_H * eye.unsqueeze(0)

    def Q_star(self, s, a):
        """Returns [B] scalar Q values."""
        a_s = self.a_star(s)
        diff = (a - a_s).unsqueeze(-1)  # [B, d, 1]
        H = self.H(s)
        quad = (diff.transpose(-1, -2) @ H @ diff).squeeze(-1).squeeze(-1)  # [B]
        return -0.5 * quad

    def g_star(self, s, a):
        """True gradient dQ*/da. Returns [B, d]."""
        a_s = self.a_star(s)
        H = self.H(s)
        diff = (a - a_s).unsqueeze(-1)  # [B, d, 1]
        return -(H @ diff).squeeze(-1)  # [B, d]


def test_g_star_matches_autograd():
    """Sanity check: closed-form g_star must match autograd gradient."""
    gt = BanditGroundTruth(d=4, d_s=4, seed=0)
    s = torch.randn(8, 4)
    a = torch.randn(8, 4, requires_grad=True)
    Q = gt.Q_star(s, a)
    g_auto = torch.autograd.grad(Q.sum(), a)[0]
    g_closed = gt.g_star(s, a.detach())
    max_diff = (g_auto - g_closed).abs().max().item()
    assert max_diff < 1e-5, f"FAIL: max diff = {max_diff}"
    print(f"PASS: g_star matches autograd (max diff = {max_diff:.2e})")


if __name__ == "__main__":
    test_g_star_matches_autograd()
