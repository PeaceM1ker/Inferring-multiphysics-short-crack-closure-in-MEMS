from functools import cache
from math import pi

import numpy as np
import torch

A0, AC, WIDTH = 1e-6, 3.9e-5, 2e-4
KC, K0, K_INF = 1.13, 0.04212, 0.22764
T80, TAU_REF, STRENGTH = 353.15, 85910652.9, 637500000.0
INITIAL = dict(A80=1e-13, A2=950, Ea=1.2e5, c0=1.7e3, Eq=2e4, ell0=1.6e-3, Eell=2.6e4, m_drive=0.4)


def critical_a(tau):
    stress = tau.double() / 1e6
    angle = torch.atan(KC**2 / (2 * WIDTH * stress.square()))
    return (2 * WIDTH / pi * angle).to(tau.dtype)


def _opening(tau, cos):
    x = tau / STRENGTH
    f = (0.825 - 0.34 + 0.05) * cos((pi / 2) * x) - (0.415 - 0.071) * x
    return (1 - f) / 2


REFERENCE = float(_opening(TAU_REF, np.cos))


def _length(a):
    return torch.where(a == float(np.float32(A0)), A0, a)


def log_rate(a, T, tau, params):
    a80, a2, ea, c0, eq, ell0, eell, m = params
    a = _length(a.double())
    T = torch.where(T.double() == float(np.float32(T80)), T80, T.double())
    rt = 8.31446261815324 * T
    thermal = torch.exp(torch.log(a2) - ea / rt)
    delta = -torch.expm1(-(ea / rt) * ((T - T80) / T80))
    log_amp = torch.log(a80 + thermal * delta)
    q = torch.exp(-torch.exp(torch.log(c0) - eq / rt))
    ell = torch.exp(torch.log(ell0) - eell / rt)
    decay = torch.exp(-(a - A0) / ell)

    tau = tau.double()
    ref = (tau == TAU_REF) | (tau == float(np.float32(TAU_REF)))
    ratio = _opening(torch.where(ref, TAU_REF, tau), torch.cos) / REFERENCE
    q = q * torch.exp(1.4 * torch.where(ref, torch.zeros_like(tau), ratio.log()))
    factor = q + (1 - q) * decay

    gamma = a / a.new_tensor(WIDTH)
    tangent = torch.where(gamma <= 0.5, torch.tan(pi * gamma / 2), 1 / torch.tan(pi * (1 - gamma) / 2))
    geometry = torch.sqrt(2 / (pi * gamma) * tangent)
    peak = tau * torch.sqrt(pi * a) * geometry / 1e6
    drive = 2 * peak - K_INF + (K_INF - K0) * decay
    end = critical_a(tau)
    angle = pi / (2 * WIDTH)
    gap = torch.sin((end - a) * angle) / (torch.cos(a * angle) * torch.sin(end * angle) * (1 + peak / KC))
    return log_amp + torch.log(factor) + m.double() * torch.log(drive) - torch.log(gap)


@cache
def _quadrature(device):
    x, w = np.polynomial.legendre.leggauss(16)
    edges = np.array([0, 0.02, 0.10, 0.40, 1.0])
    widths = np.diff(edges)[:, None]
    nodes = edges[:-1, None] + widths * ((x + 1) / 2)
    weights = widths * (w / 2)
    return tuple(torch.as_tensor(v.ravel(), device=device) for v in (nodes, weights))


def cycles(a, T, tau, params):
    nodes, weights = _quadrature(a.device)
    extension = _length(a) - A0
    rate = log_rate(A0 + extension * nodes, T, tau, params)
    return extension * torch.sum(torch.exp(-rate) * weights, dim=-1, keepdim=True)
