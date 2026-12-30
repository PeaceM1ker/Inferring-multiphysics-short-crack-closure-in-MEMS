from math import log

import numpy as np
import torch
from torch.nn import functional as F

from model import AIMPINN, TAU_MIN, TAU_MAX
from physics import A0, AC, INITIAL, T80, critical_a, cycles, log_rate

SEED = 1234
STAGES = (
    (200, 7e-5, 0, 0, (0.2, 0, 0), (0.2, 0, 0)),
    (600, 5e-5, 4e-3, 8e-4, (0.2, 0, 0), (0, 0.05, 0.2)),
    (400, 0, 1.5e-4, 1e-5, (0, 0.05, 0.2), (0.1, 0.1, 0)),
    (1200, 1e-5, 1e-5, 5e-6, (0.1, 0.1, 0), (0.1, 0.1, 0)),
)


def source_points(epoch, device):
    gen = torch.Generator(device=device).manual_seed(SEED * 100_000 + epoch)
    u, v = (torch.rand(128, 1, device=device, generator=gen) for _ in range(2))
    a = torch.cat((0.5 * u + 0.5 * u**2, 1 - (0.5 * (1 - v) + 0.5 * (1 - v)**2))) * (AC - A0) + A0
    temps = a.new_tensor([393.15, 423.15, 453.15])
    stresses = a.new_tensor([TAU_MIN, TAU_MAX])
    t = torch.rand(128, 1, device=device, generator=gen) * 60 + 393.15
    idx = torch.randint(3, (128,), device=device, generator=gen)
    T = torch.cat((t, temps[idx, None]))
    tau = torch.rand(256, 1, device=device, generator=gen) * (TAU_MAX - TAU_MIN) + TAU_MIN
    points = torch.cat((a, T, tau), dim=1)
    grid = torch.linspace(A0, AC, 21, device=device)
    points[:126] = torch.cartesian_prod(grid, temps, stresses)
    points = points[torch.randperm(256, device=device, generator=gen)]
    points[:, 1] = temps[(points[:, 1:2] - temps).abs().argmin(dim=1)]
    points[:, 2] = torch.where(points[:, 2] < (TAU_MIN + TAU_MAX) / 2, TAU_MIN, TAU_MAX)
    return points


def points_80(device):
    knots = np.array([1, 1.3, 1.7, 2.2, 3, 4, 5.5, 7.5, 10, 13, 16.5, 20, 24, 28, 33, 39]) * 1e-6
    mid = (knots[1:] + knots[:-1]) / 2
    a = (mid[:, None] + np.diff(knots)[:, None] * [-1, 1] / (2 * np.sqrt(3))).ravel()
    points = np.column_stack((np.tile(a, 2), np.full(60, T80), np.repeat([TAU_MIN, TAU_MAX], 30)))
    return torch.as_tensor(points, device=device)


def ldc(net, points, params, target=None):
    a, T, tau = points.split(1, dim=1)
    a = a.detach().requires_grad_()
    N = net(a, T, tau)
    slope = torch.autograd.grad(N, a, torch.ones_like(N), create_graph=True)[0]
    if target is None:
        target = log_rate(a, T, tau, params)
    residual = -torch.log(slope.clamp_min(1e-12)) - target
    return F.smooth_l1_loss(residual, torch.zeros_like(residual))


def inverse_grid(conditions, size, physical):
    T, tau = conditions.split(1, dim=1)
    end = critical_a(tau)
    upper = torch.nextafter(end, torch.zeros_like(end))
    u = torch.linspace(0, 1, size, device=T.device, dtype=T.dtype)
    v = torch.linspace(0, 1, size // 2 + 1, device=T.device, dtype=T.dtype)[1:]
    split = torch.full_like(end, AC)
    grid = torch.cat((A0 + (split - A0) * u, upper - (upper - split) * (1 - v)), dim=1)
    if physical:
        grid = torch.cat((grid, end), dim=1)
    inputs = tuple(x.expand_as(grid).reshape(-1, 1) for x in (grid, T, tau))
    return grid, inputs


def inverse_error(curves, grid, index, a, N, physical):
    rows = curves.reshape_as(grid)[index]
    if physical:
        pos = torch.searchsorted(rows, N).clamp(1, grid.size(1) - 1) - 1
        valid = (N >= rows[:, :1]) & (N < rows[:, -1:])
    else:
        left, right = rows[:, :-1], rows[:, 1:]
        cross = (N > torch.minimum(left, right)) & (N < torch.maximum(left, right))
        exact = rows == N
        valid = cross.sum(1, True) + exact.sum(1, True) == 1
        vertex = exact.long().argmax(1, True).clamp_max(grid.size(1) - 2)
        pos = torch.where(exact.any(1, True), vertex, cross.long().argmax(1, True))
    lo, hi = rows.gather(1, pos), rows.gather(1, pos + 1)
    if physical:
        valid = valid & (hi > lo)
    interpolate = valid & (hi != lo)
    fraction = torch.where(interpolate, N - lo, 0) / torch.where(interpolate, hi - lo, 1)
    j = pos[:, 0]
    start = grid[index, j]
    estimate = start + fraction[:, 0] * (grid[index, j + 1] - start)
    return torch.where(valid[:, 0], (estimate - a).abs() / a, 1)


class Observations:
    def __init__(self, data, device):
        self.x = torch.as_tensor(np.asfortranarray(data[:, :3], dtype=np.float32), device=device)
        self.N = torch.as_tensor(data[:, 3:].copy(), dtype=torch.float32, device=device)
        conditions, self.index, counts = torch.unique(self.x[:, 1:], dim=0, return_inverse=True, return_counts=True)
        self.counts = counts[self.index]
        self.groups = len(conditions)
        self.neural = inverse_grid(conditions, 256, False)
        self.physical = inverse_grid(conditions.double(), 512, True)

    def loss(self, predict, physical=False):
        x, N = (self.x.double(), self.N.double()) if physical else (self.x, self.N)
        grid, inputs = self.physical if physical else self.neural
        error = (torch.log1p(predict(*x.split(1, dim=1))) - torch.log1p(N))**2
        forward = (error[:, 0] / self.counts).sum() / self.groups
        inverse = inverse_error(predict(*inputs), grid, self.index, x[:, 0], N, physical)
        if physical:
            return (forward + 6 * ((inverse / self.counts).sum() / self.groups)).float()
        weights = 1.0 / (self.groups * self.counts.float())
        return forward + (weights * inverse).sum()


def train(data):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    obs = Observations(data, device)
    net = AIMPINN(obs.N.max().item()).to(device)
    logs = [torch.tensor(log(v), dtype=torch.float64, device=device, requires_grad=True) for v in INITIAL.values()]
    groups = [dict(params=net.parameters(), weight_decay=1e-5), dict(params=logs[:-1]), dict(params=logs[-1:])]
    optimizer = torch.optim.AdamW(groups, weight_decay=0, amsgrad=True, fused=device.type == "cuda")
    cold = points_80(device)
    grid_80 = cold.float()

    def parameters():
        return tuple(p.exp() for p in logs)

    epoch = 0
    for steps, lr_net, start, end, w0, w1 in STAGES:
        net.requires_grad_(lr_net > 0)
        for p in logs:
            p.requires_grad_(start > 0)
        for step in range(1, steps + 1):
            epoch += 1
            t = step / steps
            rates = (lr_net, start + (end - start) * t, 0.35 * start + (0.35 * end - 0.35 * start) * t)
            for group, lr in zip(optimizer.param_groups, rates):
                group["lr"] = lr
            ramp = t * t * (3 - 2 * t)
            wd, wl, wg = (a + (b - a) * ramp for a, b in zip(w0, w1))
            optimizer.zero_grad(set_to_none=True)
            loss = wd * obs.loss(net)
            if wl:
                loss = loss + wl * ldc(net, source_points(epoch, device), parameters())
            if wg:
                loss = loss + wg * obs.loss(lambda a, T, tau: cycles(a, T, tau, parameters()), physical=True)
            if epoch > 1200:
                with torch.no_grad():
                    target = log_rate(*cold.split(1, dim=1), parameters())
                loss = loss + 0.4 * ldc(net, grid_80, None, target)
            loss.backward()
            for p in logs:
                if p.grad is not None:
                    p.grad.copy_(torch.where(torch.isfinite(p.grad), p.grad.clamp(-2, 2), p.grad))
            torch.nn.utils.clip_grad_norm_([*net.parameters(), *logs], 1, error_if_nonfinite=True)
            optimizer.step()
        print(f"Epoch {epoch}/2400  Loss {loss.item():.6g}", flush=True)
    return net.cpu().double().eval(), tuple(v.detach().cpu() for v in parameters())
