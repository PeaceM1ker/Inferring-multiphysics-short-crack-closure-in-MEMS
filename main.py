from pathlib import Path

import numpy as np
import torch
from matplotlib import rcParams
from matplotlib.figure import Figure

from physics import A0, AC, T80, critical_a, cycles
from train import train

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def predict(net, params, T, tau):
    end = critical_a(torch.tensor(tau, dtype=torch.float64)).item()
    grid = np.r_[np.linspace(A0, AC, 2048), np.linspace(AC, np.nextafter(end, 0), 1025)[1:]]
    a = torch.from_numpy(grid[:, None])
    inputs = a, torch.full_like(a, T), torch.full_like(a, tau)
    return grid, net(*inputs).numpy().ravel(), cycles(*inputs, params).numpy().ravel()


def plot(data, net, params):
    rcParams.update({"font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7,
                     "axes.titlesize": 7, "axes.linewidth": 0.5, "lines.linewidth": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none", "svg.hashsalt": "AIM-PINN"})
    fig = Figure(figsize=(7.2, 3.6))
    axes = fig.subplots(2, 4, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.92, bottom=0.22, wspace=0.19, hspace=0.55)
    top = data[:, 0].max()
    for row, tau in zip(axes, np.unique(data[:, 2])[::-1]):
        for ax, T in zip(row, np.unique(data[:, 1])):
            obs = data[(data[:, 1] == T) & (data[:, 2] == tau)]
            a, neural, physical = predict(net, params, T, tau)
            limit = 1.05 * obs[:, 3].max()
            top = max(top, a[np.minimum(neural, physical) <= limit].max())
            ax.scatter(obs[:, 3] / 1e8, obs[:, 0] * 1e6, s=4, linewidths=0,
                       color="#494e53", alpha=0.7, label="Observations")
            ax.plot(neural / 1e8, a * 1e6, color="#176b9e", label="Neural network")
            ax.plot(physical / 1e8, a * 1e6, "--", color="#b35420", label="MSCG-EC")
            ax.set(title=f"{T - 273.15:.0f} °C · {tau / 1e6:.2f} MPa", xlim=(0, limit / 1e8))
            ax.tick_params(length=2.5, width=0.5, pad=2)
    axes[0, 0].set_ylim(0, top * 1.08e6)
    fig.supylabel("Crack length (µm)", x=0.012, y=0.57, fontsize=7)
    fig.supxlabel("Cycles (10⁸)", y=0.11, fontsize=7)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    path = ROOT / "results/eight_conditions.svg"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, metadata={"Date": None})


if __name__ == "__main__":
    torch.set_num_threads(2)
    data = np.loadtxt(ROOT / "data/Alldata.csv", delimiter=",", skiprows=1)
    plot(data, *train(data[data[:, 1] > T80]))
