"""Gate 4 plots: PnL/inventory paths (naive vs skewed) and PnL vs spread with theory."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mm_sim import simulate, SEED, N_SEEDS, N_STEPS

F, SKEW, SPREADS = 0.3, 0.05, (0.25, 0.5, 1.0, 1.5, 2.0, 3.0)


def plot_paths():
    """Save PnL and inventory paths for naive (skew 0) vs skewed (skew 0.05) quoting, seed 42."""
    naive = simulate(F, skew=0.0, record=True)
    skewed = simulate(F, skew=SKEW, record=True)
    for key, ylabel, name in (("pnl_path", "mark-to-market PnL", "pnl_paths.png"),
                              ("inv_path", "inventory (units)", "inventory_paths.png")):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.plot(naive[key], lw=0.8, label="naive (skew 0)")
        ax.plot(skewed[key], lw=0.8, label=f"skewed (skew {SKEW})")
        ax.set(xlabel="step", ylabel=ylabel,
               title=f"{ylabel}: naive vs skewed quotes (informed={F}, half_spread=0.5, seed {SEED})")
        ax.axhline(0, color="k", lw=0.5)
        ax.legend()
        fig.tight_layout()
        fig.savefig(name, dpi=130)
        plt.close(fig)


def plot_spread():
    """Save PnL vs half spread: simulated mean +/- 1 std over 20 seeds, with theory curve."""
    means, stds = [], []
    for hs in SPREADS:
        p = np.array([simulate(F, half_spread=hs, skew=SKEW, seed=SEED + i,
                               decay_arrival=True, var_moves=True)["pnl"] for i in range(N_SEEDS)])
        means.append(p.mean())
        stds.append(p.std())
    h = np.linspace(0.1, 3.2, 200)
    theory = N_STEPS * np.exp(-h) * ((1 - F) * h - F)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(h, theory, "k--", label="theory: N e^-hs [(1-f) hs - f]")
    ax.errorbar(SPREADS, means, yerr=stds, fmt="o-", capsize=3, label=f"simulation (mean +/- 1 std, {N_SEEDS} seeds)")
    ax.axvline(1 / (1 - F), color="gray", ls=":", label=f"theory optimum 1/(1-f) = {1 / (1 - F):.3f}")
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel="half spread", ylabel="final PnL", title=f"PnL vs half spread (informed={F}, skew={SKEW})")
    ax.legend()
    fig.tight_layout()
    fig.savefig("pnl_vs_spread.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    plot_paths()
    plot_spread()
    print("saved pnl_paths.png, inventory_paths.png, pnl_vs_spread.png")
