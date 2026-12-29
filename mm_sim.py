"""Market-making simulator: core sim (Gate 1) and inventory-skewed quotes (Gate 2)."""
import numpy as np

SEED = 42
N_STEPS = 10_000
START_VALUE = 100.0
HALF_SPREAD = 0.5
N_SEEDS = 20
K = 1.0  # sensitivity of uninformed flow to quote distance from true value


def simulate(informed_frac, half_spread=HALF_SPREAD, skew=0.0, n_steps=N_STEPS,
             seed=SEED, size=1, k=K, decay_arrival=False, var_moves=False, record=False):
    """Run one market-making simulation and return a dict of results.

    Each step: the maker quotes around mid = true value - skew * inventory, i.e.
    bid/ask = mid -/+ half_spread (skew=0 is symmetric around true value). One
    trader arrives, trades `size` at the quote, then the true value moves +-1.
    Informed traders know the coming move (buy before up, sell before down) and
    always trade; uninformed traders buy with probability
    exp(-k*a) / (exp(-k*a) + exp(-k*b)), where a = ask - value and b = value - bid
    (50/50 when skew=0, tilting toward the cheaper quote otherwise). All randomness is drawn up
    front from `seed`, so configs differing only in informed_frac or skew share
    the same price path and trader draws. If decay_arrival, an uninformed trader
    only shows up with probability exp(-half_spread) (informed always trade); a
    step with no trade still revalues inventory. If var_moves, the move size is
    Exponential(mean 1) with a random sign, and an informed trader (who knows the
    move) only trades when |move| > half_spread, i.e. when the trade is profitable
    at the quoted spread (Glosten-Milgrom style informed participation). PnL splits into edge (trade price vs
    true value at trade time) and inventory revaluation (post-trade inventory *
    value move). record=True also returns per-step mark-to-market PnL and inventory paths.
    """
    rng = np.random.default_rng(seed)
    moves = rng.choice([-1.0, 1.0], size=n_steps)   # next-step value change
    u_type = rng.random(n_steps)                    # < informed_frac -> informed
    u_side = rng.random(n_steps)                    # uninformed side: < p_buy -> buy
    u_arr = rng.random(n_steps)                     # uninformed arrival (drawn after the above: older gates unchanged)
    sizes = rng.exponential(1.0, n_steps)           # move magnitudes, used only if var_moves

    v, cash, inv = START_VALUE, 0.0, 0
    pnl_path, inv_path = [], []                     # filled only if record
    edge_total, reval_total = 0.0, 0.0
    abs_inv_sum, max_abs_inv, n_informed, n_trades = 0, 0, 0, 0
    for t in range(n_steps):
        mid = v - skew * inv                        # shift both quotes against inventory
        bid, ask = mid - half_spread, mid + half_spread
        informed = u_type[t] < informed_frac
        mv = moves[t] * sizes[t] if var_moves else moves[t]
        new_v = v + mv
        skip_inf = informed and var_moves and abs(mv) <= half_spread
        if skip_inf or (not informed and decay_arrival and u_arr[t] >= np.exp(-half_spread)):
            reval_total += inv * (new_v - v)        # no trader: inventory still revalues
        else:
            n_trades += 1
            n_informed += informed
            w_buy, w_sell = np.exp(-k * (ask - v)), np.exp(-k * (v - bid))
            p_buy = w_buy / (w_buy + w_sell)        # uninformed buy prob; 0.5 when skew=0
            trader_buys = (mv > 0) if informed else (u_side[t] < p_buy)
            if trader_buys:                         # maker sells at ask
                cash += ask * size
                inv -= size
                edge = ask - v
            else:                                   # maker buys at bid
                cash -= bid * size
                inv += size
                edge = v - bid
            edge_total += edge * size
            reval_total += inv * (new_v - v)
        v = new_v
        if record:
            pnl_path.append(cash + inv * v)
            inv_path.append(inv)
        abs_inv_sum += abs(inv)
        max_abs_inv = max(max_abs_inv, abs(inv))

    pnl = cash + inv * v                            # mark-to-market
    assert np.isclose(pnl, edge_total + reval_total), "accounting identity violated"
    return {"pnl": pnl, "inventory": inv, "max_abs_inv": max_abs_inv, "cash": cash,
            "final_value": v, "n_informed": int(n_informed), "edge": edge_total,
            "reval": reval_total, "mean_abs_inv": abs_inv_sum / n_steps, "n_trades": n_trades,
            "pnl_path": np.array(pnl_path), "inv_path": np.array(inv_path)}


def gate1():
    """Gate 1: informed-fraction sweep with symmetric quotes; asserts on mean PnL."""
    fracs = (0.0, 0.3, 0.6)
    single = {f: simulate(f) for f in fracs}
    print(f"[Gate 1] half_spread={HALF_SPREAD}, steps={N_STEPS}, seed={SEED}\n")
    print("Single run (seed 42)")
    print(f"{'informed':>8} {'final PnL':>10} {'inventory':>10} {'max|inv|':>9} {'#informed':>10}")
    for f, r in single.items():
        print(f"{f:>8.1f} {r['pnl']:>10.1f} {r['inventory']:>10d} {r['max_abs_inv']:>9d} {r['n_informed']:>10d}")
        assert np.isclose(r["cash"] + r["inventory"] * r["final_value"], r["pnl"])

    print(f"\n{N_SEEDS} seeds ({SEED}..{SEED + N_SEEDS - 1}): PnL and decomposition")
    print(f"{'informed':>8} {'mean PnL':>10} {'std PnL':>9} {'mean edge':>10} {'mean reval':>11}")
    means = {}
    for f in fracs:
        runs = [simulate(f, seed=SEED + i) for i in range(N_SEEDS)]
        p = np.array([r["pnl"] for r in runs])
        means[f] = p.mean()
        print(f"{f:>8.1f} {p.mean():>10.1f} {p.std():>9.1f} "
              f"{np.mean([r['edge'] for r in runs]):>10.1f} {np.mean([r['reval'] for r in runs]):>11.1f}")
    assert means[0.0] > means[0.3] > means[0.6], "mean PnL must fall as informed fraction rises"
    print("Gate 1 asserts passed.\n")


def gate2(informed_frac=0.3):
    """Gate 2: sweep inventory skew over 20 seeds; assert skew>0 cuts mean |inventory|."""
    skews = (0.0, 0.01, 0.05, 0.1)
    print(f"[Gate 2] informed={informed_frac}, half_spread={HALF_SPREAD}, "
          f"{N_SEEDS} seeds ({SEED}..{SEED + N_SEEDS - 1})")
    print(f"{'skew':>6} {'mean PnL':>9} {'std PnL':>8} {'PnL/std':>8} {'mean|inv|':>10} {'max|inv|':>9} {'mean edge':>10} {'mean reval':>11}")
    mean_abs = {}
    for s in skews:
        runs = [simulate(informed_frac, skew=s, seed=SEED + i) for i in range(N_SEEDS)]
        p = np.array([r["pnl"] for r in runs])
        mean_abs[s] = np.mean([r["mean_abs_inv"] for r in runs])
        print(f"{s:>6.2f} {p.mean():>9.1f} {p.std():>8.1f} {p.mean() / p.std():>8.2f} "
              f"{mean_abs[s]:>10.2f} {np.mean([r['max_abs_inv'] for r in runs]):>9.1f} "
              f"{np.mean([r['edge'] for r in runs]):>10.1f} {np.mean([r['reval'] for r in runs]):>11.1f}")
    for s in skews[1:]:
        assert mean_abs[s] < mean_abs[0.0], f"skew {s} did not reduce mean |inventory|"
    print("Gate 2 asserts passed.")


def gate3(informed_frac=0.3, skew=0.05):
    """Gate 3: sweep half spread; uninformed arrival exp(-hs), informed trade only if |move| > hs."""
    spreads = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
    print(f"[Gate 3] informed={informed_frac}, skew={skew}, p_trade=exp(-half_spread), "
          f"move ~ Exp(1) with random sign, informed trade iff |move|>half_spread, "
          f"{N_SEEDS} seeds ({SEED}..{SEED + N_SEEDS - 1})")
    print(f"{'half_sp':>7} {'mean PnL':>9} {'std PnL':>8} {'trades':>7} {'inf share':>9} "
          f"{'mean edge':>10} {'mean reval':>11} {'theory PnL':>10}")
    mean_pnl, trades_by_hs = {}, []
    for hs in spreads:
        runs = [simulate(informed_frac, half_spread=hs, skew=skew, seed=SEED + i,
                         decay_arrival=True, var_moves=True) for i in range(N_SEEDS)]
        p = np.array([r["pnl"] for r in runs])
        trades = np.mean([r["n_trades"] for r in runs])
        share = np.sum([r["n_informed"] for r in runs]) / np.sum([r["n_trades"] for r in runs])
        # informed lose E[move - hs | move > hs] = 1 (memoryless) with prob exp(-hs); uninformed earn hs
        theory = N_STEPS * np.exp(-hs) * ((1 - informed_frac) * hs - informed_frac)
        mean_pnl[hs] = p.mean()
        trades_by_hs.append(trades)
        print(f"{hs:>7.2f} {p.mean():>9.1f} {p.std():>8.1f} {trades:>7.0f} {share:>9.3f} "
              f"{np.mean([r['edge'] for r in runs]):>10.1f} {np.mean([r['reval'] for r in runs]):>11.1f} {theory:>10.1f}")
    assert all(b < a for a, b in zip(trades_by_hs, trades_by_hs[1:])), "trades must fall as spread widens"
    best = max(mean_pnl, key=mean_pnl.get)
    print(f"Best half_spread by mean PnL: {best} (interior: {best not in (spreads[0], spreads[-1])}); "
          f"theory optimum 1/(1-f) = {1 / (1 - informed_frac):.3f}")
    assert best not in (spreads[0], spreads[-1]), "optimum should be interior"
    print("Gate 3 asserts passed.")


def main():
    """Run all gates built so far."""
    gate1()
    gate2()
    print()
    gate3()


if __name__ == "__main__":
    main()
