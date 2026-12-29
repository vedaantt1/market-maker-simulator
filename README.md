# Market-Maker Simulator

**Headline results (20 seeds, informed fraction 0.3):** inventory skew 0 → 0.10 cuts PnL std **5,698 → 323** and mean |inventory| **57.4 → 2.2**, mean PnL roughly flat (1,526 → 1,503). Above 50% informed flow the maker loses (E[PnL] = 10,000 × (0.5 − f)). Best half-spread on the grid: **1.5** vs theory 1/(1−f) = **1.43**.

![PnL paths](pnl_paths.png)
![PnL vs spread](pnl_vs_spread.png)

**Run:**
```bash
pip install -r requirements.txt
python mm_sim.py   # gates + asserts, matches results.txt
python plots.py    # regenerates the PNGs
```

---

A from-scratch Python/numpy simulation of a market maker quoting a bid/ask around a hidden-from-traders true value, facing a mix of **uninformed** flow (pays the spread) and **informed** flow (knows the next price move and picks off the quotes). It measures three things:

1. how adverse selection destroys naive quoting PnL,
2. how Avellaneda-Stoikov-style inventory skew cuts inventory risk,
3. how the spread trades per-trade edge against volume, giving an interior optimum.

Everything is deterministic (seed 42; 20-seed studies use seeds 42..61). Every number below is pasted from `results.txt`. The Gate 1-3 blocks are the output of `python mm_sim.py`; the short path-plot block was produced by calling `simulate(0.3, skew=s)` for seed 42 with skew 0 and 0.05.

## Mechanics

- **True value** `v` starts at 100 and is a random walk. Gates 1-2 use +-1 steps; Gate 3 uses Exponential(mean 1) magnitudes with a random sign.
- **Quotes:** `mid = v - skew * inventory`, `bid = mid - half_spread`, `ask = mid + half_spread`. Trade size is 1. The maker observes `v` directly (see limitations).
- **One trader arrives per step.** With probability `f` (informed fraction) it is informed; otherwise uninformed. After the trade, `v` moves.
- **Uninformed traders** are price-sensitive: they buy with probability `exp(-k*a) / (exp(-k*a) + exp(-k*b))`, where `a = ask - v` and `b = v - bid` and `k = 1.0`. With skew 0 this is exactly 50/50. In Gate 3 they also only show up with probability `exp(-half_spread)`.
- **Informed traders** know the coming move: they buy before an up-move and sell before a down-move.
- **PnL accounting** is checked on every run: `cash + inventory * v` equals the independently accumulated `edge + revaluation`. Edge is trade price vs true value at trade time. Revaluation is post-trade inventory times the value move.

## Adverse selection

Every trade earns edge (the half spread, less any skew concession) but informed trades arrive right before the price moves against the maker. With a fixed +-1 move, an informed trade earns `half_spread - 1`. That is negative below half spread 1 and positive above it.

## Inventory skew (Avellaneda-Stoikov style)

Avellaneda-Stoikov quote around a reservation price `r = s - q * gamma * sigma^2 * (T - t)`. This project uses a constant-skew simplification: `mid = v - skew * q`, with `q` the signed inventory. When the maker is long (`q > 0`) both quotes shift down, so its ask becomes more attractive to buyers and its bid less attractive to sellers, which pulls inventory back toward zero. When short, quotes shift up.

## Glosten-Milgrom style informed participation (Gate 3)

In Gate 3 informed traders trade only when profitable at the quoted spread: they trade when `|move| > half_spread` and stay out otherwise. This follows the Glosten-Milgrom idea that informed traders self-select into trades where their information beats the spread. It is what gives the spread curve an interior optimum. (Gates 1-2 keep informed traders always trading, with a fixed +-1 move.)

## Results

All studies use informed fraction `f = 0.3` unless stated otherwise.

### Gate 1: adverse selection (half_spread 0.5, symmetric quotes, always-trading informed flow)

```
[Gate 1] half_spread=0.5, steps=10000, seed=42

Single run (seed 42)
informed  final PnL  inventory  max|inv|  #informed
     0.0   -11062.0        104       197          0
     0.3    -7112.0         66       153       2985
     0.6    -9490.0        170       193       5958

20 seeds (42..61): PnL and decomposition
informed   mean PnL   std PnL  mean edge  mean reval
     0.0     3572.3    6382.5     5000.0     -1427.7
     0.3     1526.4    5697.5     5000.0     -3473.6
     0.6     -693.2    4736.3     5000.0     -5693.2
Gate 1 asserts passed.
```

Spread edge is the same in every config, since every trade earns the half spread. The loss from informed flow shows up in the revaluation column. Expected PnL is `10,000 * (0.5 - f)`, so informed fractions above 0.5 lose money. A single seed is dominated by inventory noise (seed 42 is negative even with no informed flow), so the assert is on the 20-seed mean.

### Gate 2: inventory skew

```
[Gate 2] informed=0.3, half_spread=0.5, 20 seeds (42..61)
  skew  mean PnL  std PnL  PnL/std  mean|inv|  max|inv|  mean edge  mean reval
  0.00    1526.4   5697.5     0.27      57.35     141.2     5000.0     -3473.6
  0.01    1857.2    948.0     1.96       7.06      29.5     4950.3     -3093.1
  0.05    1770.1    471.0     3.76       3.09      14.6     4750.4     -2980.3
  0.10    1502.9    323.0     4.65       2.18      10.8     4500.4     -2997.5
Gate 2 asserts passed.
```

Skew gives up some edge (mean edge falls from 5000.0 to 4500.4) and the revaluation term settles near -3,000, which is the informed loss that skew cannot remove. What it removes is the *inventory noise*: mean |inventory| falls from 57.35 to 2.18 and PnL std falls from 5697.5 to 323.0. Mean PnL differences across skews are within noise (standard error about 1,274 at skew 0). The robust claim is the risk reduction, not a PnL gain. Skew 0.1 does not over-correct inventory (it is the lowest), but mean PnL returns to the unskewed level. Once |inventory| exceeds about 5, skew 0.1 shifts quotes past the true value.

### Path plots (seed 42)

```
[Path plots] seed 42, informed=0.3, half_spread=0.5 (Gate-2 flow)
  skew  final PnL  final inv  max|inv|  mean|inv|
  0.00    -7112.0         66       153      65.05
  0.05     1330.0          0        17       3.26
```

![PnL paths](pnl_paths.png)
![Inventory paths](inventory_paths.png)

### Gate 3: spread optimisation

```
[Gate 3] informed=0.3, skew=0.05, p_trade=exp(-half_spread), move ~ Exp(1) with random sign, informed trade iff |move|>half_spread, 20 seeds (42..61)
half_sp  mean PnL  std PnL  trades inf share  mean edge  mean reval theory PnL
   0.25   -1129.7    595.4    7785     0.299     1752.0     -2881.6     -973.5
   0.50      90.2    643.6    6053     0.298     2875.3     -2785.1      303.3
   1.00    1337.9    557.9    3663     0.298     3571.5     -2233.6     1471.5
   1.50    1507.6    574.9    2226     0.296     3283.5     -1776.0     1673.5
   2.00    1293.6    514.2    1350     0.295     2665.6     -1372.0     1488.7
   3.00     924.4    430.7     502     0.295     1494.5      -570.1      896.2
Best half_spread by mean PnL: 1.5 (interior: True); theory optimum 1/(1-f) = 1.429
Gate 3 asserts passed.
```

![PnL vs spread](pnl_vs_spread.png)

**Why the optimum is interior.** Per step, expected PnL is `exp(-hs) * [(1 - f) * hs - f]`. Widening raises the edge per uninformed trade linearly (`hs`) but their arrival falls as `exp(-hs)`. An informed trade only happens when `|move| > hs`, and by the memoryless property of the exponential the maker's expected loss per informed trade is exactly 1 at any spread, so widening reduces the informed loss only by cutting volume. Setting the derivative to zero gives `hs* = 1/(1 - f) = 1.429` for `f = 0.3` (derived from the formula, not from a run). The best grid point is 1.5. The curve is flat near the peak: with a standard error of about 130 on each mean, 1.0, 1.5 and 2.0 are not statistically separable at 20 seeds, so the theory curve is the stronger evidence for the optimum's location. Informed share of trades is flat at about 0.30 because informed participation probability `P(move > hs) = exp(-hs)` equals uninformed arrival probability `exp(-hs)`. That is a property of this parametrisation, not a general result.

## Model history (honest notes)

- As first specified, uninformed flow was a fixed 50/50 coin flip, so quotes could not change inventory and the skew assert failed. Flow was made quote-sensitive (`k = 1.0`) so skew can act on it.
- With always-trading informed flow and a fixed +-1 move, PnL rose monotonically with spread (informed trades become profitable once `half_spread > 1`). There was no interior optimum, so informed participation was changed to the Glosten-Milgrom rule above.

## Limitations

- No queue position, no latency, no order book: the maker is always filled at its quote.
- Binary informed model: informed traders know the next move exactly and are always right; in Gates 1-2 they trade regardless of price.
- The maker observes the true value directly, so there is no price discovery or learning.
- The informed participation rule compares `|move|` to `half_spread`, not to the skewed quote.
- Constant-skew simplification of Avellaneda-Stoikov: no `gamma`, `sigma`, or time horizon, and no inventory limits.
- One trader per step, fixed size 1, no fees or rebates.
- `k = 1.0` is assumed, not calibrated, and results depend on it. The optimum `1/(1 - f)` depends on `f`.
- 20 seeds per config, so several differences (for example across skews in mean PnL, or spreads 1.0-2.0) are within noise.
- The theory curve ignores skew and the quote tilt in uninformed flow.

## How to run

```
python -m venv .venv
.venv\Scripts\activate        # Windows (use source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
python mm_sim.py > results.txt   # all gates, with asserts
python plots.py                  # writes the three PNGs
```

Pinned versions were run on Python 3.12.3.
