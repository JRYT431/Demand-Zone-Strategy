# Demand Zone Strategy — Backtest & Monte Carlo

A complete, self-contained Python backtest of the long-only **Demand Zone**
swing strategy, including a 1,000-iteration Monte Carlo simulation.

```bash
python3 demand_zone_backtest.py
```

No external packages, no database — the script generates its own synthetic
OHLCV market data and runs immediately. Python 3.8+ standard library only.

## Operational constraints honoured

| Constraint | How it's enforced |
|---|---|
| **Complete, runnable script** | Single file, no placeholders, just press Run. |
| **Market realism** | Bid/ask spread, slippage on stop/market exits, and gap-through fills are all modelled — no perfect fills. |
| **Capital** | Hardcoded `$40,000` pool (`CFG.STARTING_CAPITAL`). |
| **Halal** | Long-only (`ALLOW_SHORT=False`), no margin/leverage (`ALLOW_MARGIN=False`), and **no interest/riba** on idle cash (`CASH_INTEREST_RATE=0.0`). Positions must be fully funded by cash. |
| **Workload** | 70–80 symbols scanned per session from a 130-symbol universe, with recurring names and inactive/dead zones. |
| **Built-in mock data** | `generate_symbol` / `generate_index` synthesize daily candles plus injected base→impulse→pullback demand-zone structures. |
| **Required outputs** | Expected Value (EV), Win-Rate %, Average Risk-to-Reward, Trades/month, and a 1,000-iteration Monte Carlo. |

## Strategy mapping (text → code)

- **Pre-Scan Gate / regime** → `market_regime` (SPY 50-EMA → $350 risk;
  SPY < 50-EMA but SPY & QQQ > 200-EMA → $175 half-size; either index
  < 200-EMA → no new setups). The half-size bucket is tracked separately.
- **Screener** → `passes_screener` + `relative_strength_ok`
  (price > $15, cap ≥ $2B, vol, EMA50 > EMA200, price > EMA50, ATR 1.5–6%,
  RS vs SPY).
- **Demand-zone validation (8 steps)** → `detect_demand_zone`
  (base, impulse, hourly-ATR multiple, zone bounds, freshness/touch, volume,
  approach).
- **Order Block** → `order_block_ok` (body ≥ 60% of range, upper wick < 20%).
- **Overhead Supply / room (Setup 6)** → `overhead_supply_room` — only a
  *fresh* swing high that produced a meaningful drop and has not been closed
  through counts as live supply; trade must clear ≥ 2R.
- **Entry (Setup 7) + Stop-Loss** → entry = `zone_top + 0.10×ATR`,
  stop = `zone_low − 0.5×ATR`, placed as a **resting buy limit** (block A of
  `Backtester.run`) for next-session fill.
- **Entry Filters** → `entry_filters_pass` (rejection, freshness, upper-half
  trigger close, room reconfirm).
- **Management — Defined-Target Exit** → `simulate_outcome`: the full position
  rides the original stop until **+2R (T1)**, no runner; stop = −1R; Post-Entry
  Audit can force an early exit.
- **Sector cap (Setup 9)** → ≤ 2 open positions per sector.

## Key tunables (top of file, `CFG`)

Risk sizing, ATR buffer/stop multiples, the 2R room requirement, execution
costs (spread/slippage/gaps), and the forward-path demand-zone **edge** are all
adjustable in one place so you can stress-test assumptions.

## A note on the numbers

Outputs are driven by **synthetic** data calibrated to behave like a realistic
demand-zone tape; they demonstrate the engine and the strategy's mechanics, not
a claim about live-market returns. Swap `generate_symbol` for a real data feed
to backtest against history.
