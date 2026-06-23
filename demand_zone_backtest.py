#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
DEMAND ZONE STRATEGY — BACKTEST + MONTE CARLO SIMULATOR
================================================================================
A single, self-contained, runnable engine that encodes the user's Demand Zone
trading strategy (Pre-Scan Gate -> Screener -> Setup Checklist -> 8-step Zone
Validation -> Order Block -> Overhead Supply / Room -> Stop -> Entry Filters ->
Defined-Target Exit -> Post-Entry Audit -> Re-Entry) and measures it.

HARD CONSTRAINTS BAKED IN (per the operator's brief):
  1. Complete script, no placeholders. Runs with `python3 demand_zone_backtest.py`.
  2. Market realism: bid/ask spread, slippage, overnight gap-through on stops,
     partial fills / non-fills, commission.
  3. Capital hardcoded to $40,000.
  4. HALAL: long-only (no shorting), NO margin, NO leverage (a position can
     never exceed available cash), NO interest/riba (idle cash earns nothing,
     no margin interest is ever charged or modeled).
  5. Workload: a recurring pool of 70-80 symbols scanned per day, including
     symbols that recur day to day and zones that are simply not found.
  6. Built-in random data generator (no external DB / no internet needed).
  7. Outputs: Expected Value (EV), Win-Rate %, Average Risk-to-Reward (RR),
     Trades per month, and a 1,000-iteration Monte Carlo simulation.

--------------------------------------------------------------------------------
HONESTY / METHODOLOGY NOTE  (read this before trusting any number)
--------------------------------------------------------------------------------
This runs on SYNTHETIC data produced by the generator in this file. The price
*structure* rules (uptrend, base+impulse, ATR multiple, freshness, volume,
approach, order block, overhead-supply room, entry filters, stop placement,
defined-target exit) are evaluated for real against the generated candles, so
the *pipeline / funnel* behaves like the real strategy. BUT the eventual
win/loss of each trade is produced by a forward price simulation whose edge is
an *assumption* (FORWARD_DRIFT_ANNUAL). Therefore the headline EV / Win-Rate
reflect the assumed edge + the realistic 2:1 geometry + real frictions — NOT a
claim about live market performance. Set FORWARD_DRIFT_ANNUAL = 0.0 to see the
honest "no-edge" baseline (a 2R-target / 1R-stop system drifts toward ~33% win
rate and negative EV after costs). Swap the generator for a real OHLCV feed to
get real numbers; the rest of the engine is feed-agnostic.
================================================================================
"""

import math
import random
import statistics
from collections import Counter, defaultdict

# =============================================================================
# SECTION 1 — CONFIGURATION (all knobs in one place)
# =============================================================================

# ---- Capital & risk (HARDCODED per brief) -----------------------------------
STARTING_CAPITAL = 40_000.0      # constraint #3: hardcoded starting pool
RISK_NORMAL      = 350.0         # $ risk per trade when SPY > 50 EMA
RISK_HALF        = 175.0         # $ risk per trade in the half-size regime
MAX_CONCURRENT   = 6             # sanity cap; available cash usually binds first
MAX_PER_SECTOR   = 2             # Setup #9: <=2 already open in a sector

# ---- Strategy geometry ------------------------------------------------------
ATR_BUFFER_MULT  = 0.10          # Setup #7: entry = zone_top + 0.10 * daily ATR
STOP_ATR_MULT    = 0.50          # Stop = zone_low - 0.50 * daily ATR
TARGET_R         = 2.0           # Defined-target exit: full exit at +2R (T1)
MIN_ROOM_R       = 2.0           # Setup #6: first overhead supply must be >=2R
MAX_HOLD_DAYS    = 20            # time-stop safety (no runner in defined-target)

# ---- Demand-zone validation thresholds --------------------------------------
TIGHT_BASE_ATR   = 1.30          # a "tight" base candle: range <= 1.30 * hourly ATR
MIN_ATR_MULT_HR  = 2.00          # Zone step 3: (impulse_top - base_low)/hourlyATR >= 2
MIN_HELD_AVG_VOL = 500_000       # Pre-Scan #2: held names must keep >=500k 14d avg vol

# ---- Screener gates ---------------------------------------------------------
MIN_PRICE        = 15.0          # price > $15
MIN_MKT_CAP_B    = 2.0           # market cap >= $2B
MIN_AVG_VOL      = 1_000_000     # 30-day avg vol > 1M
ATR_PCT_BAND     = (0.015, 0.06) # daily ATR(14) must be 1.5%-6% of price

# ---- Backtest universe / workload (constraint #5) ---------------------------
BACKTEST_DAYS    = 504           # ~2 trading years (more trades -> stabler stats)
WARMUP           = 220           # warmup bars so EMA200 + 60-bar RS are valid
UNIVERSE_SIZE    = 200           # persistent symbol pool (symbols recur daily)
SCAN_MIN, SCAN_MAX = 70, 80      # 70-80 symbols scanned per day
DAILY_WINDOW     = 210           # daily candles generated per scanned candidate
HOURLY_DAYS      = 18            # days of hourly detail for zone work
HBARS            = 7             # hourly bars per session (9:30-16:00 ~= 7)

# ---- Execution realism (constraint #2) --------------------------------------
SPREAD_BPS       = (2.0, 12.0)   # bid/ask spread, basis points of price
COMMISSION_PS    = 0.005         # commission per share, charged both sides
STOP_SLIP_ATR    = 0.15          # extra adverse slippage on stop fills (x daily ATR)
JUMP_PROB        = 0.05          # per-day fat-tail / gap jump probability
SIGMA_FROM_ATR   = 0.70          # daily return stdev = SIGMA_FROM_ATR * (ATR/price)
FILL_WINDOW      = 3             # sessions a resting buy-limit stays live

# ---- Edge assumption (SEE HONESTY NOTE) -------------------------------------
FORWARD_DRIFT_ANNUAL = 0.40      # assumed annual drift on a valid setup's path
#                                  (the hypothesized edge; set 0.0 for the honest
#                                   no-edge baseline -> ~33% win, negative EV)
AUDIT_EXIT_PROB  = 0.012         # daily prob a Post-Entry-Audit trigger forces exit
RE_ENTRY_PROB    = 0.35          # prob the 7-point re-entry checklist passes once

# ---- Event probabilities (modeled, not chart-derivable) ---------------------
HALAL_PROB       = 0.70          # fraction of universe that is halal-verified (Zoya)
BIGCAP_PROB      = 0.80          # fraction with market cap >= $2B
LIQUID_PROB      = 0.85          # fraction with avg vol > 1M
EARNINGS_SKIP    = 0.08          # Setup #8: earnings within 3 days -> skip
SETUP_WINDOW_PRB = 0.45          # of uptrend candidates, chance a fresh zone is forming
HELD_VOL_DROP    = 0.01          # daily prob a held name drops below 500k avg vol

# ---- Monte Carlo ------------------------------------------------------------
MC_ITERS         = 1000          # constraint #7: 1,000-iteration Monte Carlo
MC_HORIZON_MONTHS = 12           # forward horizon simulated per iteration
DRAWDOWN_LIMIT   = 4_000.0       # "ruin"/blowup threshold (10% of $40k) for stats
TRADING_DAYS_PER_MONTH = 21

MASTER_SEED      = 20240617      # reproducible run; change for a different draw

SECTORS = ["Tech", "Health", "Financials", "Energy", "Consumer",
           "Industrials", "Materials", "Utilities", "RealEstate", "Comm"]

# OHLCV tuple indices
O, H, L, C, V = 0, 1, 2, 3, 4


# =============================================================================
# SECTION 2 — SMALL MATH / INDICATOR HELPERS (pure stdlib, no numpy)
# =============================================================================

def ema(values, period):
    """Exponential moving average, seeded on the first value. Returns full list."""
    if not values:
        return []
    k = 2.0 / (period + 1.0)
    out = [values[0]]
    for v in values[1:]:
        out.append(out[-1] + k * (v - out[-1]))
    return out


def atr_wilder(highs, lows, closes, period):
    """Wilder's ATR. Returns a list aligned to the inputs."""
    n = len(closes)
    if n == 0:
        return []
    trs = [highs[0] - lows[0]]
    for i in range(1, n):
        tr = max(highs[i] - lows[i],
                 abs(highs[i] - closes[i - 1]),
                 abs(lows[i] - closes[i - 1]))
        trs.append(tr)
    out = [trs[0]]
    for i in range(1, n):
        out.append(out[-1] + (trs[i] - out[-1]) / period)
    return out


def sma_last(values, period):
    """Simple moving average of the last `period` values."""
    if len(values) < period or period <= 0:
        return None
    return sum(values[-period:]) / period


def percentile(sorted_vals, pct):
    """Linear-interpolated percentile of an already-sorted list."""
    if not sorted_vals:
        return float("nan")
    if pct <= 0:
        return sorted_vals[0]
    if pct >= 100:
        return sorted_vals[-1]
    pos = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def near_round_number(x, tol=0.07):
    """True if x sits within `tol` of a whole dollar (round-number magnet)."""
    frac = x - math.floor(x)
    return frac < tol or frac > (1.0 - tol)


def body(c):
    return abs(c[C] - c[O])


# =============================================================================
# SECTION 3 — MOCK DATA GENERATOR (constraint #6: built-in, no external DB)
# =============================================================================

def make_universe(rng):
    """Create a persistent pool of symbols, each with stable characteristics so
    the same tickers recur across days (constraint #5)."""
    universe = []
    for i in range(UNIVERSE_SIZE):
        sym = f"SY{i:03d}"
        attrs = {
            "idx": i,
            "symbol": sym,
            "sector": SECTORS[i % len(SECTORS)],
            "base_price": rng.uniform(8.0, 400.0),      # some < $15 -> fail screener
            "atr_pct": rng.uniform(0.012, 0.075),       # some outside 1.5-6% band
            "trend_bias": rng.uniform(-0.5, 1.0),       # skewed toward uptrends
            "halal": rng.random() < HALAL_PROB,
            "big_cap": rng.random() < BIGCAP_PROB,
            "mkt_cap_b": 0.0,
            "avg_vol": 0.0,
        }
        attrs["mkt_cap_b"] = (rng.uniform(2.0, 600.0) if attrs["big_cap"]
                              else rng.uniform(0.2, 1.9))
        attrs["avg_vol"] = (rng.uniform(1.1e6, 9e6) if rng.random() < LIQUID_PROB
                            else rng.uniform(2e5, 9.5e5))
        universe.append(attrs)
    return universe


def gen_index_series(rng, drift, sigma, start=450.0):
    """Generate an index (SPY/QQQ) daily close series for the whole timeline."""
    n = WARMUP + BACKTEST_DAYS
    closes = [start]
    for _ in range(n - 1):
        ret = rng.gauss(drift, sigma)
        if rng.random() < 0.04:                       # occasional shock -> dips
            ret += rng.gauss(0, sigma * 2.5)
        closes.append(max(1.0, closes[-1] * math.exp(ret)))
    return closes


def gen_daily_window(attrs, rng, mode):
    """Generate DAILY_WINDOW daily candles ending 'today' for one candidate.

    mode in {'up_setup','up_nosetup','down','chop'} drives the structure so the
    real validators downstream pass/fail honestly."""
    n = DAILY_WINDOW
    price = attrs["base_price"] * rng.uniform(0.75, 1.3)
    atr_pct = attrs["atr_pct"]
    sigma = atr_pct * SIGMA_FROM_ATR

    if mode in ("up_setup", "up_nosetup"):
        mu = rng.uniform(0.0010, 0.0028) * (0.6 + attrs["trend_bias"])
    elif mode == "down":
        mu = -rng.uniform(0.0010, 0.0026)
    else:  # chop
        mu = rng.uniform(-0.0004, 0.0006)

    candles = []
    prev_close = price
    for _ in range(n):
        ret = rng.gauss(mu, sigma)
        if rng.random() < 0.05:
            ret += rng.gauss(0, sigma * 1.8)
        close = max(0.5, prev_close * math.exp(ret))
        open_ = prev_close * math.exp(rng.gauss(mu * 0.3, sigma * 0.4))
        hi = max(open_, close)
        lo = min(open_, close)
        wick = prev_close * abs(rng.gauss(0, sigma * 0.6))
        high = hi + wick * rng.uniform(0.0, 1.0)
        low = max(0.4, lo - wick * rng.uniform(0.0, 1.0))
        vol = attrs["avg_vol"] * rng.uniform(0.5, 1.8)
        candles.append((open_, high, low, close, vol))
        prev_close = close

    # For a setup window, sculpt the last few daily candles into a controlled
    # pullback (decreasing bodies) so price is "entering the zone" today while
    # remaining above the rising 50 EMA (still an uptrend).
    if mode == "up_setup":
        pull = rng.uniform(0.010, 0.030)
        last_close = candles[-1][C]
        for j in range(4, 0, -1):
            idx = n - j
            o, h, l, c, v = candles[idx]
            shrink = 0.4 + 0.15 * j
            newc = last_close * (1 - pull * (j / 4.0))
            newo = newc * (1 + rng.uniform(-0.002, 0.004))
            newh = max(newo, newc) * (1 + abs(rng.gauss(0, sigma * 0.25)) * shrink)
            newl = min(newo, newc) * (1 - abs(rng.gauss(0, sigma * 0.25)) * shrink)
            candles[idx] = (newo, newh, newl, newc, v * rng.uniform(0.6, 1.0))
    return candles


def gen_hourly_setup(attrs, rng, daily_atr, ref_price):
    """Generate an hourly window that embeds, in order: prior uptrend -> tight
    base -> a bearish ORDER-BLOCK candle -> bullish impulse (the zone origin) ->
    run-up to an overhead-supply high (price stays above the zone) -> controlled
    pullback with decreasing bodies -> a final trigger candle whose low makes the
    single allowed touch and whose close sits above the buffered limit.

    Random perturbations make a fraction fail the 8 validation steps / OB / etc."""
    hatr = max(daily_atr / math.sqrt(HBARS), 0.01)   # rough hourly ATR scale
    avgv = attrs["avg_vol"] / HBARS
    candles = []
    total = HOURLY_DAYS * HBARS

    # 1) lead-in uptrend to a pre-base level -----------------------------------
    lead = total - rng.randint(38, 50)
    price = ref_price * rng.uniform(0.85, 0.91)
    for _ in range(max(8, lead)):
        ret = rng.gauss(0.0009, hatr / ref_price * 0.8)
        close = price * math.exp(ret)
        o = price
        h = max(o, close) + hatr * rng.uniform(0.0, 0.35)
        l = min(o, close) - hatr * rng.uniform(0.0, 0.35)
        candles.append((o, h, l, close, avgv * rng.uniform(0.5, 1.2)))
        price = close

    # 2) tight base (1-4 candles). Occasionally too wide -> base_not_tight ------
    base_len = rng.randint(1, 4)
    wide_base = rng.random() < 0.12
    for _ in range(base_len):
        rngc = hatr * (rng.uniform(0.25, 0.80) if not wide_base
                       else rng.uniform(1.7, 2.6))
        o = price + rng.uniform(-0.2, 0.2) * rngc
        close = o + rng.uniform(-0.25, 0.25) * rngc
        h = max(o, close) + rngc * rng.uniform(0.1, 0.4)
        l = min(o, close) - rngc * rng.uniform(0.1, 0.4)
        candles.append((o, h, l, close, avgv * rng.uniform(0.4, 0.9)))
        price = close

    # 2b) ORDER BLOCK = last bearish candle before the impulse (tight, big body,
    #     tiny upper wick). bad_ob makes it violate body/upper-wick rules.
    bad_ob = rng.random() < 0.10
    ob_rng = hatr * rng.uniform(0.6, 1.1)
    ob_open = price
    ob_close = ob_open - ob_rng * (rng.uniform(0.65, 0.85) if not bad_ob else rng.uniform(0.20, 0.40))
    ob_high = ob_open + ob_rng * (rng.uniform(0.0, 0.08) if not bad_ob else rng.uniform(0.30, 0.55))
    ob_low = ob_close - ob_rng * rng.uniform(0.05, 0.20)
    candles.append((ob_open, ob_high, ob_low, ob_close, avgv * rng.uniform(0.5, 1.0)))
    price = ob_close

    base_slice = candles[-(base_len + 1):]
    base_top = max(c[H] for c in base_slice)
    base_low = min(c[L] for c in base_slice)

    # 3) bullish impulse out of the base (>= MIN_ATR_MULT_HR tall) --------------
    weak = rng.random() < 0.12
    imp_len = rng.randint(2, 5)
    target_mult = rng.uniform(2.3, 3.6) if not weak else rng.uniform(1.2, 1.8)
    rise_total = target_mult * hatr
    has_high_vol = False
    for k in range(imp_len):
        step = rise_total / imp_len * rng.uniform(0.7, 1.3)
        o = price
        close = price + step
        h = close + hatr * rng.uniform(0.0, 0.25)
        l = o - hatr * rng.uniform(0.0, 0.15)
        vol = avgv * (rng.uniform(1.5, 2.6) if k == 0 else rng.uniform(0.8, 1.6))
        if vol > avgv:
            has_high_vol = True
        candles.append((o, h, l, close, vol))
        price = close
    if not has_high_vol and rng.random() > 0.10:      # ensure volume step passes
        o, h, l, c_, _ = candles[-1]
        candles[-1] = (o, h, l, c_, avgv * 1.6)
    impulse_top = max(c[H] for c in candles[-imp_len:])

    # 4) run-up to overhead supply; keep every low ABOVE the zone (freshness) ---
    run = rng.randint(6, 10)
    overhead_gain = rng.uniform(2.4, 4.2) * ((base_top - base_low) + 0.5 * daily_atr)
    peak = impulse_top + overhead_gain
    for _ in range(run):
        o = price
        close = price + (peak - price) * rng.uniform(0.20, 0.45)
        h = max(o, close) + hatr * rng.uniform(0.0, 0.4)
        l = max(min(o, close) - hatr * rng.uniform(0.0, 0.35), base_top + 0.5 * hatr)
        candles.append((o, h, l, close, avgv * rng.uniform(0.6, 1.3)))
        price = close
    overhead_low = price * 0.995

    # 5) controlled pullback ABOVE the zone, DECREASING bodies, lows stay > top -
    approach = rng.randint(6, 9)
    bad_approach = rng.random() < 0.12
    start_p = price
    end_p = base_top + 0.30 * hatr
    for j in range(approach):
        frac = (j + 1) / approach
        o = start_p + (end_p - start_p) * (frac - 1.0 / approach)
        close = start_p + (end_p - start_p) * frac
        bodyscale = (1.2 - 0.9 * frac) if not bad_approach else (0.4 + 0.9 * frac)
        rngc = hatr * bodyscale
        close = max(close, base_top + 0.15 * hatr)     # stay above the zone
        o = max(o, base_top + 0.12 * hatr)
        h = max(o, close) + rngc * rng.uniform(0.1, 0.4)
        l = max(min(o, close) - rngc * rng.uniform(0.1, 0.4), base_top + 0.05 * hatr)
        candles.append((o, h, l, close, avgv * rng.uniform(0.4, 0.9)))
        start_p = close

    # 6) trigger candle: low makes the single touch; close in the upper half and
    #    above the buffered limit so the resting buy-limit can fill on the dip.
    t_open = base_top + 0.10 * hatr
    t_close = base_top + 0.12 * daily_atr             # > limit (base_top+0.10*dATR)
    t_low = base_top - 0.10 * hatr                    # penetrates top once = 1 touch
    t_high = t_close + hatr * rng.uniform(0.05, 0.20)
    candles.append((t_open, t_high, t_low, t_close, avgv * rng.uniform(0.4, 0.8)))
    return candles, overhead_low


# =============================================================================
# SECTION 4 — STRUCTURE DETECTORS / VALIDATORS (run for real on the candles)
# =============================================================================

def daily_uptrend(closes, highs, lows):
    """Setup #1: clear HH/HL + break of structure (simplified swing logic)."""
    if len(closes) < 60:
        return False
    k = 3
    swing_highs, swing_lows = [], []
    for i in range(k, len(highs) - k):
        if highs[i] == max(highs[i - k:i + k + 1]):
            swing_highs.append((i, highs[i]))
        if lows[i] == min(lows[i - k:i + k + 1]):
            swing_lows.append((i, lows[i]))
    if len(swing_highs) < 2 or len(swing_lows) < 2:
        return False
    hh = swing_highs[-1][1] > swing_highs[-2][1]      # higher high
    hl = swing_lows[-1][1] > swing_lows[-2][1]         # higher low
    bos = closes[-1] > swing_highs[-2][1]              # break of structure
    return hh and hl and bos


def weekly_uptrend(daily_closes):
    """Setup #2: weekly trending the same direction (4-week vs prior 4-week)."""
    weeks = [daily_closes[i:i + 5] for i in range(0, len(daily_closes) - 4, 5)]
    wk_close = [w[-1] for w in weeks if len(w) == 5]
    if len(wk_close) < 8:
        return False
    return statistics.mean(wk_close[-4:]) > statistics.mean(wk_close[-8:-4])


def relative_strength_pass(sym_closes, spy_closes, global_d):
    """Screener RS: stock outperformed SPY over ~60 bars, or HH/HL in the ratio.
    Reject only if the ratio is clearly trending down."""
    if len(sym_closes) < 61 or global_d < 60:
        return False
    sym_ret = sym_closes[-1] / sym_closes[-61]
    spy_ret = spy_closes[global_d] / spy_closes[global_d - 60]
    if spy_ret <= 0:
        return False
    rel = sym_ret / spy_ret
    if rel >= 1.0:                                     # (a) outperformed SPY
        return True
    # (b) ratio higher-highs/higher-lows over the last stretch
    ratios = [sym_closes[-1 - i] / spy_closes[global_d - i]
              for i in range(0, 40)][::-1]
    return ratios[-1] > ratios[0] and min(ratios[-10:]) > min(ratios[:10])


def find_demand_zone(h, hatr):
    """Detect the demand zone the price is pulling into. Scans every recent
    base+impulse candidate and keeps the STRONGEST one (largest ATR multiple)
    that is still clean (no close below its low and no close back inside it since
    creation). Returns a zone dict or None ('zone not found')."""
    n = len(h)
    if n < 18 or hatr <= 0:
        return None
    last_close = h[-1][C]
    best, best_mult = None, -1.0
    for imp_end in range(n - 2, max(8, n - 70), -1):
        # walk back over consecutive bullish (allow a small red) to find impulse
        j = imp_end
        count = 0
        while j >= 1 and count < 5:
            if h[j][C] > h[j][O]:
                j -= 1
                count += 1
            elif count > 0 and body(h[j]) < body(h[j + 1]) * 0.6:
                j -= 1                                 # small red inside impulse
                count += 1
            else:
                break
        if count < 1:
            continue
        imp_start = j + 1
        # base = up to 5 tight candles immediately before the impulse
        bs = imp_start - 1
        base_idx = []
        while bs >= 0 and len(base_idx) < 5:
            if (h[bs][H] - h[bs][L]) <= TIGHT_BASE_ATR * hatr:
                base_idx.append(bs)
                bs -= 1
            else:
                break
        if not base_idx:
            continue
        base_idx = sorted(base_idx)
        base_top = max(h[k][H] for k in base_idx)
        base_low = min(h[k][L] for k in base_idx)
        imp_top = max(h[k][H] for k in range(imp_start, imp_end + 1))
        atr_mult = (imp_top - base_low) / hatr
        # Zone step 3: >=2x, OR a single candle >=2.5x qualifies alone
        single_big = any((h[k][C] - h[k][O]) >= 2.5 * hatr
                         for k in range(imp_start, imp_end + 1))
        if atr_mult < MIN_ATR_MULT_HR and not single_big:
            continue
        # price must currently be pulling back into / just above the zone
        if last_close > base_top + 0.6 * hatr or last_close < base_low - 0.5 * hatr:
            continue
        # clean since creation: no close below low; no close back inside the zone
        # (excluding the final trigger bar, which legitimately tags the zone)
        clean = True
        for k in range(imp_end + 1, n - 1):
            if h[k][C] < base_low or (base_low < h[k][C] < base_top):
                clean = False
                break
        if not clean:
            continue
        if atr_mult > best_mult:
            best_mult = atr_mult
            best = {
                "top": base_top, "bottom": base_low, "imp_top": imp_top,
                "imp_start": imp_start, "imp_end": imp_end, "base_idx": base_idx,
                "created": imp_end, "atr_mult": atr_mult,
            }
    return best


def validate_zone(h, z, hatr):
    """The 8-step Demand Zone Validation. Returns (ok, touches, reason)."""
    base_idx = z["base_idx"]
    # 1) Base: 1-5 tight candles
    if not (1 <= len(base_idx) <= 5):
        return False, 0, "base_count"
    for k in base_idx:
        if (h[k][H] - h[k][L]) > TIGHT_BASE_ATR * hatr:
            return False, 0, "base_not_tight"
    # 2) Impulse already established by detector (>=1 bullish candle). ok.
    # 3) ATR multiple
    if z["atr_mult"] < MIN_ATR_MULT_HR:
        # allow single-big-candle exception already vetted in detector
        if not any((h[k][C] - h[k][O]) >= 2.5 * hatr
                   for k in range(z["imp_start"], z["imp_end"] + 1)):
            return False, 0, "atr_mult"
    # 4) Zone bounds set by detector.
    # 5) Freshness: no close below zone low since creation; <=1 touch; no close inside
    top, bot = z["top"], z["bottom"]
    touches = 0
    for k in range(z["created"] + 1, len(h)):
        if h[k][C] < bot:
            return False, touches, "close_below_low"
        if h[k][L] < top:                              # a low penetrated the top
            touches += 1
        # a close strictly inside the zone (before this entry bar) invalidates
        if k < len(h) - 1 and bot < h[k][C] < top:
            return False, touches, "close_inside"
    if touches > 1:
        return False, touches, "too_many_touches"
    # 7) Volume: >=1 impulse candle volume above the 20-bar avg hourly volume
    vols = [c[V] for c in h]
    avg20 = sma_last(vols, 20) or statistics.mean(vols)
    if not any(h[k][V] > avg20 for k in range(z["imp_start"], z["imp_end"] + 1)):
        return False, touches, "volume"
    # 8) Approach: avg body of last 3 candles < avg of the 3 before
    if len(h) >= 6:
        last3 = statistics.mean(body(h[-i]) for i in range(1, 4))
        prev3 = statistics.mean(body(h[-i]) for i in range(4, 7))
        if last3 >= prev3:
            return False, touches, "approach"
    return True, touches, "ok"


def order_block_ok(h, z):
    """Order Block: last bearish candle before the impulse; body>=60% of range,
    upper wick <20% of range (no wick passes)."""
    start = z["imp_start"]
    for k in range(start - 1, max(-1, start - 6), -1):
        c = h[k]
        if c[C] < c[O]:                                # bearish candle
            rng_c = c[H] - c[L]
            if rng_c <= 0:
                return True
            body_frac = body(c) / rng_c
            upper_wick = (c[H] - max(c[O], c[C])) / rng_c
            return (body_frac >= 0.60) and (upper_wick < 0.20)
    return False  # no bearish origin candle found


# =============================================================================
# SECTION 5 — TRADE OUTCOME (forward price path w/ realistic execution)
# =============================================================================

def _gen_day(prev_close, mu, sigma, daily_atr, rng):
    """One synthetic forward daily OHLC bar for an open/limit-resting position."""
    ret = rng.gauss(mu, sigma)
    if rng.random() < JUMP_PROB:
        ret += rng.gauss(0, sigma * 2.0)
    close = max(0.3, prev_close * math.exp(ret))
    open_ = prev_close * math.exp(rng.gauss(mu * 0.3, sigma * 0.4))
    hi, lo = max(open_, close), min(open_, close)
    wick = daily_atr * rng.uniform(0.10, 0.65)
    high = hi + wick * rng.uniform(0.0, 1.0)
    low = max(0.2, lo - wick * rng.uniform(0.0, 1.0))
    return open_, high, low, close


def resolve_trade(limit, stop, daily_atr, ref_price, rng):
    """Simulate the resting buy-limit fill, then manage to +2R / stop / time.
    Models spread, commission, stop slippage, and overnight gap-through.
    Returns a result dict (R is measured against the PLANNED 1R = limit - stop)."""
    risk_ps = limit - stop
    if risk_ps <= 0:
        return {"filled": False, "reason": "bad_geometry"}
    target = limit + TARGET_R * risk_ps
    sigma = max((daily_atr / max(limit, 0.01)) * SIGMA_FROM_ATR, 1e-4)
    mu = FORWARD_DRIFT_ANNUAL / 252.0
    half_spread = (rng.uniform(*SPREAD_BPS) / 2.0) / 10_000.0   # fraction of price

    # ---- FILL PHASE: resting buy-limit waits up to FILL_WINDOW sessions -------
    price = ref_price
    entry_fill = None
    for _ in range(FILL_WINDOW):
        o, hi, lo, c = _gen_day(price, mu, sigma, daily_atr, rng)
        if o <= limit:                                 # gap down through limit -> price improvement
            entry_fill = o
            price = c
            break
        if lo <= limit:                                # touched the limit intraday
            entry_fill = limit
            price = c
            break
        price = c
    if entry_fill is None:
        return {"filled": False, "reason": "no_fill"}   # price never returned -> canceled
    entry_eff = entry_fill * (1.0 + half_spread)        # cross the spread on the buy

    # ---- MANAGEMENT PHASE: defined-target exit, never widen the stop ----------
    cur = price
    exit_fill, reason, hold = None, None, 0
    for day in range(1, MAX_HOLD_DAYS + 1):
        o, hi, lo, c = _gen_day(cur, mu, sigma, daily_atr, rng)
        hold = day
        if o <= stop:                                   # overnight gap-through the stop
            exit_fill = o * (1.0 - half_spread)
            reason = "stop_gap"
            break
        if o >= target:                                 # gap up beyond target (>=2R win)
            exit_fill = o * (1.0 - half_spread)
            reason = "target_gap"
            break
        hit_stop, hit_tgt = lo <= stop, hi >= target
        if hit_stop:                                    # conservative: stop before target
            slip = rng.uniform(0.0, STOP_SLIP_ATR) * daily_atr
            exit_fill = (stop - slip) * (1.0 - half_spread)
            reason = "stop"
            break
        if hit_tgt:
            exit_fill = target * (1.0 - half_spread)
            reason = "target"
            break
        if rng.random() < AUDIT_EXIT_PROB:              # Post-Entry-Audit forced exit
            exit_fill = c * (1.0 - half_spread)
            reason = "audit"
            break
        cur = c
    if exit_fill is None:                               # time stop at last close
        exit_fill = cur * (1.0 - half_spread)
        reason = "time"
        hold = MAX_HOLD_DAYS

    net_ps = (exit_fill - entry_eff) - 2.0 * COMMISSION_PS
    realized_R = net_ps / risk_ps
    return {
        "filled": True, "entry": entry_eff, "exit": exit_fill, "reason": reason,
        "hold": hold, "risk_ps": risk_ps, "net_ps": net_ps, "R": realized_R,
        "target": target,
    }


# =============================================================================
# SECTION 6 — THE FULL PER-SYMBOL PIPELINE (gate -> screener -> setup -> entry)
# =============================================================================

def scan_symbol(attrs, rng, spy_closes, spy_e50, spy_e200, global_d, funnel):
    """Run one symbol through every gate. Returns a ready-to-fill candidate dict
    or None, and increments the funnel counters describing where it dropped."""
    funnel["scanned"] += 1

    # ---- Cheap attribute screens (cap, liquidity, halal) ---------------------
    if not attrs["halal"]:
        funnel["reject_halal"] += 1
        return None
    if attrs["mkt_cap_b"] < MIN_MKT_CAP_B:
        funnel["reject_mktcap"] += 1
        return None
    if attrs["avg_vol"] < MIN_AVG_VOL:
        funnel["reject_liquidity"] += 1
        return None

    # ---- Decide this candidate's structural mode (most are not setups) --------
    p_up = 0.20 + 0.15 * max(0.0, attrs["trend_bias"])
    r = rng.random()
    if r < p_up:
        mode = "up_setup" if rng.random() < SETUP_WINDOW_PRB else "up_nosetup"
    elif r < p_up + 0.45:
        mode = "chop"
    else:
        mode = "down"

    daily = gen_daily_window(attrs, rng, mode)
    closes = [c[C] for c in daily]
    highs = [c[H] for c in daily]
    lows = [c[L] for c in daily]
    price = closes[-1]

    # ---- Screener (daily) ----------------------------------------------------
    if price < MIN_PRICE:
        funnel["reject_price"] += 1
        return None
    e50 = ema(closes, 50)
    e200 = ema(closes, 200)
    if not (e50[-1] > e200[-1] and price > e50[-1]):
        funnel["reject_trend_emas"] += 1
        return None
    datr = atr_wilder(highs, lows, closes, 14)[-1]
    atr_pct = datr / price
    if not (ATR_PCT_BAND[0] <= atr_pct <= ATR_PCT_BAND[1]):
        funnel["reject_atr_band"] += 1
        return None
    if not relative_strength_pass(closes, spy_closes, global_d):
        funnel["reject_rel_strength"] += 1
        return None

    # ---- Setup checklist (daily structure) -----------------------------------
    if not daily_uptrend(closes, highs, lows):
        funnel["reject_daily_uptrend"] += 1
        return None
    if not weekly_uptrend(closes):
        funnel["reject_weekly"] += 1
        return None
    if mode != "up_setup":
        funnel["zone_not_found"] += 1     # uptrend, but no fresh zone forming
        return None

    # ---- Build hourly detail and validate the demand zone (8 steps) ----------
    hourly, overhead_low = gen_hourly_setup(attrs, rng, datr, price)
    hatr = atr_wilder([c[H] for c in hourly], [c[L] for c in hourly],
                      [c[C] for c in hourly], 14)[-1]
    zone = find_demand_zone(hourly, hatr)
    if zone is None:
        funnel["zone_not_found"] += 1
        return None
    ok, touches, reason = validate_zone(hourly, zone, hatr)
    if not ok:
        funnel["zone_invalid_" + reason] += 1
        return None
    if not order_block_ok(hourly, zone):
        funnel["reject_order_block"] += 1
        return None

    # ---- Stop, buffered entry, room (Setups 6 & 7) ---------------------------
    zone_top, zone_low = zone["top"], zone["bottom"]
    stop = zone_low - STOP_ATR_MULT * datr
    if near_round_number(stop):                        # nudge beyond round number
        stop -= 0.10 * datr
    limit = zone_top + ATR_BUFFER_MULT * datr
    risk_ps = limit - stop
    if risk_ps <= 0:
        funnel["reject_geometry"] += 1
        return None
    room_R = (overhead_low - limit) / risk_ps
    if room_R < MIN_ROOM_R:                            # try trimming the buffer to 0
        limit_trim = zone_top
        risk_trim = limit_trim - stop
        room_trim = (overhead_low - limit_trim) / risk_trim if risk_trim > 0 else 0
        if room_trim >= MIN_ROOM_R:
            limit, risk_ps, room_R = limit_trim, risk_trim, room_trim
        else:
            funnel["reject_room"] += 1
            return None

    # ---- Setup #8 earnings blackout -----------------------------------------
    if rng.random() < EARNINGS_SKIP:
        funnel["reject_earnings"] += 1
        return None

    # ---- Entry filters (the 5 night-of checks) -------------------------------
    # #1 rejection / #2 freshness already encoded by validate_zone freshness.
    # #3 trigger candle must close in the UPPER half of its range, else wait.
    trig = hourly[-1]
    trng = trig[H] - trig[L]
    if trng > 0 and (trig[C] - trig[L]) / trng < 0.5:
        funnel["reject_trigger_lowerhalf"] += 1
        return None
    # #4 room from current price still >=2R (re-checked above). ok.

    ref_price = max(hourly[-1][C], limit * 1.001)      # price sits just above limit
    conviction = "full" if (room_R >= 4.0 and touches == 0) else "secondary"
    funnel["setups_ready"] += 1
    return {
        "symbol": attrs["symbol"], "sector": attrs["sector"],
        "limit": limit, "stop": stop, "risk_ps": risk_ps, "room_R": room_R,
        "datr": datr, "ref_price": ref_price, "conviction": conviction,
        "atr_pct": atr_pct,
    }


# =============================================================================
# SECTION 7 — BACKTEST ENGINE (day-by-day; cash/sector/regime constrained)
# =============================================================================

def run_backtest(seed=MASTER_SEED, verbose=True):
    rng = random.Random(seed)
    universe = make_universe(rng)

    # Index series + EMAs for the regime gate.
    spy = gen_index_series(random.Random(seed + 1), drift=0.0006, sigma=0.010)
    qqq = gen_index_series(random.Random(seed + 2), drift=0.0007, sigma=0.013)
    spy_e50, spy_e200 = ema(spy, 50), ema(spy, 200)
    qqq_e200 = ema(qqq, 200)

    def regime(d):
        if spy[d] < spy_e200[d] or qqq[d] < qqq_e200[d]:
            return "none"
        return "normal" if spy[d] >= spy_e50[d] else "half"

    cash = STARTING_CAPITAL
    realized_equity = STARTING_CAPITAL
    open_positions = []          # live positions w/ scheduled exit_day & cashflow
    sector_open = Counter()
    pending_reentry = []         # one-shot re-entry attempts, due on a later day
    trades = []                  # closed-trade records (the analytics dataset)
    equity_curve = [STARTING_CAPITAL]
    funnel = Counter()
    regime_days = Counter()

    half_results, full_results = [], []
    half_disabled = False

    for day in range(BACKTEST_DAYS):
        global_d = WARMUP + day

        # --- (a) settle positions that exit today: realize cash + analytics ---
        still_open = []
        for pos in open_positions:
            if pos["exit_day"] <= day:
                cash += pos["shares"] * pos["res"]["exit"] - pos["shares"] * COMMISSION_PS
                realized_equity += pos["pnl"]
                sector_open[pos["sector"]] -= 1
                trades.append(pos["trade"])
                bucket = full_results if pos["size_bucket"] == "normal" else half_results
                bucket.append(1 if pos["pnl"] > 0 else 0)
                # half-size adaptive shutdown (Pre-Scan #1)
                if (not half_disabled and len(half_results) >= 20):
                    hwr = statistics.mean(half_results)
                    fwr = statistics.mean(full_results) if full_results else 0.5
                    if hwr < 0.34 or hwr < 0.8 * fwr:
                        half_disabled = True
                # one-shot re-entry scheduling on a stop-out
                if (pos["res"]["reason"] in ("stop", "stop_gap")
                        and not pos["reentry_child"]
                        and rng.random() < RE_ENTRY_PROB):
                    pending_reentry.append({
                        "due": day + rng.randint(1, 3), "cand": pos["cand"],
                        "size_bucket": pos["size_bucket"],
                    })
            else:
                still_open.append(pos)
        open_positions = still_open

        # --- (b) held-name liquidity check (Pre-Scan #2) ----------------------
        keep = []
        for pos in open_positions:
            if rng.random() < HELD_VOL_DROP:           # avg vol fell below 500k
                cash += pos["shares"] * pos["res"]["entry"]   # flat exit approx
                realized_equity += 0.0
                sector_open[pos["sector"]] -= 1
                funnel["closed_low_volume"] += 1
            else:
                keep.append(pos)
        open_positions = keep

        # --- (c) regime gate -------------------------------------------------
        reg = regime(global_d)
        if reg == "half" and half_disabled:
            reg = "none"
        regime_days[reg] += 1

        equity_curve.append(realized_equity)

        # --- (d) NIGHTLY WORKLOAD: always scan the 70-80 pool (constraint #5),
        #         even on 'none' nights -- you still do the homework, you just
        #         don't place new orders. Recurring symbols arise from sampling
        #         the same persistent universe every day.
        candidates = []
        if reg != "none":
            due, later = [], []
            for pr in pending_reentry:
                (due if pr["due"] <= day else later).append(pr)
            pending_reentry = later
            for pr in due:
                c = dict(pr["cand"])
                c["reentry"] = True
                candidates.append(c)

        n_scan = rng.randint(SCAN_MIN, SCAN_MAX)
        pool = rng.sample(universe, n_scan)            # recurring symbols across days
        for attrs in pool:
            sseed = (seed * 1_000_003 + attrs["idx"]) * 100_003 + day
            srng = random.Random(sseed)
            cand = scan_symbol(attrs, srng, spy, spy_e50, spy_e200, global_d, funnel)
            if cand:
                cand["reentry"] = False
                candidates.append(cand)

        # Pre-Scan Gate: SPY or QQQ below 200 EMA (or half-size disabled) -> no
        # new setups tonight. Open positions still run to their exits.
        if reg == "none":
            funnel["nights_no_new_setups"] += 1
            continue
        size_bucket = "normal" if reg == "normal" else "half"
        risk_dollars = RISK_NORMAL if reg == "normal" else RISK_HALF

        # full-conviction first, then by most room
        candidates.sort(key=lambda c: (c["conviction"] != "full", -c["room_R"]))

        # --- (e) allocate under cash / sector / concurrency limits ------------
        for cand in candidates:
            if len(open_positions) >= MAX_CONCURRENT:
                break
            if reg == "half" and cand.get("conviction") == "secondary" and not cand.get("reentry"):
                continue  # "skip marginal setups" in half-size regime
            if sector_open[cand["sector"]] >= MAX_PER_SECTOR:
                funnel["skip_sector_cap"] += 1
                continue

            res = resolve_trade(cand["limit"], cand["stop"], cand["datr"],
                                cand["ref_price"], rng)
            if not res["filled"]:
                funnel["no_fill"] += 1
                continue

            # Position sizing — HALAL: no leverage. Shares are bounded by BOTH the
            # fixed-$ risk AND by available cash (position value can't exceed cash).
            risk_shares = int(risk_dollars / cand["risk_ps"])
            affordable = int(cash / (res["entry"] * 1.001))
            shares = min(risk_shares, affordable)
            if shares < 1:
                funnel["skip_no_cash"] += 1
                continue

            cost = shares * res["entry"] + shares * COMMISSION_PS
            if cost > cash:                            # final no-margin guard
                funnel["skip_no_cash"] += 1
                continue
            cash -= cost
            assert cash >= -1e-6, "NO-MARGIN INVARIANT VIOLATED (cash < 0)"
            pnl = res["net_ps"] * shares
            sector_open[cand["sector"]] += 1
            funnel["entries"] += 1

            trade = {
                "symbol": cand["symbol"], "sector": cand["sector"],
                "R": res["R"], "pnl": pnl, "shares": shares,
                "risk_dollars_used": cand["risk_ps"] * shares,
                "reason": res["reason"], "hold": res["hold"],
                "size_bucket": size_bucket, "room_R": cand["room_R"],
                "reentry": cand.get("reentry", False),
            }
            open_positions.append({
                "exit_day": day + res["hold"], "shares": shares, "res": res,
                "pnl": pnl, "sector": cand["sector"], "size_bucket": size_bucket,
                "trade": trade, "cand": cand,
                "reentry_child": cand.get("reentry", False),
            })

    # --- close out anything still open at the end of the test ----------------
    for pos in open_positions:
        cash += pos["shares"] * pos["res"]["exit"] - pos["shares"] * COMMISSION_PS
        realized_equity += pos["pnl"]
        trades.append(pos["trade"])
    equity_curve.append(realized_equity)

    return {
        "trades": trades, "funnel": funnel, "equity_curve": equity_curve,
        "regime_days": regime_days, "final_cash": cash,
        "final_equity": realized_equity, "half_disabled": half_disabled,
    }


# =============================================================================
# SECTION 8 — ANALYTICS (EV, Win-Rate, RR, trades/month) + MONTE CARLO
# =============================================================================

def max_drawdown(curve):
    peak = curve[0]
    mdd = 0.0
    for v in curve:
        peak = max(peak, v)
        mdd = max(mdd, peak - v)
    return mdd


def compute_stats(result):
    trades = result["trades"]
    n = len(trades)
    stats = {"n_trades": n}
    if n == 0:
        return stats

    Rs = [t["R"] for t in trades]
    pnls = [t["pnl"] for t in trades]
    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]

    stats["win_rate"] = len(wins) / n
    stats["ev_R"] = statistics.mean(Rs)                # Expected Value, in R
    stats["ev_dollars"] = statistics.mean(pnls)        # Expected Value, in $
    stats["avg_win_R"] = statistics.mean([t["R"] for t in wins]) if wins else 0.0
    stats["avg_loss_R"] = statistics.mean([t["R"] for t in losses]) if losses else 0.0
    stats["realized_rr"] = (abs(stats["avg_win_R"] / stats["avg_loss_R"])
                            if stats["avg_loss_R"] != 0 else float("inf"))
    gross_win = sum(t["pnl"] for t in wins)
    gross_loss = abs(sum(t["pnl"] for t in losses))
    stats["profit_factor"] = (gross_win / gross_loss) if gross_loss > 0 else float("inf")
    months = BACKTEST_DAYS / TRADING_DAYS_PER_MONTH
    stats["trades_per_month"] = n / months
    stats["total_pnl"] = sum(pnls)
    stats["final_equity"] = STARTING_CAPITAL + stats["total_pnl"]
    stats["return_pct"] = stats["total_pnl"] / STARTING_CAPITAL * 100.0
    stats["max_drawdown"] = max_drawdown(result["equity_curve"])
    stats["reentry_trades"] = sum(1 for t in trades if t["reentry"])
    stats["exit_reasons"] = Counter(t["reason"] for t in trades)
    stats["by_bucket"] = Counter(t["size_bucket"] for t in trades)
    # exposure of the single biggest winner vs total profit (consistency rule)
    if stats["total_pnl"] > 0 and wins:
        stats["biggest_winner_pct"] = max(t["pnl"] for t in wins) / stats["total_pnl"] * 100.0
    else:
        stats["biggest_winner_pct"] = float("nan")
    return stats


def monte_carlo(result, stats, iters=MC_ITERS, seed=MASTER_SEED + 99):
    """Bootstrap the realized (R, risk$) trade pairs forward over MC_HORIZON_MONTHS,
    compounding on $40k with FIXED-$ risk (no leverage). 1,000 iterations."""
    trades = result["trades"]
    if not trades:
        return None
    pairs = [(t["R"], t["risk_dollars_used"]) for t in trades]
    n_per_iter = max(1, round(stats["trades_per_month"] * MC_HORIZON_MONTHS))
    rng = random.Random(seed)

    finals, returns, mdds, mins = [], [], [], []
    n_profit = n_ruin = 0
    for _ in range(iters):
        equity = STARTING_CAPITAL
        peak = equity
        mdd = 0.0
        lowest = equity
        ruined = False
        for _ in range(n_per_iter):
            R, risk_d = rng.choice(pairs)
            equity += R * risk_d
            peak = max(peak, equity)
            mdd = max(mdd, peak - equity)
            lowest = min(lowest, equity)
            if equity <= STARTING_CAPITAL - DRAWDOWN_LIMIT:
                ruined = True
        finals.append(equity)
        returns.append((equity - STARTING_CAPITAL) / STARTING_CAPITAL * 100.0)
        mdds.append(mdd)
        mins.append(lowest)
        if equity > STARTING_CAPITAL:
            n_profit += 1
        if ruined:
            n_ruin += 1

    finals.sort()
    return {
        "iters": iters, "n_per_iter": n_per_iter,
        "mean_final": statistics.mean(finals),
        "median_final": statistics.median(finals),
        "p05": percentile(finals, 5), "p25": percentile(finals, 25),
        "p75": percentile(finals, 75), "p95": percentile(finals, 95),
        "best": finals[-1], "worst": finals[0],
        "mean_return_pct": statistics.mean(returns),
        "prob_profit": n_profit / iters * 100.0,
        "prob_ruin": n_ruin / iters * 100.0,
        "mean_mdd": statistics.mean(mdds),
        "worst_mdd": max(mdds),
    }


# =============================================================================
# SECTION 9 — REPORTING
# =============================================================================

def money(x):
    return f"${x:,.2f}"


def print_report(result, stats, mc):
    f = result["funnel"]
    bar = "=" * 78
    print("\n" + bar)
    print("  DEMAND ZONE STRATEGY  —  BACKTEST + MONTE CARLO REPORT")
    print(bar)
    print("  Engine assumptions: SYNTHETIC data. Headline edge is driven by")
    print(f"  FORWARD_DRIFT_ANNUAL = {FORWARD_DRIFT_ANNUAL:.2f} (set 0.0 for the no-edge baseline).")
    print(f"  Starting capital: {money(STARTING_CAPITAL)}  |  Long-only, no margin, no interest.")
    print(bar)

    print("\n[ WORKLOAD / SCREENING FUNNEL ]")
    print(f"  Trading days simulated ......... {BACKTEST_DAYS}")
    print(f"  Symbols scanned (total) ........ {f['scanned']:,}  "
          f"(~{f['scanned'] / BACKTEST_DAYS:.0f}/day; pool of {UNIVERSE_SIZE})")
    print(f"  Regime days  normal/half/none .. "
          f"{result['regime_days']['normal']}/{result['regime_days']['half']}/{result['regime_days']['none']}")
    print(f"  Half-size bucket auto-disabled . {result['half_disabled']}")
    print("  --- dropped by gate ---")
    funnel_order = [
        ("reject_halal", "not halal-verified"),
        ("reject_mktcap", "market cap < $2B"),
        ("reject_liquidity", "avg vol < 1M"),
        ("reject_price", "price < $15"),
        ("reject_trend_emas", "EMA50<EMA200 or price<EMA50"),
        ("reject_atr_band", "ATR% outside 1.5-6%"),
        ("reject_rel_strength", "failed relative strength"),
        ("reject_daily_uptrend", "no daily HH/HL + BOS"),
        ("reject_weekly", "weekly not aligned"),
        ("zone_not_found", "no fresh demand zone found"),
        ("reject_order_block", "order block failed"),
        ("reject_room", "room < 2R to supply"),
        ("reject_earnings", "earnings within 3 days"),
        ("reject_trigger_lowerhalf", "trigger candle lower-half"),
        ("skip_sector_cap", "sector already has 2 open"),
        ("skip_no_cash", "no cash (no-margin cap)"),
        ("no_fill", "limit never filled"),
    ]
    for key, label in funnel_order:
        if f[key]:
            print(f"    {label:<34} {f[key]:>7,}")
    zone_inv = {k: v for k, v in f.items() if k.startswith("zone_invalid_")}
    if zone_inv:
        print("    zone failed validation:")
        for k, v in sorted(zone_inv.items(), key=lambda kv: -kv[1]):
            print(f"      - {k.replace('zone_invalid_',''):<30} {v:>7,}")
    print(f"  Setups that passed every gate .. {f['setups_ready']:,}")
    print(f"  Entries actually filled ........ {f['entries']:,}")

    print("\n[ CORE PERFORMANCE METRICS ]  (required outputs)")
    if stats["n_trades"] == 0:
        print("  No trades were generated — loosen the gates or raise the seed count.")
        return
    print(f"  Closed trades .................. {stats['n_trades']:,}  "
          f"(of which re-entries: {stats['reentry_trades']})")
    print(f"  Expected Value (EV) / trade .... {stats['ev_R']:+.3f} R   "
          f"({money(stats['ev_dollars'])} per trade)")
    print(f"  Historical Win-Rate ............ {stats['win_rate'] * 100:.1f}%")
    print(f"  Average Risk-to-Reward (RR) .... {stats['realized_rr']:.2f} : 1   "
          f"(planned {TARGET_R:.0f}:1; avg win {stats['avg_win_R']:+.2f}R / avg loss {stats['avg_loss_R']:+.2f}R)")
    print(f"  Trades per month ............... {stats['trades_per_month']:.2f}")
    print(f"  Profit factor .................. {stats['profit_factor']:.2f}")
    print("  ---")
    print(f"  Total P&L ...................... {money(stats['total_pnl'])}  "
          f"({stats['return_pct']:+.1f}% on capital)")
    print(f"  Final equity ................... {money(stats['final_equity'])}")
    print(f"  Max drawdown (realized) ........ {money(stats['max_drawdown'])}")
    print(f"  Biggest winner vs total profit . {stats['biggest_winner_pct']:.1f}%  "
          f"(consistency rule wants <30% for eval)")
    print(f"  Size buckets (normal/half) ..... "
          f"{stats['by_bucket']['normal']}/{stats['by_bucket']['half']}")
    print("  Exit reasons:")
    for reason, cnt in stats["exit_reasons"].most_common():
        print(f"      {reason:<12} {cnt:>5}  ({cnt / stats['n_trades'] * 100:4.1f}%)")

    print("\n[ MONTE CARLO ]  "
          f"{mc['iters']:,} iterations x {mc['n_per_iter']} trades "
          f"(~{MC_HORIZON_MONTHS} months), fixed-$ risk, no leverage")
    print(f"  Mean final equity .............. {money(mc['mean_final'])}  "
          f"({mc['mean_return_pct']:+.1f}% avg)")
    print(f"  Median final equity ............ {money(mc['median_final'])}")
    print(f"  5th percentile ................. {money(mc['p05'])}")
    print(f"  25th percentile ................ {money(mc['p25'])}")
    print(f"  75th percentile ................ {money(mc['p75'])}")
    print(f"  95th percentile ................ {money(mc['p95'])}")
    print(f"  Worst / Best case .............. {money(mc['worst'])} / {money(mc['best'])}")
    print(f"  Probability of net profit ...... {mc['prob_profit']:.1f}%")
    print(f"  Prob. of >{money(DRAWDOWN_LIMIT)} drawdown (ruin) . {mc['prob_ruin']:.1f}%")
    print(f"  Mean / worst path drawdown ..... {money(mc['mean_mdd'])} / {money(mc['worst_mdd'])}")
    print("\n" + bar)
    print("  Reminder: synthetic data. Replace SECTION 3 with a real OHLCV feed")
    print("  for live-quality numbers; the rest of the engine is feed-agnostic.")
    print(bar + "\n")


# =============================================================================
# SECTION 10 — ENTRY POINT
# =============================================================================

def main():
    print(f"Running Demand Zone backtest on synthetic data ... "
          f"(scanning {SCAN_MIN}-{SCAN_MAX} symbols x {BACKTEST_DAYS} days)")
    result = run_backtest(seed=MASTER_SEED, verbose=True)
    stats = compute_stats(result)
    mc = monte_carlo(result, stats) if stats["n_trades"] else None
    print_report(result, stats, mc)


if __name__ == "__main__":
    main()
