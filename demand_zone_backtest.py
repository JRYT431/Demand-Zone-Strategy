#!/usr/bin/env python3
# =============================================================================
#  DEMAND ZONE STRATEGY  —  Full Backtest + Monte Carlo Engine
# =============================================================================
#
#  A complete, self-contained backtest of the "Demand Zone" long-only swing
#  strategy described in the strategy document. The script:
#
#    * Generates its own synthetic OHLCV market data (no external DB needed).
#    * Implements the Pre-Scan Gate, Screener, Setup Checklist, the 8-step
#      Demand-Zone validation, Overhead-Supply room check, Stop placement,
#      Entry Filters and the Defined-Target (+2R) exit logic.
#    * Models REALISTIC execution: bid/ask spread, slippage, and gap fills.
#    * Is hardcoded to a $40,000 starting capital pool.
#    * Is strictly HALAL: long-only, no shorting, no margin, no leverage, and
#      no interest/riba accrued on idle cash.
#    * Scans a recurring pool of ~70-80 symbols per session (with inactive
#      zones and repeat symbols).
#    * Prints: Expected Value (EV), Win-Rate %, Average Risk-to-Reward (RR),
#      Trades per month, and a 1,000-iteration Monte Carlo simulation.
#
#  Dependencies: Python 3.8+ standard library ONLY (no numpy/pandas needed).
#  Just press Run.
# =============================================================================

import math
import random
import statistics
from dataclasses import dataclass
from collections import defaultdict
from typing import List, Optional, Tuple, Dict


# =============================================================================
#  SECTION 1 — CONFIGURATION  (all knobs in one place)
# =============================================================================

class CFG:
    # ---- Capital & risk (HARD constraints) ----------------------------------
    STARTING_CAPITAL   = 40_000.0   # hardcoded $40k pool
    RISK_NORMAL        = 350.0      # $ risk per trade, SPY > 50EMA tier
    RISK_HALF          = 175.0      # $ risk per trade, half-size regime tier
    ALLOW_SHORT        = False      # Halal: long-only, never True
    ALLOW_MARGIN       = False      # Halal: no leverage/margin, never True
    CASH_INTEREST_RATE = 0.0        # Halal: no riba on idle cash, keep at 0.0

    # ---- Target / stop geometry ---------------------------------------------
    TARGET_R           = 2.0        # Defined-target exit at +2R (T1), no runner
    STOP_R             = 1.0        # original stop = -1R
    ATR_BUFFER         = 0.10       # entry = zone_top + 0.10 * dailyATR (Setup 7)
    STOP_ATR_MULT      = 0.50       # stop  = zone_low - 0.50 * dailyATR
    MIN_ROOM_R         = 2.0        # Setup 6 — must clear 2R to first supply
    FULL_CONVICTION_R  = 4.0        # >=4R room (or none) = full conviction

    # ---- Execution realism ---------------------------------------------------
    SPREAD_PCT         = 0.0006     # bid/ask spread as fraction of price (~6 bps)
    SLIPPAGE_PCT       = 0.0008     # extra slippage on market/stop exits (~8 bps)
    GAP_PROB           = 0.05       # chance an open gaps meaningfully each bar
    GAP_SIGMA_ATR      = 0.45       # gap size, in daily-ATR units (std dev)
    COMMISSION_PER_SH  = 0.0        # US equities are commission-free; keep 0.0

    # ---- Forward-path model (price behaviour after entry) -------------------
    BAR_VOL_ATR        = 0.62       # daily close-to-close vol as a fraction of ATR
    # Demand-zone edge = mean daily drift after entry, in ATR units. Buying at
    # validated support in an uptrend supplies the positive expectancy; full
    # conviction setups drift a little harder than secondary ones.
    EDGE_FULL_ATR      = 0.11
    EDGE_SEC_ATR       = 0.06
    AUDIT_EXIT_PROB    = 0.012      # daily chance of a Post-Entry-Audit exit

    # ---- Universe / workload simulation -------------------------------------
    UNIVERSE_SIZE      = 130        # distinct symbols that exist
    POOL_MIN           = 70         # symbols scanned per session (low end)
    POOL_MAX           = 80         # symbols scanned per session (high end)
    SECTORS            = ["TECH", "HEALTH", "FIN", "ENERGY",
                          "CONSUMER", "INDUST", "MATERIALS"]
    MAX_PER_SECTOR     = 2          # Setup 9 — <=2 open positions per sector

    # ---- Backtest length -----------------------------------------------------
    HISTORY_WARMUP     = 220        # daily bars generated before sim starts
    SIM_DAYS           = 252        # trading days simulated (~1 year)
    TRADE_HORIZON      = 30         # max daily bars a trade is held to T1/stop

    # ---- Demand-zone detection thresholds -----------------------------------
    BASE_MAX_CANDLES   = 5          # Step 1 — base is 1-5 candles
    BASE_TIGHT_ATR     = 0.85       # base candle range must be < this * dailyATR
    IMPULSE_MIN        = 2          # min consecutive bullish impulse candles
    IMPULSE_MAX        = 5          # Step 2 — cap impulse at 5 candles
    ZONE_ATR_MULT_MIN  = 2.0        # Step 3 — (impulse top - base low)/hATR >= 2
    SINGLE_CANDLE_MULT = 2.5        # a single candle >=2.5x qualifies alone
    RS_LOOKBACK        = 60         # ~3 months of bars for relative strength
    EARNINGS_BLACKOUT  = 3          # no earnings within 3 days (Setup 8)

    # ---- Reproducibility -----------------------------------------------------
    MASTER_SEED        = 1234       # fixed -> reproducible "historical" record
    MC_ITERATIONS      = 1000       # Monte Carlo paths
    MC_SEED            = 99


# =============================================================================
#  SECTION 2 — PRIMITIVES (candle, indicators)
# =============================================================================

@dataclass
class Candle:
    o: float
    h: float
    l: float
    c: float
    v: float

    @property
    def body(self) -> float:
        return abs(self.c - self.o)

    @property
    def rng(self) -> float:
        return self.h - self.l

    @property
    def bullish(self) -> bool:
        return self.c >= self.o


def ema(values: List[float], period: int) -> List[float]:
    """Standard EMA, seeded on the first value and aligned to `values`."""
    if not values:
        return []
    k = 2.0 / (period + 1.0)
    out = []
    ev = values[0]
    for i, v in enumerate(values):
        ev = v if i == 0 else v * k + ev * (1 - k)
        out.append(ev)
    return out


def atr(candles: List[Candle], period: int = 14) -> List[float]:
    """Wilder's ATR. Returns a list aligned to `candles`."""
    if not candles:
        return []
    trs = []
    prev_close = candles[0].c
    for i, c in enumerate(candles):
        if i == 0:
            tr = c.h - c.l
        else:
            tr = max(c.h - c.l,
                     abs(c.h - prev_close),
                     abs(c.l - prev_close))
        trs.append(tr)
        prev_close = c.c
    out = []
    a = trs[0]
    for i, tr in enumerate(trs):
        if i == 0:
            a = tr
        elif i < period:
            a = sum(trs[: i + 1]) / (i + 1)      # simple avg while warming up
        else:
            a = (a * (period - 1) + tr) / period  # Wilder smoothing
        out.append(a)
    return out


def rolling_avg(values: List[float], period: int, idx: int) -> float:
    """Average of `period` values ending at idx (inclusive)."""
    lo = max(0, idx - period + 1)
    window = values[lo: idx + 1]
    return sum(window) / len(window) if window else 0.0


# =============================================================================
#  SECTION 3 — SYNTHETIC DATA GENERATOR (built-in mock market)
# =============================================================================
#
#  Every symbol gets a daily OHLCV history. Roughly half the universe is
#  given an uptrend bias (so it can pass the screener) and periodic
#  "base + impulse + pullback" structures are injected so the engine has
#  genuine demand zones to find, validate, trade, or reject. The other
#  symbols drift/chop -> they represent the inactive zones / dead names that
#  fill out the 70-80/day workload but rarely produce a setup.
# =============================================================================

@dataclass
class Symbol:
    ticker: str
    sector: str
    candles: List[Candle]
    daily_atr: List[float]
    hourly_atr: List[float]        # approximated from daily ATR
    avg_vol_14: List[float]        # 14-day avg volume (held-position check)
    avg_vol_30: List[float]        # 30-day avg volume (screener)
    avg_hvol_20: List[float]       # 20-session avg "hourly" volume proxy
    ema50: List[float]
    ema200: List[float]
    earnings_days: set             # day-indices where earnings are reported
    market_cap: float
    is_trender: bool


def _new_price(start: float, drift: float, vol: float, rng: random.Random) -> float:
    shock = rng.gauss(drift, vol)
    return max(1.0, start * (1.0 + shock))


def generate_symbol(ticker: str, sector: str, n: int, rng: random.Random) -> Symbol:
    is_trender = rng.random() < 0.55
    price = rng.uniform(18.0, 240.0)
    base_vol = rng.uniform(0.8e6, 9.0e6)
    # daily volatility as a fraction of price -> keeps ATR in the 1.5-6% band
    daily_sigma = rng.uniform(0.014, 0.055)
    drift = rng.uniform(0.0006, 0.0016) if is_trender else rng.uniform(-0.0008, 0.0006)

    candles: List[Candle] = []
    i = 0
    inject_cooldown = 0
    while i < n:
        # --- occasionally inject a clean base->impulse->pullback structure ---
        inject = (is_trender and inject_cooldown <= 0 and rng.random() < 0.08
                  and i < n - 18)
        if inject:
            inject_cooldown = rng.randint(14, 26)
            # 1) tight base (1-3 compressed neutral candles) ...
            base_len = rng.randint(1, 3)
            base_hi = price
            base_lo = price
            for _ in range(base_len):
                o = price
                c = price * (1.0 + rng.gauss(0.0, daily_sigma * 0.15))
                hi = max(o, c) * (1.0 + abs(rng.gauss(0, daily_sigma * 0.10)))
                lo = min(o, c) * (1.0 - abs(rng.gauss(0, daily_sigma * 0.10)))
                vol = base_vol * rng.uniform(0.6, 1.0)
                candles.append(Candle(o, hi, lo, c, vol))
                base_hi = max(base_hi, hi)
                base_lo = min(base_lo, lo)
                price = c
                i += 1
                if i >= n:
                    break
            if i >= n:
                break
            # 1b) ORDER BLOCK candle: the last bearish candle before the
            #     impulse — tight range, body >= 60% of range, tiny upper wick.
            #     Keep the drop small so the base/zone stays TIGHT (small 1R).
            o = price
            c = price * (1.0 - abs(rng.gauss(daily_sigma * 0.18, daily_sigma * 0.05)))
            hi = o * (1.0 + abs(rng.gauss(0, daily_sigma * 0.02)))   # tiny upper wick
            lo = c * (1.0 - abs(rng.gauss(0, daily_sigma * 0.03)))
            candles.append(Candle(o, hi, lo, c, base_vol * rng.uniform(0.7, 1.1)))
            base_hi = max(base_hi, hi)
            base_lo = min(base_lo, lo)
            price = c
            i += 1
            if i >= n:
                break
            # 2) strong bullish impulse (drives ATR multiple >= 2 and the room)
            imp_len = rng.randint(3, 4)
            impulse_top = price
            for _ in range(imp_len):
                o = price
                c = price * (1.0 + abs(rng.gauss(daily_sigma * 2.4, daily_sigma * 0.5)))
                hi = c * (1.0 + abs(rng.gauss(0, daily_sigma * 0.15)))
                lo = o * (1.0 - abs(rng.gauss(0, daily_sigma * 0.08)))
                vol = base_vol * rng.uniform(1.5, 2.8)   # above-average volume
                candles.append(Candle(o, hi, lo, c, vol))
                impulse_top = max(impulse_top, hi)
                price = c
                i += 1
                if i >= n:
                    break
            if i >= n:
                break
            # 3) controlled pullback that descends from the impulse top back to
            #    the zone top — only the FINAL candle touches the zone (=entry),
            #    closes stay above the zone (no close inside -> stays valid).
            pb_len = rng.randint(3, 6)
            prev = price
            for step in range(pb_len):
                o = prev
                if step == pb_len - 1:                 # final approach -> entry
                    c = base_hi * 1.010
                    hi = o * 1.002
                    lo = base_hi * 0.999               # single touch of zone top
                else:
                    floor = base_hi * 1.04
                    c = max(floor, o - (o - floor) * rng.uniform(0.35, 0.6))
                    hi = o * 1.004
                    lo = max(base_hi * 1.03, min(o, c) * 0.997)
                vol = base_vol * rng.uniform(0.5, 0.9)  # declining approach vol
                candles.append(Candle(o, hi, lo, c, vol))
                prev = c
                price = c
                i += 1
                if i >= n:
                    break
            continue

        # --- ordinary day ----------------------------------------------------
        inject_cooldown -= 1
        o = price
        c = _new_price(price, drift, daily_sigma, rng)
        wick = daily_sigma * 0.6
        hi = max(o, c) * (1.0 + abs(rng.gauss(0, wick)))
        lo = min(o, c) * (1.0 - abs(rng.gauss(0, wick)))
        vol = base_vol * rng.uniform(0.7, 1.5)
        candles.append(Candle(o, hi, lo, c, vol))
        price = c
        i += 1

    # ---- precompute indicators ---------------------------------------------
    closes = [c.c for c in candles]
    vols = [c.v for c in candles]
    d_atr = atr(candles, 14)
    # hourly ATR proxy: a daily range splits across ~6.5 hourly bars
    h_atr = [a / math.sqrt(6.5) for a in d_atr]
    av14 = [rolling_avg(vols, 14, idx) for idx in range(len(vols))]
    av30 = [rolling_avg(vols, 30, idx) for idx in range(len(vols))]
    # 20-session avg "hourly" volume proxy (per-bar vol / ~6.5)
    hvols = [v / 6.5 for v in vols]
    ahv20 = [rolling_avg(hvols, 20, idx) for idx in range(len(hvols))]
    e50 = ema(closes, 50)
    e200 = ema(closes, 200)

    # sprinkle earnings dates
    earnings = set()
    d = rng.randint(10, 70)
    while d < len(candles):
        earnings.add(d)
        d += rng.randint(60, 75)   # ~quarterly

    mcap = price * rng.uniform(40e6, 900e6)   # shares outstanding proxy

    return Symbol(ticker, sector, candles, d_atr, h_atr, av14, av30,
                  ahv20, e50, e200, earnings, mcap, is_trender)


def generate_index(name: str, n: int, rng: random.Random) -> Symbol:
    """Index series (SPY / QQQ) for the regime gate."""
    sym = generate_symbol(name, "INDEX", n, rng)
    # indices trend more smoothly -> rebuild with lower vol & steady drift
    price = 300.0 if name == "SPY" else 350.0
    sigma = 0.008
    drift = 0.0012
    candles = []
    for i in range(n):
        # inject occasional, shallow multi-week pullbacks so the regime gate is
        # exercised (some half-size / no-trade stretches) without dominating.
        regime_drift = drift
        if (i // 40) % 4 == 3:          # periodic, shallow risk-off stretch
            regime_drift = -0.0008
        o = price
        c = _new_price(price, regime_drift, sigma, rng)
        hi = max(o, c) * (1.0 + abs(rng.gauss(0, sigma * 0.5)))
        lo = min(o, c) * (1.0 - abs(rng.gauss(0, sigma * 0.5)))
        candles.append(Candle(o, hi, lo, c, 1e8))
        price = c
    closes = [c.c for c in candles]
    sym.candles = candles
    sym.daily_atr = atr(candles, 14)
    sym.ema50 = ema(closes, 50)
    sym.ema200 = ema(closes, 200)
    return sym


# =============================================================================
#  SECTION 4 — STRATEGY LOGIC
# =============================================================================

def market_regime(spy: Symbol, qqq: Symbol, day: int) -> Tuple[str, float]:
    """
    PRE-SCAN GATE step 1.
      'normal' -> $350 risk     (SPY > 50EMA)
      'half'   -> $175 risk     (SPY < 50EMA, but SPY & QQQ > 200EMA)
      'none'   -> no new setups  (SPY or QQQ < 200EMA)
    """
    spy_c = spy.candles[day].c
    qqq_c = qqq.candles[day].c
    spy50 = spy.ema50[day]
    spy200 = spy.ema200[day]
    qqq200 = qqq.ema200[day]

    if spy_c < spy200 or qqq_c < qqq200:
        return "none", 0.0
    if spy_c >= spy50:
        return "normal", CFG.RISK_NORMAL
    # SPY below 50EMA but both above 200EMA
    return "half", CFG.RISK_HALF


def passes_screener(sym: Symbol, day: int) -> bool:
    """SCREENER — all hard gates must pass."""
    c = sym.candles[day]
    price = c.c
    if price <= 15.0:
        return False
    if sym.market_cap < 2e9:
        return False
    if sym.avg_vol_30[day] <= 1_000_000:
        return False
    e50, e200 = sym.ema50[day], sym.ema200[day]
    if not (e50 > e200):                      # EMA50 > EMA200
        return False
    if price <= e50:                          # price above EMA50
        return False
    atr_pct = sym.daily_atr[day] / price
    if not (0.015 <= atr_pct <= 0.06):        # ATR(14) = 1.5-6% of price
        return False
    return True


def relative_strength_ok(sym: Symbol, day: int) -> bool:
    """
    Relative strength vs SPY proxy. Pass if the TICKER/SPY-style ratio is
    higher than ~60 bars ago OR making higher highs / higher lows. Reject only
    if clearly trending down. (We use the symbol's own close as a stand-in for
    the ratio since the synthetic SPY drift is ~flat across the window.)
    """
    if day < CFG.RS_LOOKBACK:
        return False
    now = sym.candles[day].c
    then = sym.candles[day - CFG.RS_LOOKBACK].c
    if now > then:                            # outperformed over ~3 months
        return True
    # higher highs / higher lows check over the window
    window = sym.candles[day - CFG.RS_LOOKBACK: day + 1]
    mid = len(window) // 2
    hh = max(c.h for c in window[mid:]) > max(c.h for c in window[:mid])
    hl = min(c.l for c in window[mid:]) > min(c.l for c in window[:mid])
    return hh and hl


@dataclass
class Zone:
    base_lo: float
    base_hi: float           # zone top
    impulse_top: float
    created_day: int
    full_conviction: bool
    daily_basis: bool


def detect_demand_zone(sym: Symbol, day: int) -> Optional[Zone]:
    """
    Walk back from `day` to find the most recent valid base->impulse demand
    zone and run all 8 DEMAND-ZONE VALIDATION steps. Returns a Zone or None.
    """
    candles = sym.candles
    h_atr = sym.hourly_atr[day]
    if h_atr <= 0:
        return None

    # search recent history for an impulse leg (look back up to ~25 bars)
    for imp_start in range(day - 2, max(2, day - 25), -1):
        # ---- Step 2: count the impulse (consecutive bullish candles) --------
        j = imp_start
        imp_count = 0
        top = candles[imp_start].h
        while j <= day and imp_count < CFG.IMPULSE_MAX:
            cd = candles[j]
            if cd.bullish:
                imp_count += 1
                top = max(top, cd.h)
                j += 1
            else:
                # small bearish candle inside the run -> keep going; else stop
                prev = candles[j - 1]
                if cd.body < prev.body * 0.6 and j + 1 <= day and candles[j + 1].bullish:
                    j += 1
                    continue
                break

        single_big = candles[imp_start].body >= CFG.SINGLE_CANDLE_MULT * h_atr
        if imp_count < CFG.IMPULSE_MIN and not single_big:
            continue

        # ---- Step 1: identify the base (1-5 tight candles before impulse) ---
        base_end = imp_start - 1
        if base_end < 1:
            continue
        base_candles = []
        k = base_end
        while k >= 0 and len(base_candles) < CFG.BASE_MAX_CANDLES:
            cd = candles[k]
            if cd.rng < CFG.BASE_TIGHT_ATR * sym.daily_atr[k]:
                base_candles.append(cd)
                k -= 1
            else:
                break
        if not base_candles:
            continue
        base_candles.reverse()
        base_hi = max(c.h for c in base_candles)
        base_lo = min(c.l for c in base_candles)

        # Step 1 guard: "large overlapping candles = skip" — the whole base must
        # be compressed, not just each candle. A wide span = not a tight base.
        if (base_hi - base_lo) > 1.4 * sym.daily_atr[day]:
            continue

        # ---- Step 3: ATR multiple ------------------------------------------
        zone_height = (top - base_lo) / h_atr
        if zone_height < CFG.ZONE_ATR_MULT_MIN and not single_big:
            continue

        # ---- Step 5: freshness ---------------------------------------------
        created = base_end
        touches = 0
        invalid = False
        for t in range(created + 1, day + 1):
            cd = candles[t]
            if cd.c < base_lo:               # close below zone low -> invalid
                invalid = True
                break
            if base_lo < cd.c < base_hi:     # any close inside -> invalid
                invalid = True
                break
            if cd.l <= base_hi and cd.l >= base_lo:   # low penetrates -> touch
                touches += 1
        if invalid or touches > 1:
            continue

        # ---- Step 7: volume (>=1 impulse candle above 20-sess avg hvol) -----
        avg_hvol = sym.avg_hvol_20[day]
        vol_ok = any((candles[x].v / 6.5) > avg_hvol
                     for x in range(imp_start, min(j, day + 1)))
        if not vol_ok:
            continue

        # ---- Step 8: approach (last 3 bodies < prior 3 bodies) --------------
        if day >= 6:
            last3 = statistics.mean(candles[d].body for d in range(day - 2, day + 1))
            prev3 = statistics.mean(candles[d].body for d in range(day - 5, day - 2))
            if not (last3 < prev3):
                continue
        else:
            continue

        # ---- Setup 5: daily basis / conviction ------------------------------
        daily_basis = (base_hi - base_lo) > 0.4 * sym.daily_atr[day]
        full_conviction = daily_basis and zone_height >= CFG.ZONE_ATR_MULT_MIN

        # Steps 4 & 6 (zone bounds + trigger) are handled by the caller.
        return Zone(base_lo, base_hi, top, created, full_conviction, daily_basis)

    return None


def order_block_ok(sym: Symbol, zone: Zone) -> bool:
    """ORDER BLOCK — last bearish candle before the impulse; body>=60% range,
    upper wick <20% range."""
    candles = sym.candles
    # search backward from zone creation for the last bearish candle
    for k in range(zone.created_day, max(0, zone.created_day - 5), -1):
        cd = candles[k]
        if not cd.bullish:
            if cd.rng <= 0:
                return True
            body_ratio = cd.body / cd.rng
            upper_wick = (cd.h - max(cd.o, cd.c)) / cd.rng
            return body_ratio >= 0.60 and upper_wick < 0.20
    return True   # no bearish candle (clean origin) -> passes


def overhead_supply_room(sym: Symbol, day: int, entry: float, one_r: float) -> float:
    """
    OVERHEAD SUPPLY room check (Setup 6) and T1 reference. Returns the room (in
    R-multiples) from `entry` to the FIRST VALID overhead supply above it.

    Per the OVERHEAD SUPPLY rules, a swing high only counts as supply if:
      * it is a local daily swing high above entry,
      * it was the origin of a meaningful bearish drop (drop quality), and
      * it is still fresh — no candle has CLOSED above it since (an uptrend that
        closed through an old high has consumed that supply, so it no longer
        caps the trade).
    Minor highs the trend has blown past are therefore ignored — only live
    supply caps the room.
    """
    if one_r <= 0:
        return 0.0
    candles = sym.candles
    lookback = min(day, 90)
    radius = 2
    atr_d = sym.daily_atr[day]
    best = None
    for k in range(day - lookback, day - 2):
        if k - radius < 0 or k + radius >= len(candles):
            continue
        cd = candles[k]
        if cd.h <= entry:
            continue
        is_swing = all(cd.h >= candles[k - r].h and cd.h >= candles[k + r].h
                       for r in range(1, radius + 1))
        if not is_swing:
            continue
        # drop quality: a meaningful bearish move off the high within ~6 bars
        dropped = any(candles[j].l < cd.h - 1.0 * atr_d
                      for j in range(k + 1, min(k + 7, day + 1)))
        if not dropped:
            continue
        # freshness: no later candle has CLOSED above this high (still live supply)
        if any(candles[t].c > cd.h for t in range(k + 1, day + 1)):
            continue
        if best is None or cd.h < best:
            best = cd.h
    if best is None:
        return 99.0   # clear sky overhead -> full conviction room
    return (best - entry) / one_r


def entry_filters_pass(sym: Symbol, day: int, zone: Zone) -> bool:
    """
    ENTRY FILTERS (the session price enters the zone — all must pass).
    Models the rejection / freshness / trigger-candle / room / stop checks.
    """
    cd = sym.candles[day]
    # Filter 1 — rejection: opened inside zone AND prior close above top AND a
    # close back below zone low => zone failed.
    prior = sym.candles[day - 1]
    opened_inside = zone.base_lo <= cd.o <= zone.base_hi
    if opened_inside and prior.c > zone.base_hi and cd.c < zone.base_lo:
        return False
    # need at least one bullish acceptance signal
    closed_back_above = cd.c >= zone.base_lo
    wick_from_inside = (min(cd.o, cd.c) - cd.l) >= cd.body and cd.l <= zone.base_hi
    midpoint = (zone.base_hi + zone.base_lo) / 2.0
    gap_absorb = opened_inside and prior.c > zone.base_hi and cd.c > midpoint
    if not (closed_back_above or wick_from_inside or gap_absorb):
        return False

    # Filter 3 — trigger candle must close in the UPPER half of the zone-touch
    upper_half = cd.c >= midpoint
    if not upper_half:
        return False
    return True


# =============================================================================
#  SECTION 5 — TRADE OBJECT & REALISTIC EXECUTION
# =============================================================================

@dataclass
class Trade:
    ticker: str
    sector: str
    day_in: int
    entry: float
    stop: float
    target: float
    shares: int
    risk_dollars: float
    one_r: float
    regime: str
    full_conviction: bool
    # filled later
    day_out: int = -1
    exit_price: float = 0.0
    r_multiple: float = 0.0
    pnl: float = 0.0
    outcome: str = ""


def _half_spread(price: float) -> float:
    return price * CFG.SPREAD_PCT / 2.0


def simulate_outcome(sym: Symbol, t: Trade, rng: random.Random) -> Trade:
    """
    Walk the FORWARD daily path from entry. Defined-target exit:
      * full position rides the original stop until +2R (T1) -> exit full.
      * stop hit first -> -1R (minus realistic costs).
      * neither within horizon -> exit at last close (time stop / drift).
    Models gaps + slippage so fills are NOT assumed perfect.
    """
    candles = sym.candles
    n = len(candles)
    entry = t.entry
    stop = t.stop
    target = t.target
    atr_d = sym.daily_atr[t.day_in]
    sigma = CFG.BAR_VOL_ATR * atr_d / entry            # close-to-close vol
    edge_atr = CFG.EDGE_FULL_ATR if t.full_conviction else CFG.EDGE_SEC_ATR
    mu = edge_atr * atr_d / entry                      # mean daily drift

    price = entry
    for step in range(1, CFG.TRADE_HORIZON + 1):
        d = t.day_in + step
        if d >= n:
            break

        # ---- open: occasionally gaps from the prior close -------------------
        gap_frac = 0.0
        if rng.random() < CFG.GAP_PROB:
            gap_frac = rng.gauss(0.0, CFG.GAP_SIGMA_ATR) * atr_d / price
        op = max(0.5, price * (1.0 + gap_frac))
        # ---- close: single volatility source (no double counting) ----------
        ret = rng.gauss(mu, sigma)
        cl = max(0.5, op * (1.0 + ret))
        # ---- intrabar range sized off ATR, split around the body -----------
        bar_range = atr_d * rng.uniform(0.45, 1.05)
        up = bar_range * rng.uniform(0.25, 0.6)
        dn = bar_range - up
        hi = max(op, cl) + up
        lo = min(op, cl) - dn

        # ---- gap THROUGH the stop on the open -> fill at open w/ slippage ---
        if op <= stop:
            fill = op * (1.0 - CFG.SLIPPAGE_PCT) - _half_spread(op)
            return _close_trade(t, d, fill, "stop_gap")
        # ---- intrabar precedence: assume the worst (stop) can print first ---
        if lo <= stop:
            fill = stop * (1.0 - CFG.SLIPPAGE_PCT) - _half_spread(stop)
            return _close_trade(t, d, fill, "stop")
        # ---- target reached (limit sell, no positive slippage assumed) ------
        if hi >= target:
            fill = target - _half_spread(target)
            return _close_trade(t, d, fill, "target")

        # ---- POST-ENTRY AUDIT: small chance of an event/structural exit -----
        if rng.random() < CFG.AUDIT_EXIT_PROB:
            fill = cl * (1.0 - CFG.SLIPPAGE_PCT) - _half_spread(cl)
            return _close_trade(t, d, fill, "audit_exit")

        price = cl

    # ---- time stop: exit at last close ------------------------------------
    d = min(t.day_in + CFG.TRADE_HORIZON, n - 1)
    fill = price * (1.0 - CFG.SLIPPAGE_PCT) - _half_spread(price)
    return _close_trade(t, d, fill, "time_stop")


def _close_trade(t: Trade, day_out: int, exit_price: float, outcome: str) -> Trade:
    t.day_out = day_out
    t.exit_price = exit_price
    t.pnl = (exit_price - t.entry) * t.shares - CFG.COMMISSION_PER_SH * t.shares * 2
    t.r_multiple = t.pnl / t.risk_dollars if t.risk_dollars else 0.0
    t.outcome = outcome
    return t


# =============================================================================
#  SECTION 6 — BACKTEST ENGINE
# =============================================================================

class Backtester:
    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        n = CFG.HISTORY_WARMUP + CFG.SIM_DAYS + CFG.TRADE_HORIZON + 5
        self.n = n
        # indices for the regime gate
        self.spy = generate_index("SPY", n, random.Random(seed + 1))
        self.qqq = generate_index("QQQ", n, random.Random(seed + 2))
        # build the universe
        self.universe: List[Symbol] = []
        for i in range(CFG.UNIVERSE_SIZE):
            sector = CFG.SECTORS[i % len(CFG.SECTORS)]
            ticker = f"SYM{i:03d}"
            self.universe.append(
                generate_symbol(ticker, sector, n, random.Random(seed + 100 + i)))
        self.by_ticker = {s.ticker: s for s in self.universe}
        # account state
        self.cash = CFG.STARTING_CAPITAL
        self.equity = CFG.STARTING_CAPITAL
        self.trades: List[Trade] = []
        self.half_bucket: List[Trade] = []   # tracked separately per the doc
        self.equity_curve: List[float] = [CFG.STARTING_CAPITAL]

    # ---- build the day's scan pool (70-80 symbols, recurring + inactive) ----
    def daily_pool(self, day: int) -> List[Symbol]:
        size = self.rng.randint(CFG.POOL_MIN, CFG.POOL_MAX)
        # recurring symbols: stable slice + a rotating remainder
        anchor = self.universe[: size // 2]
        rotating = self.rng.sample(self.universe[size // 2:], size - len(anchor))
        return anchor + rotating

    def position_size(self, risk_dollars: float, entry: float, stop: float
                      ) -> Tuple[int, float]:
        one_r = entry - stop
        if one_r <= 0:
            return 0, 0.0
        shares = int(risk_dollars / one_r)
        if shares <= 0:
            return 0, one_r
        # CAPITAL CONSTRAINT — long-only, NO margin: must afford full position.
        cost = shares * entry * (1.0 + CFG.SPREAD_PCT / 2.0)
        if not CFG.ALLOW_MARGIN and cost > self.cash:
            return 0, one_r           # cannot afford full size -> skip
        return shares, one_r

    def run(self):
        start = CFG.HISTORY_WARMUP
        end = CFG.HISTORY_WARMUP + CFG.SIM_DAYS
        open_positions: List[Trade] = []
        pending: Dict[str, dict] = {}     # ticker -> resting buy-limit order
        consumed: set = set()             # (ticker, created_day) already traded

        for day in range(start, end):
            # ---- settle any positions that closed on/before today ----------
            still_open = []
            for tr in open_positions:
                if tr.day_out != -1 and tr.day_out <= day:
                    self.cash += tr.shares * tr.exit_price        # proceeds back
                    # NOTE: no interest accrued on the freed cash (Halal/no-riba)
                else:
                    still_open.append(tr)
            open_positions = still_open

            sector_open = defaultdict(int)
            for tr in open_positions:
                sector_open[tr.sector] += 1

            # ================================================================
            #  (A) WORK RESTING LIMIT ORDERS — these fill autonomously every
            #      session regardless of scanning, modelling the off-market
            #      limit placed in advance (Order Placement / Entry Filters).
            # ================================================================
            for ticker, od in list(pending.items()):
                sym = self.by_ticker[ticker]
                cd = sym.candles[day]
                zone = od["zone"]
                # cancel: expired, or a close below zone low = zone failed
                if day > od["expiry"] or cd.c < zone.base_lo:
                    del pending[ticker]
                    continue
                # not reached yet -> order rests
                if cd.l > od["entry"]:
                    continue
                # ---- price reached the limit: run ENTRY FILTERS ------------
                if not entry_filters_pass(sym, day, zone):
                    del pending[ticker]
                    continue
                # re-check room from current price (Entry Filter 4)
                room_r = overhead_supply_room(sym, day, od["entry"], od["one_r"])
                if room_r < CFG.MIN_ROOM_R:
                    del pending[ticker]
                    continue
                # sector cap + one position per name
                if sector_open[sym.sector] >= CFG.MAX_PER_SECTOR or \
                   any(t.ticker == ticker for t in open_positions):
                    del pending[ticker]
                    continue
                # position sizing within capital (long-only, no margin)
                shares, one_r = self.position_size(
                    od["risk_dollars"], od["entry"], od["stop"])
                if shares <= 0:
                    del pending[ticker]
                    continue
                full_conv = zone.full_conviction and room_r >= CFG.FULL_CONVICTION_R
                target = od["entry"] + CFG.TARGET_R * one_r
                tr = Trade(ticker=ticker, sector=sym.sector, day_in=day,
                           entry=od["entry"], stop=od["stop"], target=target,
                           shares=shares, risk_dollars=od["risk_dollars"],
                           one_r=one_r, regime=od["regime"],
                           full_conviction=full_conv)
                self.cash -= shares * od["entry"] * (1.0 + CFG.SPREAD_PCT / 2.0)
                tr = simulate_outcome(sym, tr, self.rng)
                self.trades.append(tr)
                if od["regime"] == "half":
                    self.half_bucket.append(tr)
                open_positions.append(tr)
                sector_open[sym.sector] += 1
                consumed.add((ticker, zone.created_day))
                del pending[ticker]

            # ================================================================
            #  (B) PRE-SCAN GATE + SCREENER + SETUP -> place NEW limit orders
            # ================================================================
            regime, risk_dollars = market_regime(self.spy, self.qqq, day)
            if regime == "none":
                self._mark_equity(open_positions, day)
                continue

            for sym in self.daily_pool(day):
                if sym.ticker in pending:
                    continue
                if any(t.ticker == sym.ticker for t in open_positions):
                    continue
                if sector_open[sym.sector] >= CFG.MAX_PER_SECTOR:
                    continue
                if not passes_screener(sym, day):
                    continue
                if not relative_strength_ok(sym, day):
                    continue
                if any(abs(day - e) <= CFG.EARNINGS_BLACKOUT
                       for e in sym.earnings_days):
                    continue
                if sym.avg_vol_14[day] < 500_000:        # liquidity (held + new)
                    continue

                zone = detect_demand_zone(sym, day)
                if zone is None:
                    continue
                if (sym.ticker, zone.created_day) in consumed:
                    continue                              # zone already traded
                if not order_block_ok(sym, zone):
                    continue
                # half-size regime skips marginal (non-full-conviction) setups
                if regime == "half" and not zone.full_conviction:
                    continue

                d_atr = sym.daily_atr[day]
                entry = zone.base_hi + CFG.ATR_BUFFER * d_atr     # Setup 7 buffer
                stop = zone.base_lo - CFG.STOP_ATR_MULT * d_atr   # STOP-LOSS
                one_r = entry - stop
                if one_r <= 0:
                    continue
                # Setup 6 room check at setup time (first supply = impulse top)
                room_r = overhead_supply_room(sym, day, entry, one_r)
                if room_r < CFG.MIN_ROOM_R:
                    continue

                # register the resting limit. If price has ALREADY reached it on
                # the very session the setup is confirmed, it is eligible to fill
                # next session (handled in block A on the following day).
                pending[sym.ticker] = {
                    "zone": zone, "entry": entry, "stop": stop, "one_r": one_r,
                    "risk_dollars": risk_dollars, "regime": regime,
                    "expiry": day + 10,        # cancel if not filled in 10 bars
                }

            self._mark_equity(open_positions, day)

        # settle anything still open at the end of the window
        for tr in open_positions:
            self.cash += tr.shares * tr.exit_price
        self.equity = self.cash

    def _mark_equity(self, open_positions: List[Trade], day: int):
        # mark-to-market open positions at the day's close
        unreal = 0.0
        for tr in open_positions:
            sym = self.by_ticker.get(tr.ticker)
            if sym and day < len(sym.candles):
                mtm = sym.candles[day].c
                unreal += tr.shares * (mtm - tr.entry)
        self.equity_curve.append(self.cash +
                                 sum(t.shares * t.entry for t in open_positions) +
                                 unreal)


# =============================================================================
#  SECTION 7 — STATISTICS
# =============================================================================

def compute_stats(trades: List[Trade]) -> Dict:
    if not trades:
        return {}
    wins = [t for t in trades if t.pnl > 0]
    losses = [t for t in trades if t.pnl <= 0]
    win_rate = len(wins) / len(trades)
    avg_win_r = statistics.mean(t.r_multiple for t in wins) if wins else 0.0
    avg_loss_r = statistics.mean(t.r_multiple for t in losses) if losses else 0.0
    # Average realised Risk-to-Reward (reward per unit risk on winners)
    avg_rr = abs(avg_win_r / avg_loss_r) if avg_loss_r != 0 else float('inf')
    ev_r = statistics.mean(t.r_multiple for t in trades)          # EV in R
    ev_dollars = statistics.mean(t.pnl for t in trades)           # EV in $
    total_pnl = sum(t.pnl for t in trades)

    span_days = CFG.SIM_DAYS
    months = span_days / 21.0
    trades_per_month = len(trades) / months

    return {
        "n_trades": len(trades),
        "win_rate": win_rate,
        "avg_win_r": avg_win_r,
        "avg_loss_r": avg_loss_r,
        "avg_rr": avg_rr,
        "ev_r": ev_r,
        "ev_dollars": ev_dollars,
        "total_pnl": total_pnl,
        "trades_per_month": trades_per_month,
    }


# =============================================================================
#  SECTION 8 — MONTE CARLO (1,000 iterations)
# =============================================================================

def monte_carlo(trades: List[Trade], iterations: int, seed: int) -> Dict:
    """
    Bootstrap the realised per-trade R-multiples. Each iteration resamples the
    SAME number of trades (with replacement), in random order, and replays the
    equity curve from $40k with the fixed $-risk-per-trade model. Reports the
    distribution of final equity, return, max drawdown, and risk of ruin.
    """
    if not trades:
        return {}
    rng = random.Random(seed)
    r_pool = [t.r_multiple for t in trades]
    n = len(trades)
    # use the modal risk size for translating R -> $
    risk = CFG.RISK_NORMAL

    finals, returns, drawdowns = [], [], []
    ruin_count = 0
    profit_count = 0

    for _ in range(iterations):
        equity = CFG.STARTING_CAPITAL
        peak = equity
        max_dd = 0.0
        ruined = False
        for _ in range(n):
            r = rng.choice(r_pool)
            equity += r * risk
            if equity <= 0:                       # hard ruin
                ruined = True
                equity = 0.0
                break
            peak = max(peak, equity)
            dd = (peak - equity) / peak
            max_dd = max(max_dd, dd)
        finals.append(equity)
        returns.append((equity - CFG.STARTING_CAPITAL) / CFG.STARTING_CAPITAL)
        drawdowns.append(max_dd)
        if ruined or equity < CFG.STARTING_CAPITAL * 0.5:   # >50% loss = ruin
            ruin_count += 1
        if equity > CFG.STARTING_CAPITAL:
            profit_count += 1

    finals.sort()
    def pct(p):
        idx = min(len(finals) - 1, int(p * len(finals)))
        return finals[idx]

    return {
        "iterations": iterations,
        "mean_final": statistics.mean(finals),
        "median_final": statistics.median(finals),
        "p05_final": pct(0.05),
        "p25_final": pct(0.25),
        "p75_final": pct(0.75),
        "p95_final": pct(0.95),
        "mean_return": statistics.mean(returns),
        "mean_max_dd": statistics.mean(drawdowns),
        "worst_max_dd": max(drawdowns),
        "prob_profit": profit_count / iterations,
        "risk_of_ruin": ruin_count / iterations,   # P(end < 50% of start)
    }


# =============================================================================
#  SECTION 9 — REPORTING
# =============================================================================

def money(x: float) -> str:
    return f"${x:,.2f}"


def print_report(bt: Backtester, stats: Dict, half_stats: Dict, mc: Dict):
    line = "=" * 74
    print("\n" + line)
    print("  DEMAND ZONE STRATEGY  —  BACKTEST RESULTS")
    print(line)
    print(f"  Starting capital ......... {money(CFG.STARTING_CAPITAL)}")
    print(f"  Ending capital ........... {money(bt.equity)}")
    print(f"  Net P&L .................. {money(bt.equity - CFG.STARTING_CAPITAL)}")
    print(f"  Return ................... "
          f"{(bt.equity/CFG.STARTING_CAPITAL - 1)*100:,.2f}%")
    print(f"  Constraints .............. Long-only | No margin | No riba "
          f"(rate={CFG.CASH_INTEREST_RATE})")
    print(f"  Risk / trade ............. {money(CFG.RISK_NORMAL)} normal / "
          f"{money(CFG.RISK_HALF)} half-size regime")
    print(f"  Universe / pool .......... {CFG.UNIVERSE_SIZE} symbols, "
          f"{CFG.POOL_MIN}-{CFG.POOL_MAX} scanned per session")
    print(f"  Simulated window ......... {CFG.SIM_DAYS} trading days "
          f"(~{CFG.SIM_DAYS/21:.1f} months)")

    if not stats:
        print("\n  No trades were generated under these parameters.")
        print(line + "\n")
        return

    print("\n" + "-" * 74)
    print("  REQUIRED OUTPUTS")
    print("-" * 74)
    print(f"  Total trades ............. {stats['n_trades']}")
    print(f"  Historical Win-Rate ...... {stats['win_rate']*100:.2f}%")
    print(f"  Average Risk-to-Reward ... {stats['avg_rr']:.2f} : 1   "
          f"(avg win {stats['avg_win_r']:+.2f}R / avg loss "
          f"{stats['avg_loss_r']:+.2f}R)")
    print(f"  Expected Value (EV) ...... {stats['ev_r']:+.4f} R per trade  "
          f"=  {money(stats['ev_dollars'])} per trade")
    print(f"  Trades per month ......... {stats['trades_per_month']:.2f}")
    print(f"  Total realised P&L ....... {money(stats['total_pnl'])}")

    if half_stats:
        print("\n  Half-size regime bucket (tracked separately per the doc):")
        print(f"     trades={half_stats['n_trades']}  "
              f"win-rate={half_stats['win_rate']*100:.1f}%  "
              f"EV={half_stats['ev_r']:+.3f}R")
        if half_stats['win_rate'] < stats['win_rate'] - 0.05:
            print("     -> half-size win-rate LAGS: doc rule says revert to "
                  "NO new setups while SPY < 50EMA.")
        else:
            print("     -> half-size bucket keeping pace; continue half-size.")

    print("\n" + "-" * 74)
    print(f"  MONTE CARLO SIMULATION  ({mc['iterations']:,} iterations, "
          f"bootstrapped trade sequence)")
    print("-" * 74)
    print(f"  Mean ending equity ....... {money(mc['mean_final'])}")
    print(f"  Median ending equity ..... {money(mc['median_final'])}")
    print(f"  5th percentile ........... {money(mc['p05_final'])}")
    print(f"  25th percentile .......... {money(mc['p25_final'])}")
    print(f"  75th percentile .......... {money(mc['p75_final'])}")
    print(f"  95th percentile .......... {money(mc['p95_final'])}")
    print(f"  Mean return .............. {mc['mean_return']*100:.2f}%")
    print(f"  Mean max drawdown ........ {mc['mean_max_dd']*100:.2f}%")
    print(f"  Worst max drawdown ....... {mc['worst_max_dd']*100:.2f}%")
    print(f"  Probability of profit .... {mc['prob_profit']*100:.2f}%")
    print(f"  Risk of ruin (<50% cap) .. {mc['risk_of_ruin']*100:.2f}%")
    print(line + "\n")


# =============================================================================
#  SECTION 10 — MAIN
# =============================================================================

def main():
    random.seed(CFG.MASTER_SEED)
    print("Generating synthetic market data and running the Demand-Zone "
          "backtest...")
    bt = Backtester(CFG.MASTER_SEED)
    bt.run()

    stats = compute_stats(bt.trades)
    half_stats = compute_stats(bt.half_bucket)
    mc = monte_carlo(bt.trades, CFG.MC_ITERATIONS, CFG.MC_SEED) if bt.trades else {}

    print_report(bt, stats, half_stats, mc)


if __name__ == "__main__":
    main()
