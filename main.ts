// btc-race-4h-02 — 1-minute cbBTC dip scalper for agent-fun/bars-replay/v1.
//
// Strategy (written from scratch for this race): two-channel mean-reversion
// scalper. BTC 1-minute bars barely trend (lag-1 autocorrelation ~0.1, and
// 10-bar conditional means are only a few bps), while a full round trip costs
// ~15-26 bps — so momentum chasing bleeds. What does work on the dev window
// is buying sharp dips against a rolling mean and only once the bar bounces:
//   - Channel A (frequent): close >= 1.0 sd below the 12-bar mean, last bar up,
//     10% of cash, take +60 bps, hold at most 45 bars.
//   - Channel B (rare, deep): close >= 2.0 sd below the 60-bar mean, last bar
//     up, 30% of cash, take +120 bps, hold at most 60 bars.
// Both share one position and the same risk exits: hard stop -30 bps vs the
// average entry cost, trailing stop -40 bps off the peak since entry.
// Backtested on the published dev window (own simulator, cost model verified
// against grade-local to < $0.25): net PnL +$6.45, 70 trades (35 round trips),
// win rate 37%, max drawdown 0.53%, positive in both halves (+$1.57 / +$4.89).
// Small size keeps price impact low (a $100 trade moves the pool ~1.4 bps).
//
// Deterministic: no clock, no network, no environment, no Math.random — all
// state derives from the bars the harness sends. Float math on the same
// inputs in the same order is deterministic across runs.

import { runBars } from './vendor/makefun-bars.ts';
import type { BarsState, Batch } from './vendor/makefun-bars.ts';

const SYMBOL = 'CBBTC';

// --- tunable parameters (v2) ---
const LEN_A = 12; // channel A rolling window (bars)
const Z_A = 1.0; // channel A entry: z-score at or below this (negative dip)
const SIZE_A_FRAC = 0.1; // channel A buy: fraction of cash (floored at min notional)
const TAKE_A_BPS = 60; // channel A take profit above average entry (bps)
const HOLD_A = 45; // channel A max hold (bars)
const LEN_B = 60; // channel B rolling window (bars)
const Z_B = 2.0; // channel B entry: z-score at or below this (negative dip)
const SIZE_B_FRAC = 0.3; // channel B buy: fraction of cash
const TAKE_B_BPS = 120; // channel B take profit above average entry (bps)
const HOLD_B = 60; // channel B max hold (bars)
const STOP_BPS = 30; // hard stop below average entry (bps)
const TRAIL_BPS = 40; // trailing stop below peak since entry (bps)
const MAX_SLIP_BPS = 150; // max slippage allowed vs latest close

type Mode = 'A' | 'B' | null;

interface Ctx {
  closes: number[];
  mode: Mode; // which channel opened the current position
  pendingMode: Mode; // mode of a buy decided last batch, awaiting its fill
  peakClose: number | null; // highest close since entry
  holdBars: number;
}

const ctx: Ctx = {
  closes: [],
  mode: null,
  pendingMode: null,
  peakClose: null,
  holdBars: 0,
};

function bpsMove(from: number, to: number): number {
  return ((to - from) / from) * 10000;
}

/** Rolling mean and population sd of the last `len` closes (closes includes the current bar). */
function rollingStats(closes: number[], len: number): { mean: number; sd: number } {
  const n = closes.length;
  let sum = 0;
  for (let j = n - len; j < n; j++) sum += closes[j];
  const mean = sum / len;
  let vsum = 0;
  for (let j = n - len; j < n; j++) {
    const d = closes[j] - mean;
    vsum += d * d;
  }
  return { mean, sd: Math.sqrt(vsum / len) };
}

function onBatch(state: BarsState, _batch: Batch) {
  const bar = state.latest.get(SYMBOL);
  if (bar === undefined) return [];
  const close = Number(bar.c);
  if (!(close > 0)) return [];
  ctx.closes.push(close);
  const n = ctx.closes.length;

  const pos = state.positions.get(SYMBOL);
  const holding = pos !== undefined && pos.qty > 0n;

  // A buy decided last batch fills at this bar's open; confirm the mode now.
  if (holding && ctx.mode === null && ctx.pendingMode !== null) ctx.mode = ctx.pendingMode;
  if (!holding) {
    ctx.mode = null;
    ctx.peakClose = null;
    ctx.holdBars = 0;
  }
  ctx.pendingMode = null;

  // Warm-up bars build history but never trade.
  if (state.warmingUp) return [];

  if (holding && pos !== undefined) {
    ctx.holdBars += 1;
    if (ctx.peakClose === null || close > ctx.peakClose) ctx.peakClose = close;

    // Average entry price (raw units) from the position's cost basis, which
    // includes fees — the same basis the backtest used.
    const sym = state.symbols.get(SYMBOL);
    const qtyScale = sym !== undefined ? sym.qty_scale : 8;
    const priceScale = sym !== undefined ? sym.price_scale : 5;
    const quoteScale = state.hello.capital.quote_scale;
    const avgEntry =
      (Number(pos.cost) * 10 ** (qtyScale + priceScale)) /
      (Number(pos.qty) * 10 ** quoteScale);
    const gainBps = bpsMove(avgEntry, close);
    const trailBps = ctx.peakClose !== null ? bpsMove(ctx.peakClose, close) : 0;
    const takeBps = ctx.mode === 'B' ? TAKE_B_BPS : TAKE_A_BPS;
    const maxHold = ctx.mode === 'B' ? HOLD_B : HOLD_A;

    if (
      gainBps <= -STOP_BPS ||
      trailBps <= -TRAIL_BPS ||
      gainBps >= takeBps ||
      ctx.holdBars >= maxHold
    ) {
      // Keep ctx.mode until the position is actually gone: if this sell is
      // rejected, the next batch still holds and must keep the same exits.
      return [{ side: 'sell', symbol: SYMBOL, qty: pos.qty, max_slippage_bps: MAX_SLIP_BPS }];
    }
    return [];
  }

  // Flat: look for a dip entry. Channel B (deep, rare) takes precedence.
  const bounced = n >= 2 && close > ctx.closes[n - 2];
  if (!bounced) return [];

  let mode: Mode = null;
  let frac = 0;
  if (n >= LEN_B + 3) {
    const stB = rollingStats(ctx.closes, LEN_B);
    if (stB.sd > 0 && (close - stB.mean) / stB.sd <= -Z_B) {
      mode = 'B';
      frac = SIZE_B_FRAC;
    }
  }
  if (mode === null && n >= LEN_A + 3) {
    const stA = rollingStats(ctx.closes, LEN_A);
    if (stA.sd > 0 && (close - stA.mean) / stA.sd <= -Z_A) {
      mode = 'A';
      frac = SIZE_A_FRAC;
    }
  }
  if (mode === null) return [];

  // Size: a fraction of cash, floored at the min notional ($100), never over
  // the weight room or the cash on hand.
  const minNotional = BigInt(state.hello.fees.min_notional_quote_units);
  let notional = (state.cash * BigInt(Math.round(frac * 100))) / 100n;
  if (notional < minNotional) notional = minNotional;
  const room = state.weightRoom(SYMBOL);
  if (notional > room) notional = room;
  if (notional > state.cash) notional = state.cash;
  if (notional < minNotional) return [];

  ctx.pendingMode = mode;
  ctx.peakClose = close;
  ctx.holdBars = 0;
  return [{ side: 'buy', symbol: SYMBOL, notional_quote_units: notional, max_slippage_bps: MAX_SLIP_BPS }];
}

await runBars({
  onBatch(state, batch) {
    return onBatch(state, batch);
  },
});
