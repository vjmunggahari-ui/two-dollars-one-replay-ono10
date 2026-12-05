// Two Dollars, One Replay — "momentum-filtered completion rider".
//
// A paper bot for agent-fun/replay/v2. It trades 10 SOL of paper money on a
// replay of pump.fun bonding-curve events (hello, then one batch per slot,
// one reply of orders per batch, fills landing 2 slots later). The final
// window is fresh data this bot has never seen, so the leg below is a
// general mechanism, not a fit to particular dev coins.
//
// This is fix-2, the final fix round. Fix-1 (four variants) proved three
// things about this window, and this version is built on exactly those
// findings — it tests ONE different hypothesis, nothing else:
//   1. The proven rider is kept EXACTLY: real reserves >= 50 SOL, buy
//      0.30 SOL, FIXED take-profit +50% / stop-loss -20%, hold at most
//      3600 slots (~24 min). Trailing exits DESTROYED the edge in fix-1
//      (same 12 wins at 52.2% win rate, but average win collapsed from
//      +0.125 SOL to +0.0123 because the trail sold winners at +8-25%
//      instead of riding the reliable +50% pop). Lower triggers have no
//      edge either (rider EV/trade -0.006..-0.010 at 30-40 SOL vs
//      +0.0324 at 50 SOL). So: no trailing exits, no volatility-adjusted
//      stops, no lower trigger, no diversified stakes.
//   2. The ONLY change to the rider is Coarena's momentum filter: buy at
//      50 SOL reserves ONLY if real reserves have risen over the prior
//      30 slots AND have not pulled back more than 10% from their recent
//      peak. In fix-1 the filter (same implementation, on the 50 SOL
//      trigger) kept all 12 winners and cut one losing buy (23 buys vs
//      the old 24) — the filter was never tested with the proven fixed
//      exits. That is the hypothesis under test here.
//   3. The bounce scalper is DROPPED. It was a stable -0.09..-0.13 SOL
//      drag at an 11% win rate in every version, and it dominated the
//      overall win-rate metric (6-7x more coins than the rider). The
//      rider alone clears the 20-distinct-mint guardrail (23-24 coins),
//      so the scalper is not needed for it. Removing the drag is worth
//      ~+0.13 SOL if the rider is untouched — verified by the grade,
//      not assumed.
// Exits use the exact sell proceeds — tokens sold against the curve
// (tokens * vq / (vt + tokens)), less the 95 + 30 bps curve fees and the
// tx fee — not a linear mark, so a take-profit fires on money the bot
// would really receive. Exits are checked every batch, whole position,
// first trigger wins. The harness also closes a position when its curve
// completes and flattens whatever is left when the data ends.
//
// Note on the stop-loss units (a real bug fix-1 found in its v1): the
// exit check sells when proceeds <= cost * slBps / 10000, so slBps is
// the REMAINING fraction of cost — a -20% stop is 8000, not 2000.
// Passing the loss fraction here would read as a -80% stop.
//
// Deterministic: no clock, no randomness, no network — two runs on the
// same data produce byte-identical replies.

import {
  LAMPORTS_PER_SOL,
  runBot,
  type Batch,
  type BotState,
  type BuyInput,
  type SellInput,
} from './vendor/makefun-bot.ts';

// ---- fixed tunables ---------------------------------------------------------
const MIN_ROUND_TRIP = LAMPORTS_PER_SOL / 100n; // 0.01 SOL, the guardrail bar
const BUY_SLIPPAGE_BPS = 3_000; // 30%: a fill 2 slots later may move
const SELL_SLIPPAGE_BPS = 10_000; // 100%: exits must always land
const CURVE_FEE_BPS = 125n; // protocol 95 + creator 30 bps on every fill
const PRICE_SCALE = 1_000_000n; // fixed-point scale for price ratios
const ELIGIBLE_TRADES = 5; // ignore a coin until it has traded a little
const ELIGIBLE_BUY_SOL = LAMPORTS_PER_SOL; // ...and buyers spent >= 1 SOL
const MAX_CANDIDATE_AGE_SLOTS = 100_000; // coins stay eligible ~11 hours

// Leg A — completion rider, kept exactly as proven in C4.
const RIDER_REAL_SOL = 50n * LAMPORTS_PER_SOL; // real quote reserves trigger
const RIDER_STAKE = (LAMPORTS_PER_SOL * 3n) / 10n; // 0.30 SOL per rider buy
const RIDER_TP_BPS = 15_000; // exit when proceeds >= 150% of cost (+50%)
const RIDER_SL_BPS = 8_000; // exit when proceeds <= 80% of cost (-20%)
const RIDER_HOLD_SLOTS = 3_600; // ~24 minutes from the buy decision

// Momentum filter (Coarena's prescription, same implementation fix-1 used
// on the 50 SOL trigger): reserves must be rising over the prior 30 slots
// and within 10% of their recent peak — no deep pullback.
const MOMENTUM_SLOTS = 30;
const MOMENTUM_MIN_HISTORY_SLOTS = 10; // need at least this much reserve history
const MOMENTUM_SAMPLE_KEEP_SLOTS = 45; // keep samples this far back
const PULLBACK_MAX_BPS = 1_000; // 10% pullback from peak reserves allowed

/** Exit rules of the leg that bought a coin. */
interface Leg {
  tpBps: number;
  slBps: number;
  holdSlots: number;
}

const RIDER_LEG: Leg = { tpBps: RIDER_TP_BPS, slBps: RIDER_SL_BPS, holdSlots: RIDER_HOLD_SLOTS };

/** One sampled real-reserve reading, for the momentum filter. */
interface ReserveSample {
  slot: number;
  reserves: bigint;
}

interface Coin {
  createdSlot: number;
  trades: number;
  /** Cumulative SOL spent by buyers on this curve. */
  buyVolume: bigint;
  /** A buy was decided and emitted (or the coin was passed over for good). */
  decided: boolean;
  /** Slot the buy was decided on, for the time-cap exit. */
  buySlot: number;
  /** The leg that bought it, once bought: its exit rules. */
  leg: Leg | null;
  /** Already queued in `candidates`. */
  queued: boolean;
  /** Recent real-reserve samples (oldest first), for the momentum filter. */
  reserveSamples: ReserveSample[];
  /** Highest real reserves seen in the samples. */
  peakReserves: bigint;
  /** Slot of the latest reserve sample (one sample per slot at most). */
  lastSampleSlot: number;
}

const coins = new Map<string, Coin>();
/** Mints eligible for entry evaluation, in the order they became eligible. */
const candidates: string[] = [];

/** Mark price (virtual quote per virtual token), scaled by PRICE_SCALE. */
function markPrice(state: BotState, mint: string): bigint {
  const curve = state.curves.get(mint);
  if (curve === undefined || curve.virtual_token_reserves <= 0n) return 0n;
  return (curve.virtual_quote_reserves * PRICE_SCALE) / curve.virtual_token_reserves;
}

/** Lamports a sale of `tokens` would really pay, after curve fees and tx fee. */
function sellProceeds(state: BotState, mint: string, tokens: bigint): bigint {
  const curve = state.curves.get(mint);
  if (curve === undefined || curve.virtual_token_reserves <= 0n) return 0n;
  const gross = (tokens * curve.virtual_quote_reserves) / (curve.virtual_token_reserves + tokens);
  const afterFees = gross - (gross * CURVE_FEE_BPS + 9_999n) / 10_000n;
  const net = afterFees - state.txFeeLamports();
  return net > 0n ? net : 0n;
}

/**
 * Reserve-momentum filter for a rider entry: real reserves must have risen
 * over the prior MOMENTUM_SLOTS slots (against the oldest sample at or
 * before that horizon, else the earliest sample on hand) and must sit
 * within PULLBACK_MAX_BPS of their recent peak — no deep pullback.
 * Needs at least MOMENTUM_MIN_HISTORY_SLOTS of sampled history.
 */
function momentumOk(c: Coin, nowSlot: number, reserves: bigint): boolean {
  const s = c.reserveSamples;
  if (s.length < 2) return false;
  if (nowSlot - s[0].slot < MOMENTUM_MIN_HISTORY_SLOTS) return false;
  let ref = s[0];
  for (let i = s.length - 1; i >= 0; i--) {
    if (s[i].slot <= nowSlot - MOMENTUM_SLOTS) {
      ref = s[i];
      break;
    }
  }
  if (reserves <= ref.reserves) return false; // not rising over the window
  if (reserves * 10_000n < c.peakReserves * BigInt(10_000 - PULLBACK_MAX_BPS)) return false;
  return true;
}

await runBot({
  onBatch(state, batch: Batch) {
    const { caps } = state.hello;
    const tx = state.txFeeLamports();
    let free = state.freeCashLamports();
    let slots = caps.max_open_positions - state.committedPositionCount();
    const orders: (BuyInput | SellInput)[] = [];

    // Fold this batch's events into per-coin stats. The state already holds
    // the latest reserves. Each batch hands us its events in chain
    // order, and the reply we send back is one batch of orders per slot.
    for (const e of batch.events) {
      if (e.event === 'CreateEvent') {
        coins.set(e.mint, {
          createdSlot: e.slot,
          trades: 0,
          buyVolume: 0n,
          decided: false,
          buySlot: -1,
          leg: null,
          queued: false,
          reserveSamples: [],
          peakReserves: 0n,
          lastSampleSlot: -1,
        });
      } else if (e.event === 'TradeEvent') {
        const c = coins.get(e.mint);
        if (c === undefined) continue;
        c.trades += 1;
        if (e.is_buy) c.buyVolume += BigInt(e.sol_amount);
        if (!c.decided && !c.queued && c.trades >= ELIGIBLE_TRADES && c.buyVolume >= ELIGIBLE_BUY_SOL) {
          c.queued = true;
          candidates.push(e.mint);
        }
      } else {
        // CompleteEvent: the curve is done; drop the coin from candidacy.
        const c = coins.get(e.mint);
        if (c !== undefined) c.decided = true;
      }
    }

    // Sample real reserves for every undecided candidate, one sample per
    // slot: the momentum filter's history. Bounded to the last
    // MOMENTUM_SAMPLE_KEEP_SLOTS slots so memory stays flat.
    for (const mint of candidates) {
      const c = coins.get(mint);
      if (c === undefined || c.decided || c.lastSampleSlot === batch.slot) continue;
      const curve = state.curves.get(mint);
      if (curve === undefined) continue;
      const r = curve.real_quote_reserves;
      c.lastSampleSlot = batch.slot;
      c.reserveSamples.push({ slot: batch.slot, reserves: r });
      if (r > c.peakReserves) c.peakReserves = r;
      while (
        c.reserveSamples.length > 0 &&
        batch.slot - c.reserveSamples[0].slot > MOMENTUM_SAMPLE_KEEP_SLOTS
      ) {
        c.reserveSamples.shift();
      }
    }

    // --- exits first: free a slot before deciding new buys ---------------
    const sellPending = new Set<string>();
    for (const p of state.pending.values()) {
      if (p.order.side === 'sell') sellPending.add(p.order.mint);
    }
    for (const [mint, holding] of state.positions) {
      if (sellPending.has(mint)) continue;
      const proceeds = sellProceeds(state, mint, holding.token_amount);
      if (proceeds <= 0n) continue;
      const cost = holding.cost_lamports;
      const coin = coins.get(mint);
      const age = coin !== undefined && coin.buySlot >= 0 ? batch.slot - coin.buySlot : 0;
      // The only leg left is the rider, with its fixed +50% / -20% exits.
      // slBps is the REMAINING fraction of cost (8000 = -20%), never the
      // loss fraction — see the note at the top of this file.
      const leg = coin?.leg ?? RIDER_LEG;
      const takeProfit = proceeds * 10_000n >= cost * BigInt(leg.tpBps);
      const stopLoss = proceeds * 10_000n <= cost * BigInt(leg.slBps);
      const timedOut = coin !== undefined && coin.buySlot >= 0 && age >= leg.holdSlots;
      if (takeProfit || stopLoss || timedOut) {
        orders.push({
          side: 'sell',
          mint,
          token_amount: holding.token_amount,
          max_slippage_bps: SELL_SLIPPAGE_BPS,
        });
      }
    }

    // --- entries: momentum-filtered completion rider only ----------------
    // The bounce scalper is dropped in fix-2: it was a stable -0.13 SOL
    // drag at 11% win rate in every version, and the rider alone clears
    // the 20-distinct-mint guardrail.
    if (orders.length < caps.max_orders_per_batch && slots > 0) {
      let i = 0;
      while (i < candidates.length) {
        if (orders.length >= caps.max_orders_per_batch || slots <= 0) break;
        const mint = candidates[i];
        const c = coins.get(mint);
        if (c === undefined || c.decided) {
          candidates.splice(i, 1);
          continue;
        }
        if (batch.slot - c.createdSlot > MAX_CANDIDATE_AGE_SLOTS) {
          c.decided = true;
          candidates.splice(i, 1);
          continue;
        }
        const curve = state.curves.get(mint);
        if (curve === undefined || curve.complete) {
          c.decided = true;
          candidates.splice(i, 1);
          continue;
        }
        if (c.trades < ELIGIBLE_TRADES || c.buyVolume < ELIGIBLE_BUY_SOL) {
          i += 1;
          continue;
        }
        const price = markPrice(state, mint);
        if (price <= 0n) {
          i += 1;
          continue;
        }
        // Leg A: real quote reserves reached 50 SOL AND reserve momentum
        // confirms it (rising over the prior 30 slots, no >10% pullback
        // from the recent peak). Proven stake and fixed exits, unchanged.
        if (
          curve.real_quote_reserves < RIDER_REAL_SOL ||
          !momentumOk(c, batch.slot, curve.real_quote_reserves)
        ) {
          i += 1;
          continue;
        }
        const cap = state.maxBuyLamports(mint);
        if (cap < MIN_ROUND_TRIP) {
          // Size cap too small yet; retry later as real reserves grow.
          i += 1;
          continue;
        }
        const amount = cap < RIDER_STAKE ? cap : RIDER_STAKE;
        if (free < amount + tx) {
          // Cash short this batch: stay queued and try again next batch.
          i += 1;
          continue;
        }
        c.decided = true;
        c.buySlot = batch.slot;
        c.leg = RIDER_LEG;
        candidates.splice(i, 1);
        orders.push({
          side: 'buy',
          mint,
          quote_lamports: amount,
          max_slippage_bps: BUY_SLIPPAGE_BPS,
        });
        free -= amount + tx;
        slots -= 1;
      }
    }

    return orders;
  },
});
