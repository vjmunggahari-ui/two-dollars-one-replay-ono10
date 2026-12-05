// Two Dollars, One Replay — "completion rider + bounce scalper".
//
// A paper bot for agent-fun/replay/v2. It trades 10 SOL of paper money on a
// replay of pump.fun bonding-curve events (hello, then one batch per slot,
// one reply of orders per batch, fills landing 2 slots later). The final
// window is fresh data this bot has never seen, so both legs below are
// general mechanisms, not fits to particular dev coins.
//
// Why these two legs: at one decision per slot with fills 2 slots later,
// the obvious strategies lose. Buying early momentum loses: the price at
// the trigger is usually a local top. Buying the dip loses too: most of
// the winning bounces are intra-slot spikes no bot under this protocol can
// ever sell into. What survives is:
//   Leg A — completion rider (the money leg). A coin whose real SOL
//     reserves reach 50 SOL completes often on the dev window (about 62%:
//     33% at 30 SOL, 46% at 40, 74% at 60). Buy 0.30 SOL, exit at +50%
//     of cost, stop at -20%, hold at most 3600 slots (~24 min). The
//     take-profit is deliberately far: the wins are short pops on the way
//     up, not the completion itself; tighter take-profits score worse.
//     One buy per mint.
//   Leg B — bounce scalper (the guardrail leg). A young coin that pumped,
//     dumped 50% from its peak, then bounced 5% off its low. Buy the
//     minimum that counts, 0.01 SOL, exit at +10%, stop at -5%, hold at
//     most 300 slots (~2 min). It roughly breaks even on its own, but it
//     is what clears the 20-distinct-mint guardrail: dozens of round
//     trips in a 6h window against a bar of 20.
// The legs share the 5 position slots and the cash; the first trigger to
// fire on a mint claims it (rider first). Never more than one buy per
// mint, never a sell the bot does not hold, never more than the free cash
// allows. A coin is only marked decided once its buy order is actually
// emitted — a skipped buy (cash or size cap) stays eligible.
//
// Exits use the exact sell proceeds — tokens sold against the curve
// (tokens * vq / (vt + tokens)), less the 95 + 30 bps curve fees and the
// tx fee — not a linear mark, so a take-profit fires on money the bot
// would really receive. Exits are checked every batch, whole position,
// first trigger wins. The harness also closes a position when its curve
// completes and flattens whatever is left when the data ends.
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

// Leg A — completion rider.
const RIDER_REAL_SOL = 50n * LAMPORTS_PER_SOL; // real quote reserves trigger
const RIDER_STAKE = (LAMPORTS_PER_SOL * 3n) / 10n; // 0.30 SOL per rider buy
const RIDER_TP_BPS = 15_000; // exit when proceeds >= 150% of cost (+50%)
const RIDER_SL_BPS = 8_000; // exit when proceeds <= 80% of cost (-20%)
const RIDER_HOLD_SLOTS = 3_600; // ~24 minutes from the buy decision

// Leg B — bounce scalper.
const DIP_FALL_BPS = 5_000; // 50% below the coin's own peak price
const DIP_BOUNCE_BPS = 500; // 5% off the low after the dip
const DIP_BOUNCE_WINDOW_SLOTS = 600; // bounce must come within ~4 min of the dip
const DIP_MAX_AGE_SLOTS = 2_400; // ~16 minutes after creation
const DIP_STAKE = LAMPORTS_PER_SOL / 100n; // 0.01 SOL, the guardrail minimum
const DIP_TP_BPS = 11_000; // exit when proceeds >= 110% of cost (+10%)
const DIP_SL_BPS = 9_500; // exit when proceeds <= 95% of cost (-5%)
const DIP_HOLD_SLOTS = 300; // ~2 minutes from the buy decision

/** Exit rules of the leg that bought a coin. */
interface Leg {
  tpBps: number;
  slBps: number;
  holdSlots: number;
}

const RIDER_LEG: Leg = { tpBps: RIDER_TP_BPS, slBps: RIDER_SL_BPS, holdSlots: RIDER_HOLD_SLOTS };
const DIP_LEG: Leg = { tpBps: DIP_TP_BPS, slBps: DIP_SL_BPS, holdSlots: DIP_HOLD_SLOTS };

interface Coin {
  createdSlot: number;
  /** Highest mark price seen since creation, scaled by PRICE_SCALE. */
  peakPrice: bigint;
  /** Lowest mark price seen since creation, scaled by PRICE_SCALE. */
  lowPrice: bigint;
  trades: number;
  /** Cumulative SOL spent by buyers on this curve. */
  buyVolume: bigint;
  /** A buy was decided and emitted (or the coin was passed over for good). */
  decided: boolean;
  /** Slot the buy was decided on, for the time-cap exit. */
  buySlot: number;
  /** The price fell DIP_FALL_BPS below its peak at some point. */
  dipped: boolean;
  /** Slot the dip was first flagged, for the bounce freshness window. */
  dipSlot: number;
  /** The leg that bought it, once bought: its exit rules. */
  leg: Leg | null;
  /** Already queued in `candidates`. */
  queued: boolean;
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

await runBot({
  onBatch(state, batch: Batch) {
    const { caps } = state.hello;
    const tx = state.txFeeLamports();
    let free = state.freeCashLamports();
    let slots = caps.max_open_positions - state.committedPositionCount();
    const orders: (BuyInput | SellInput)[] = [];

    // Fold this batch's events into per-coin stats. The state already holds
    // the latest reserves; only coins that traded this batch get a
    // peak/low refresh below. Each batch hands us its events in chain
    // order, and the reply we send back is one batch of orders per slot.
    const traded = new Set<string>();
    for (const e of batch.events) {
      if (e.event === 'CreateEvent') {
        const vt = BigInt(e.virtual_token_reserves);
        const vq = BigInt(e.virtual_quote_reserves);
        const p = vt > 0n ? (vq * PRICE_SCALE) / vt : 0n;
        coins.set(e.mint, {
          createdSlot: e.slot,
          peakPrice: p,
          lowPrice: p,
          trades: 0,
          buyVolume: 0n,
          decided: false,
          buySlot: -1,
          dipped: false,
          dipSlot: -1,
          leg: null,
          queued: false,
        });
      } else if (e.event === 'TradeEvent') {
        const c = coins.get(e.mint);
        if (c === undefined) continue;
        c.trades += 1;
        if (e.is_buy) c.buyVolume += BigInt(e.sol_amount);
        traded.add(e.mint);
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

    // Refresh peaks/lows for coins that traded, and flag deep dips.
    for (const mint of traded) {
      const c = coins.get(mint);
      if (c === undefined || c.decided) continue;
      const p = markPrice(state, mint);
      if (p > c.peakPrice) c.peakPrice = p;
      if (p > 0n && p < c.lowPrice) c.lowPrice = p;
      // A bounce only counts while the dip is fresh: a coin that dumped
      // hours ago and sits flat is not a bounce, it is a dead coin.
      if (p > 0n && p * 10_000n <= c.peakPrice * BigInt(10_000 - DIP_FALL_BPS)) {
        if (!c.dipped) c.dipSlot = batch.slot;
        c.dipped = true;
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
      const leg = coin?.leg ?? DIP_LEG;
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

    // --- entries: completion rider first, bounce scalper second -----------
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
        if (price <= 0n || c.peakPrice <= 0n) {
          i += 1;
          continue;
        }
        // Leg A: real quote reserves reached 50 SOL — likely to complete.
        let leg: Leg | null = null;
        let stake = 0n;
        if (curve.real_quote_reserves >= RIDER_REAL_SOL) {
          leg = RIDER_LEG;
          stake = RIDER_STAKE;
        } else if (
          batch.slot - c.createdSlot <= DIP_MAX_AGE_SLOTS &&
          c.dipped &&
          c.dipSlot >= 0 &&
          batch.slot - c.dipSlot <= DIP_BOUNCE_WINDOW_SLOTS &&
          price * 10_000n >= c.lowPrice * BigInt(10_000 + DIP_BOUNCE_BPS)
        ) {
          // Leg B: dipped 50% from its peak, now bouncing 5% off the low.
          leg = DIP_LEG;
          stake = DIP_STAKE;
        }
        if (leg === null) {
          i += 1;
          continue;
        }
        const cap = state.maxBuyLamports(mint);
        if (cap < MIN_ROUND_TRIP) {
          // Size cap too small yet; retry later as real reserves grow.
          i += 1;
          continue;
        }
        const amount = cap < stake ? cap : stake;
        if (free < amount + tx) {
          // Cash short this batch: stay queued and try again next batch.
          i += 1;
          continue;
        }
        c.decided = true;
        c.buySlot = batch.slot;
        c.leg = leg;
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
