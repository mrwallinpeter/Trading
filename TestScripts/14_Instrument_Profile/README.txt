================================================================================
14  INSTRUMENT PROFILE                                     (Research question 3)
================================================================================

PURPOSE
When a strategy that works on one instrument does not work on another, find
out WHY before changing settings: is the market itself different, does the
raw signal lose its edge, or do filters, entry hours or exits not transfer?

FILES
instrument_profile.py   python instrument_profile.py MES MGC   (any of MES, MNQ, MGC)

It runs the 15m DornellMomentumStrategy replica from folder 12 unchanged
(Dornell_Baseline + max distance 2.0) on each instrument, each in its own
process (the replica reads SYM at import), and prints them side by side:

  1. Market profile  ATR(14) of 15m bars in % of price, cost (commission + 1
                     tick slippage each side) in ATR, variance ratio at 1h and
                     4h (> 1 moves persist, < 1 moves revert), per year, and
                     average 15m move and volume share by hour (Stockholm).
  2. Signal edge     forward move 1h/2h/4h after each momentum start (first bar
                     of each area momentum, before any filter), in ATR, minus
                     the average bar in the same hour; also by hour.
  3. Strategy        trades of the unchanged strategy, and the same with entry
                     hours opened to all hours, broken down by entry hour;
                     exit reasons and filter rejections.
  4. Scale check     the strategy's %-of-price settings (stop, targets, min
                     NATR) expressed in ATR, per instrument.

Data: the replica's 1m files (folder 12 README). MGC_1MIN.csv was exported
from NinjaTrader on 2026-12-30 (back-adjusted, 2021-04-29 .. 2026-12-30;
no data 2023-04-06 .. 2023-04-17).
Output: CSV per table in Dropbox\Trading\NinjaTrader\Testscripts\Instrument_Profile.

FIRST RESULT, MES vs MGC (2026-12-30, 2021-12 .. 2026-12)
  Strategy, unchanged     MES  391 trades, net $64.0k, PF 1.81, every year +
                          MGC  405 trades, net -$8.4k, PF 0.93, 2 of 5 full years +
  Market                  similar: 15m ATR 0.098 % vs 0.113 % of price, cost
                          0.13 vs 0.10 ATR, variance ratios 0.96-0.98 on both.
                          MGC volatility rose strongly (0.06 % 2021 -> 0.21 % 2026).
  Raw signal              no edge on either instrument before filters
                          (within +-0.04 ATR at 1-4h): the MES result comes from
                          the filters, hours and exits together.
  Hours                   MES volume is concentrated 15-22 (US cash session);
                          MGC volume peaks 14-17 (COMEX open) and is spread over
                          Asia/London hours. With all entry hours, MGC is weak
                          14-19 and better in some night/morning hours, but with
                          10-30 trades per hour these differences are not reliable.
  Scale                   the % stop/targets are ~13 % tighter in ATR on MGC
                          (stop 3.5 vs 4.1 ATR): a small difference.
  Caveat                  the MES settings were chosen after many experiments on
                          MES data, so MES PF 1.81 is in-sample; MGC is in effect
                          an out-of-sample test of the same rules.

ladder.py - parameter ladder (2026-12-30)
-----------------------------------------
    python ladder.py MES MGC M2K  runs everything (~3 min; these three are the default), writes ladder_<SYM>.csv and ladder.json to OUT_DIR
    python ladder.py --page       ladder.json -> ladder_rows.json / ladder_years.json for the summary page

Starts the 15m replica with every rule off ("bare": market entry on each long momentum start, any hour,
exit on the histogram fade or session close), then:
  ladder   adds the baseline's rules one at a time (cumulative; order matters)
  alone    each rule on its own on the bare strategy
  without  the full baseline with one rule taken out (order-free value of each rule)
  atr      the baseline with the stop / targets in ATR (sim.py exit_atr, = NinjaTrader ExitUnit ATR)
  combo    MGC ideas, chosen after seeing MGC (in-sample)

First results (PF after commission):
  bare: MES 0.90, MGC 0.94. Baseline: MES 1.81 (+$64k), MGC 0.93 (-$8k).
  Entry hours 13-21: worth +0.40 PF on MES, -0.14 on MGC (the largest difference).
  The SMA trend filter is MES's most important rule (+0.71); on MGC no filter adds much once the rest is on.
  ATR exits 4.0 / 1.0 / 2.5: MES 1.79 (+$80k), MGC 1.03.
  MGC all hours, no NATR filter, no partials: PF 1.21, +$83k, but $59k of that is 2026. Needs a walk-forward.
Since 2026-12-30 each instrument's ladder baseline is the settings of its newest NinjaTrader run in
ResearchStatistics (Parameters.csv), so rerun the ladder after a backtest with new settings: double-click
Update_ladder.bat (desktop shortcut "Update MES vs MGC ladder"). Settings the replica cannot reproduce are
printed and shown on the dashboard. The results above were made with the built-in baseline (13-21 on both).

2026-12-31 changes:
  - Rules: MACD area (off = enter on the zero-cross bar: AreaStart 0, EndHist 0), entry hours, no-entry
    window, SMA trend, NATR(8), regime NATR(920), dollar floor ATR(14) x point value, max SMA distance,
    pullback, hand-over, partials, stop. The volatility rule was split in three; the slope exit is gone
    (removed from the strategy).
  - Runs without trades are skipped. An instrument with no run of its own (M2K) uses the latest MES run's
    settings. The dashboard ladder has its own two instrument pickers.
  Results (latest runs): the MACD area is the most important rule: without it MES PF 1.84 -> 1.05, MGC
  1.90 -> 0.90. On MGC the regime filter adds nothing once the dollar floor is on (1.90 vs 1.88 without).
  M2K loses with every rule set (PF 0.85).

hours_wf.py - which entry hours? (2026-12-30)
    python hours_wf.py MES MGC    session blocks chosen on 2022-2024, checked on 2025-2026
  MES: keep 13-21 (train PF 1.78 -> test 1.84). MGC: no block held up; the night hours only have
  trades from 2025 on (quiet gold before), so they are a volatility effect, not an hour edge.

The research dashboard's "MES vs MGC" tab (13_Research_Dashboard) compares the latest NinjaTrader runs of
the two instruments; it does not use these Python results.
