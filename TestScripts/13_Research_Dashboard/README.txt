13 - Research dashboard
=======================

The local research website (dashboard.html: Overview, MAE/MFE, Replay, Trade paths, Conditions,
All runs, Monte Carlo, Trades, Instruments, Price chart) for DornellMomentumStrategy backtests.

The MES vs MGC tab compares the latest run of each instrument (MES and MGC, else the two instruments
with the newest runs), after $1.30 commission per contract. A new backtest with the export on replaces
that instrument's run there as soon as the dashboard rebuilds.

- Dornell_Trade_Paths.py: run by DornellMomentumStrategy after each Strategy Analyzer run
  (setting "Chart script", group 10 - Research export). Plots the run's trade paths and then
  rebuilds the dashboard.
- Dornell_Dashboard.py: builds dashboard.html from all run folders. Can also be run by hand:
      python Dornell_Dashboard.py [research folder]

Data and output are NOT in the repo (about 11 GB): each run's exports and dashboard.html live in
C:\Users\mrwal\Dropbox\Trading\NinjaTrader\ResearchStatistics (synced by Dropbox).
Open dashboard.html there in any browser.

The Price chart tab shows 15m candles and MACD(5, 36, 5) of a picked instrument over a picked date range,
with the trades of its latest run. Its bars come from ResearchStatistics\prices\<SYM>_15m.js, which the
dashboard writes from every <SYM>_1MIN.csv in Dropbox\Trading\NinjaTrader (through the replica's loader in
TestScripts/12), only when a CSV is newer. A new instrument export shows up after the next rebuild.
