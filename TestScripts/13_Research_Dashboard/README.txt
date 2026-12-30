13 - Research dashboard
=======================

The local research website (dashboard.html: Overview, MAE/MFE, Replay, Trade paths, Conditions,
All runs, Monte Carlo, Trades) for DornellMomentumStrategy backtests.

- Dornell_Trade_Paths.py: run by DornellMomentumStrategy after each Strategy Analyzer run
  (setting "Chart script", group 10 - Research export). Plots the run's trade paths and then
  rebuilds the dashboard.
- Dornell_Dashboard.py: builds dashboard.html from all run folders. Can also be run by hand:
      python Dornell_Dashboard.py [research folder]

Data and output are NOT in the repo (about 11 GB): each run's exports and dashboard.html live in
C:\Users\mrwal\Dropbox\Trading\NinjaTrader\ResearchStatistics (synced by Dropbox).
Open dashboard.html there in any browser.
