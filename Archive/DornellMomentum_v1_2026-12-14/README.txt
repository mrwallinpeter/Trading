DornellMomentumStrategy, version 1 (2026-12-14, CodeVersion "2026-12-14 long/short switches")
Saved before rebuilding the strategy from scratch. Reference only: do not copy these files into
NinjaTrader 8\bin\Custom while the new version is there (same class names).

DornellMomentumStrategy.cs  the strategy (NinjaTrader 8, MES, MACD histogram area momentum)
DornellPPOMACD.cs           chart indicator, same momentum rules and parameter names
DornellLimits.cs            optimizer fitness "Dornell: best within limits" (R2, probability, trades)
Dornell_Dashboard.py        research dashboard (reads Trades.csv / TradePaths.csv / Parameters.csv)
templates/Dornell_Best_2104.xml  % of ATR area 30, ATR filters, ATR stop, partials (Dec 2025 - Dec 2026)
templates/Dornell_Best_ER.xml    the same plus MaxER 0.3: PF 1.83, $29.9k, 12 contracts

Best findings
- Area start in % of ATR (AreaInATR, length 920, start 30, fade 4) was the key setting.
- ER max 0.3 plus ATR filter 1 min 10 points: PF 1.83. High ATR and low ER: PF 1.94, held in both
  halves of the year.
- Dec 2022 - Dec 2026: longs profitable every year (PF 2.22 with ER); shorts fail outside the
  tuned year, so long only is recommended.
- NATR 0.14 as ATR filter 1 minimum gives about the same total as 10 points.
