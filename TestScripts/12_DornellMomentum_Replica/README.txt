12 - DornellMomentum replica
============================

Python replica of the two NinjaTrader strategies, used to test settings over 5 years quickly:
- DornellMomentumStrategy (15m, long only)  -> sim.py (Market, area_cands, run, DEF settings)
- DornellMacdCross5m (5m MACD cross, past crosses filter) -> g_smabreak.py, g_regime5m.py, g_regime_sma.py, g_deter5m.py

Checked against NinjaTrader Strategy Analyzer: 5y Dornell_Past5mSize NT $98.9k after commission vs replica $95.6k
(NT counts partial exits as separate trades, so compare net, not trade count or PF); 5m template 1259 vs 1245 trades.

Run from this folder (the scripts use relative imports and exec each other):

    cd TestScripts/12_DornellMomentum_Replica
    python g_combo_export.py <output folder>/      combined 15m + 5m trade list (trades.json)
    python g_past15c.py                            15m sizing by past 5m crosses
    python g_deter5m.py                            5m template + filter tests

Environment variables:
- SYM = MES (default), MNQ, MYM, MGC, M2K or MCL. Sets the data file, point value and tick size (data.py, sim.py).
- TF  = bar minutes for the 5m strategy (default 5), e.g. TF=20.

Data (not in the repo), read from C:\Users\mrwal\Dropbox\Trading\NinjaTrader\:
- MES: MES_SEP26_1MIN.csv + MES_1M_202410_202610.csv (DEC26 price level)
- MNQ: MNQ_DEC26_1MIN.csv
- MYM: MYM_DEC26_1MIN.csv
- MGC: MGC_1MIN.csv (same format as the MNQ file)
- M2K, MCL: M2K_1MIN.csv / MCL_1MIN.csv (newer NT export, header 'datetime'; both header styles load).
  MCL prices are back-adjusted (2021 shows about $22 instead of about $72), so % measures (NATR) are
  distorted in older years; use point / dollar measures for MCL.
Settings added 2026-12-30: max_natr (NT MaxNATR, no entry above it) and exit_atr (stop/targets in ATR).
The first run builds a cache (<sym>1m.pkl) next to data.py; it is ignored by git.

Commission: $1.30 per contract round trip (sim.COMM). Times are Stockholm local (NT chart time).

Script names: g_* are individual experiments; most print results tables. Results and conclusions are
summarized in the session notes, not here. Many experiments were run on the same 2022-2026 data, so
the best settings are in-sample; a walk-forward test (tune 2022-2024, test 2025-2026) has not been done yet.
