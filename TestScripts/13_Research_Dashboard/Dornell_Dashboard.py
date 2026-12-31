"""
Dornell Momentum research dashboard.

Reads every strategy export run (folders with Trades.csv + TradePaths.csv +
Parameters.csv) under the research folder and writes one self-contained page,
dashboard.html, in that folder. Open it in any browser; no server or internet
needed.

Tabs, for the selected run (compared with another run where it makes sense):
    Overview     headline numbers with the change against the comparison run, the
                 equity curve of both runs, the settings that differ, points by exit
                 reason, longs vs shorts;
    MAE / MFE    best open profit (MFE) and worst open loss (MAE) against the final
                 result per trade, the share of trades reaching each profit level and
                 the share of winners that first went X points against you;
    Replay       MAE / MFE played back with a time slider: inside the trade (minute by
                 minute after entry, from <run>/paths.js and <run>/exc.js) or through the
                 test period (day by day, recent trades highlighted, with the equity curve);
    Trade paths  every trade's open P&L minute by minute, drawn in the page from
                 <run>/paths.js (written here); type the minutes to show, press Update;
    Conditions   results by the market conditions at entry (MACD area, bars since the
                 cross, SMA distance, 1h/4h agreement, volatility, time of day, weekday), optionally per half;
    All runs     every run with the settings it changed from the run before;
    Monte Carlo  resampled or reshuffled trade sequences: chance of a loss, range of
                 equity curves, distributions of the final result and the drawdown;
    Trades       the trade list;
    Instruments  the latest run of two picked instruments side by side (default MES and MGC, or the two
                 instruments with the newest runs): headline numbers after commission, equity,
                 settings that differ, the % settings in ATR, results by entry hour, year and exit
                 reason; below that the parameter ladder from the Python replica (ladder.json of
                 TestScripts/14_Instrument_Profile/ladder.py): profit factor as each rule is turned
                 on, and what each rule adds. Not tied to the selected run; the filters do not apply.
    Price chart  15m candles and MACD(5, 36, 5) of a picked instrument over a picked date range, with the
                 trades of that instrument's newest run; bars come from prices/<SYM>_15m.js, written here from
                 every <SYM>_1MIN.csv in Dropbox/Trading/NinjaTrader (rewritten only when a CSV is newer).
Filters for entry type (Area / Cross; Trend / MACD in older runs) and side (long / short) apply to every number.

Dornell_Trade_Paths.py rebuilds the dashboard after each chart, so after a backtest
with "Make trade-path chart when done" on, the dashboard is already up to date.

Usage:
    python Dornell_Dashboard.py            build (and print the path)
    python Dornell_Dashboard.py --open     build and open in the browser
    python Dornell_Dashboard.py <research folder>
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd


RESEARCH_DIR = Path(r"C:\Users\mrwal\Dropbox\Trading\NinjaTrader\ResearchStatistics")
# MES vs MGC tab, parameter ladder section: TestScripts/14_Instrument_Profile/ladder.py (Python replica).
LADDER_FILE = Path(r"C:\Users\mrwal\Dropbox\Trading\NinjaTrader\Testscripts\Instrument_Profile\ladder.json")

# Settings that only change drawing or the export itself; left out of "what changed".
IGNORED_PARAMS = {
    "ShowShading", "ShadingOpacity", "ShowSegments", "ShowLabels", "ShowInfo", "ShowRejected",
    "ShowSMA5m", "ShowSMA15m", "ShowSMA1h", "ShowSMA4h", "PivotLookback",
    "EnableExport", "ExportFolder", "RunPythonChart", "PythonExe", "PythonScript", "PythonArgs",
}

TRADE_COLUMNS = ["id", "dir", "type", "entry", "exit", "pts", "reason", "mfe", "mae", "min", "atr",
                 "area", "crossage", "smadist", "stack", "atrr", "slope", "bbw", "er", "f1pts", "f1rel", "f1natr", "bbchg", "areaatr", "f2natr", "eprice",
                 "cur", "qty"]   # cur: the trade's P&L in dollars as NinjaTrader reports it (all contracts); qty: contracts
# Entry conditions (Conditions tab): CSV column -> rounding. Older exports lack them (sent as null).
CONTEXT_COLUMNS = [("area_bps", 2), ("bars_since_cross", 0),
                   ("sma_dist_atr", 4), ("sma_stack", 0), ("atr_ratio", 4), ("sma_slope_pts", 4), ("bb_width_pts", 2), ("efficiency_ratio", 3), ("atr_f1_points", 2), ("atr_f1_rel", 3), ("atr_f1_natr", 4), ("bb_width_change_pct", 1), ("area_atr_pct", 2), ("atr_f2_natr", 4)]


def context_value(value, digits):
    if isinstance(value, str):
        value = {"true": 1, "false": 0}.get(value.strip().lower(), value)
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if v != v or v in (float("inf"), float("-inf")):
        return None
    return int(round(v)) if digits == 0 else round(v, digits)


def read_params(folder: Path) -> dict:
    file = folder / "Parameters.csv"
    if not file.exists():
        return {}
    df = pd.read_csv(file, dtype=str, keep_default_na=False)
    return dict(zip(df["parameter"], df["value"]))


def run_time(folder: Path) -> datetime:
    try:
        return datetime.strptime(folder.name[:15], "%Y%m%d_%H%M%S")
    except ValueError:
        return datetime.fromtimestamp((folder / "Trades.csv").stat().st_mtime)


def write_paths_js(folder: Path) -> None:
    """Writes <run>/paths.js with each trade's 1m close P&L, for the Trade paths tab."""
    src, out = folder / "TradePaths.csv", folder / "paths.js"
    if out.exists() and out.stat().st_mtime >= src.stat().st_mtime:
        return
    p = pd.read_csv(src, usecols=["trade_id", "bar", "close_points"])
    paths = {int(k): [round(float(v), 2) for v in g.sort_values("bar")["close_points"]] for k, g in p.groupby("trade_id")}
    out.write_text("window.PATHS=window.PATHS||{};PATHS[" + json.dumps(folder.name) + "]="
                   + json.dumps(paths, separators=(",", ":")) + ";", encoding="utf-8")


def write_exc_js(folder: Path) -> None:
    """Writes <run>/exc.js with each trade's running MFE and MAE per 1m bar, for the Replay tab."""
    src, out = folder / "TradePaths.csv", folder / "exc.js"
    if out.exists() and out.stat().st_mtime >= src.stat().st_mtime:
        return
    p = pd.read_csv(src, usecols=["trade_id", "bar", "mfe_points", "mae_points"]).sort_values(["trade_id", "bar"])
    exc = {}
    for k, g in p.groupby("trade_id"):
        exc[int(k)] = [[round(float(v), 2) for v in g["mfe_points"].cummax()],
                       [round(float(v), 2) for v in g["mae_points"].cummin()]]
    out.write_text("window.EXC=window.EXC||{};EXC[" + json.dumps(folder.name) + "]="
                   + json.dumps(exc, separators=(",", ":")) + ";", encoding="utf-8")


def load_runs(root: Path) -> list:
    runs = []
    for file in root.glob("*/TradePaths.csv"):
        folder = file.parent
        if not (folder / "Trades.csv").exists():
            continue
        try:
            t = pd.read_csv(folder / "Trades.csv")
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            continue
        if t.empty:
            continue
        has_atr = "atr_entry" in t.columns
        params = read_params(folder)
        point_value = context_value(params.get("PointValue"), 4)
        rows = []
        for r in t.itertuples():
            atr = float(r.atr_entry) if has_atr and pd.notna(r.atr_entry) and float(r.atr_entry) > 0 else None
            qty = context_value(r.contracts, 0) if "contracts" in t.columns else None
            if "currency" in t.columns:
                cur = context_value(r.currency, 2)
            else:   # older exports: points per contract x point value x contracts
                cur = round(float(r.points) * point_value * qty, 2) if point_value and qty else None
            rows.append([
                int(r.trade_id), int(r.direction), str(r.entry_type),
                str(r.entry_time), str(r.exit_time), round(float(r.points), 4),
                str(r.exit_reason), round(float(r.mfe_points), 4), round(float(r.mae_points), 4),
                round(float(r.minutes), 1), round(atr, 4) if atr else None,
            ] + [context_value(getattr(r, col), d) if col in t.columns else None for col, d in CONTEXT_COLUMNS]
              + [context_value(r.entry_price, 4) if "entry_price" in t.columns else None]
              + [cur, qty])
        try:
            write_paths_js(folder)
        except (OSError, ValueError, KeyError) as ex:
            print(f"paths.js not written for {folder.name}: {ex}")
        try:
            write_exc_js(folder)
        except (OSError, ValueError, KeyError) as ex:
            print(f"exc.js not written for {folder.name}: {ex}")
        runs.append({
            "id": folder.name,
            "time": run_time(folder).strftime("%Y-%m-%d %H:%M"),
            "instrument": params.get("Instrument", ""),
            "chart": params.get("ChartBars", ""),
            "params": {k: v for k, v in params.items() if k not in IGNORED_PARAMS},
            "png": f"{folder.name}/trade_paths.png" if (folder / "trade_paths.png").exists() else None,
            "trades": rows,
        })
    runs.sort(key=lambda r: r["id"])
    return runs


# Price chart tab: 15m bars of every instrument with a 1m CSV in DATA_DIR, read with the replica's loader
# (TestScripts/12, which also stitches the two MES files) and written to <research folder>/prices/<SYM>_15m.js.
DATA_DIR = Path(r"C:\Users\mrwal\Dropbox\Trading\NinjaTrader")
REPLICA_DIR = Path(__file__).resolve().parent.parent / "12_DornellMomentum_Replica"
PRICE_TICKS = {"MES": 0.25, "MNQ": 0.25, "M2K": 0.1, "MYM": 1.0, "MGC": 0.1, "SIL": 0.005, "MCL": 0.01,
               "MBT": 5.0, "M6E": 0.0001}


def write_price_files(root: Path) -> list:
    """Writes prices/<SYM>_15m.js (only when its CSVs are newer) and returns [{sym, file, start, end}].
    Bars are stamped with their close time (NinjaTrader chart time); prices are whole ticks, the close as a
    change from the bar before and open / high / low relative to the close, times as minutes since the bar before."""
    syms = sorted({f.name.split("_")[0].upper() for f in DATA_DIR.glob("*_1MIN.csv")})
    if not syms or not REPLICA_DIR.exists():
        return []
    import importlib
    import numpy as np
    sys.path.insert(0, str(REPLICA_DIR))
    out_dir = root / "prices"
    out_dir.mkdir(exist_ok=True)
    listed = []
    for sym in syms:
        try:
            os.environ["SYM"] = sym
            import data as replica_data
            replica_data = importlib.reload(replica_data)
            src = [Path(p) for p in replica_data.source_files()]
            if not all(p.exists() for p in src):
                continue
            out = out_dir / f"{sym}_15m.js"
            meta = out_dir / f"{sym}_15m.json"
            if out.exists() and meta.exists() and out.stat().st_mtime >= max(p.stat().st_mtime for p in src):
                listed.append(json.loads(meta.read_text(encoding="utf-8")))
                continue
            cache = Path(replica_data.CACHE)
            if cache.exists() and cache.stat().st_mtime < max(p.stat().st_mtime for p in src):
                replica_data.CACHE = str(cache) + ".stale-skip"   # newer CSV: read it, not the old cache
            cwd = os.getcwd()
            os.chdir(REPLICA_DIR)          # the loader keeps its cache next to itself
            try:
                df = replica_data.load()
            finally:
                os.chdir(cwd)
            df = df.rename(columns=str.lower)
            b = df.resample("15min", label="right", closed="right").agg(
                {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
            tick = PRICE_TICKS.get(sym, 0.01)
            q = {k: np.round(b[k].values / tick).astype(np.int64) for k in ("open", "high", "low", "close")}
            mins = (b.index.values.astype("datetime64[m]").astype(np.int64))
            info = {"sym": sym, "file": f"prices/{sym}_15m.js", "tick": tick, "bars": int(len(b)),
                    "start": str(b.index[0])[:16], "end": str(b.index[-1])[:16]}
            payload = {"t0": int(mins[0]), "dt": np.diff(mins).tolist(), "tick": tick,
                       "c0": int(q["close"][0]), "dc": np.diff(q["close"]).tolist(),
                       "o": (q["open"] - q["close"]).tolist(), "h": (q["high"] - q["close"]).tolist(),
                       "l": (q["low"] - q["close"]).tolist()}
            out.write_text("window.PRICES=window.PRICES||{};PRICES[" + json.dumps(sym) + "]="
                           + json.dumps(payload, separators=(",", ":")) + ";", encoding="utf-8")
            meta.write_text(json.dumps(info), encoding="utf-8")
            print(f"price file {out.name}: {info['bars']} bars {info['start']} to {info['end']}")
            listed.append(info)
        except Exception as ex:          # a price file must never stop the dashboard
            print(f"price file for {sym} not written: {ex}")
    return listed


def load_ladder(file: Path):
    """ladder.json from ladder.py, with the time it was made; None when missing or unreadable."""
    if not file.exists():
        return None
    try:
        ladder = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as ex:
        print(f"{file.name} not read: {ex}")
        return None
    ladder["made"] = datetime.fromtimestamp(file.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    return ladder


def build(root: Path) -> Path:
    runs = load_runs(root)
    if not runs:
        sys.exit(f"No strategy runs found under {root}")
    data = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "columns": TRADE_COLUMNS,
        "runs": runs,
        "ladder": load_ladder(LADDER_FILE),
        "prices": write_price_files(root),
    }
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.replace("__DATA__", payload)
    out = root / "dashboard.html"
    out.write_text(html, encoding="utf-8")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", nargs="?", help="research folder (default: ResearchStatistics)")
    parser.add_argument("--open", action="store_true", help="open the dashboard in the browser")
    args = parser.parse_args()
    out = build(Path(args.root) if args.root else RESEARCH_DIR)
    print(f"Dashboard: {out}")
    if args.open:
        os.startfile(out)


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dornell Momentum research dashboard</title>
<style>
.viz-root {
  color-scheme: light;
  --page: #f9f9f9; --surface: #ffffff; --ink: #191919; --ink-2: #666666;
  --grid: #e7e7e7; --axis: #c2c2c2; --ring: rgba(11,11,11,0.10);
  --s1: #257de0; --s2: #f47230;
  --pos: #257de0; --neg: #ec4647; --flat: #a3a3a3;
  --up: #006c10; --down: #dc3c3d; --select: rgba(37,125,224,0.10);
  --band-outer: #cce3fd; --band-inner: #84b9f3;
}
@media (prefers-color-scheme: dark) {
  .viz-root {
    color-scheme: dark;
    --page: #0b0b0b; --surface: #191919; --ink: #efefef; --ink-2: #9c9c9c;
    --grid: #303030; --axis: #474747; --ring: rgba(255,255,255,0.10);
    --s1: #338ced; --s2: #e76624;
    --pos: #338ced; --neg: #eb6263; --flat: #7a7a7a;
    --up: #53c556; --down: #eb6263; --select: rgba(51,140,237,0.16);
    --band-outer: #0e3d7e; --band-inner: #1b64be;
  }
}
* { box-sizing: border-box; }
body { margin: 0; }
.viz-root { background: var(--page); color: var(--ink); min-height: 100vh;
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; padding: 20px 24px 48px; }
h1 { font-size: 20px; margin: 0 0 2px; font-weight: 600; }
h2 { font-size: 14px; margin: 0 0 4px; font-weight: 600; }
.explain { color: var(--ink-2); font-size: 12px; margin: 0 0 10px; }
.sub { color: var(--ink-2); font-size: 12px; font-weight: 400; }
.filters { display: flex; flex-wrap: wrap; gap: 12px 20px; align-items: end; margin: 16px 0 14px; }
.filters label { display: flex; flex-direction: column; gap: 4px; font-size: 12px; color: var(--ink-2); }
input[type=date] { font: inherit; color: var(--ink); background: var(--surface); border: 1px solid var(--ring);
  border-radius: 6px; padding: 5px 8px; }
#pxCanvas { display: block; cursor: crosshair; touch-action: none; user-select: none; }
input[type=number] { font: inherit; color: var(--ink); background: var(--surface); border: 1px solid var(--ring);
  border-radius: 6px; padding: 6px 8px; width: 140px; }
.btn { font: inherit; font-weight: 600; color: #ffffff; background: var(--s1); border: 0; border-radius: 6px;
  padding: 7px 14px; cursor: pointer; }
.btn:hover { filter: brightness(1.08); } .btn:focus-visible { outline: 2px solid var(--ink); outline-offset: 2px; }
a { color: var(--s1); }
.filters label.check { flex-direction: row; align-items: center; gap: 6px; font-size: 13px; color: var(--ink); padding-bottom: 7px; cursor: pointer; }
.check input { width: 16px; height: 16px; margin: 0; accent-color: var(--s1); }
.placeholder { border: 1px dashed var(--axis); border-radius: 8px; display: flex; align-items: center; justify-content: center;
  text-align: center; color: var(--ink-2); font-size: 13px; padding: 24px; }
select { font: inherit; color: var(--ink); background: var(--surface); border: 1px solid var(--ring);
  border-radius: 6px; padding: 6px 8px; min-width: 120px; max-width: 520px; }
.tabs { display: flex; gap: 4px; border-bottom: 1px solid var(--grid); margin: 0 0 16px; flex-wrap: wrap; }
.tabs button { font: inherit; font-size: 13px; color: var(--ink-2); background: none; border: 0;
  padding: 8px 14px; cursor: pointer; border-bottom: 2px solid transparent; margin-bottom: -1px; }
.tabs button:hover { color: var(--ink); }
.tabs button[aria-selected="true"] { color: var(--ink); font-weight: 600; border-bottom-color: var(--s1); }
.tabs button:focus-visible { outline: 2px solid var(--s1); outline-offset: -2px; border-radius: 4px; }
.grid { display: grid; gap: 16px; grid-template-columns: repeat(12, 1fr); }
.card { background: var(--surface); border: 1px solid var(--ring); border-radius: 10px; padding: 16px; min-width: 0; }
.span-12 { grid-column: span 12; } .span-8 { grid-column: span 8; } .span-4 { grid-column: span 4; }
.span-6 { grid-column: span 6; } .span-5 { grid-column: span 5; } .span-7 { grid-column: span 7; }
@media (max-width: 1100px) { .span-8, .span-4, .span-6, .span-5, .span-7 { grid-column: span 12; } }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 16px; }
.tile .label { font-size: 12px; color: var(--ink-2); }
.tile .value { font-size: 26px; font-weight: 600; margin-top: 2px; }
.tile .delta { font-size: 12px; margin-top: 2px; color: var(--ink-2); }
.delta .up { color: var(--up); font-weight: 600; } .delta .down { color: var(--down); font-weight: 600; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--grid); vertical-align: top; }
th { color: var(--ink-2); font-weight: 500; font-size: 12px; position: sticky; top: 0; background: var(--surface); }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
tr.run { cursor: pointer; } tr.run:hover { background: var(--select); }
tr.run.selected { background: var(--select); box-shadow: inset 3px 0 0 var(--s1); }
tr.run.compared { box-shadow: inset 3px 0 0 var(--s2); }
.changes { color: var(--ink-2); font-size: 12px; }
.legend { display: flex; gap: 16px; font-size: 12px; color: var(--ink-2); margin: 0 0 8px; flex-wrap: wrap; }
.legend span::before { content: ""; display: inline-block; width: 14px; height: 2px; margin-right: 6px;
  vertical-align: middle; background: var(--c); border-radius: 1px; }
.legend.dots span::before { width: 8px; height: 8px; border-radius: 50%; }
svg { display: block; }
svg text { fill: var(--ink-2); font-size: 11px; font-variant-numeric: tabular-nums; }
svg text.ref { font-size: 10px; }
.tooltip { position: fixed; pointer-events: none; z-index: 10; background: var(--surface); color: var(--ink);
  border: 1px solid var(--ring); border-radius: 8px; padding: 8px 10px; font-size: 12px;
  box-shadow: 0 4px 16px rgba(0,0,0,0.12); display: none; min-width: 150px; }
.tooltip .t-head { color: var(--ink-2); margin-bottom: 4px; }
.tooltip .t-row { display: flex; align-items: center; gap: 8px; }
.tooltip .t-row b { font-variant-numeric: tabular-nums; }
.tooltip .key { width: 12px; height: 2px; border-radius: 1px; }
.bars { display: grid; grid-template-columns: max-content 1fr max-content; gap: 6px 10px; align-items: center; }
.bars .name { font-size: 12px; white-space: nowrap; }
.bars .name small { color: var(--ink-2); }
.bars .track { position: relative; height: 18px; }
.bars .zero { position: absolute; top: -3px; bottom: -3px; width: 1px; background: var(--axis); }
.bars .bar { position: absolute; top: 2px; height: 14px; border-radius: 4px; outline: none; }
.bars .bar:hover, .bars .bar:focus { filter: brightness(1.12); box-shadow: 0 0 0 2px var(--surface), 0 0 0 3px var(--ink-2); }
.bars .val { font-size: 12px; font-variant-numeric: tabular-nums; text-align: right; }
.png img { width: 100%; height: auto; border-radius: 6px; display: block; }
.empty { color: var(--ink-2); font-size: 13px; }
.scroll { max-height: 640px; overflow: auto; }
.cond th, .cond td { padding: 5px 6px; }
.cond th { position: static; }
.cond th.grp { text-align: center; color: var(--ink); font-weight: 600; border-bottom: 1px solid var(--axis); }
.cond td.first, .cond th.first { border-left: 1px solid var(--grid); }
.cond td.few { opacity: 0.45; }
.cond tr:hover td { background: var(--select); }
.avgcell { display: flex; align-items: center; justify-content: flex-end; gap: 8px; }
.mini { position: relative; width: 64px; height: 12px; flex: none; }
.mini .zero { position: absolute; left: 50%; top: -2px; bottom: -2px; width: 1px; background: var(--axis); }
.mini .bar { position: absolute; top: 1px; height: 10px; }
.gap-yes { color: var(--up); font-weight: 600; } .gap-no { color: var(--down); font-weight: 600; }
.player { display: flex; align-items: center; gap: 14px; }
.player input[type=range] { flex: 1; accent-color: var(--s1); }
.player .pos { font-variant-numeric: tabular-nums; min-width: 150px; text-align: right; font-weight: 600; }
.player .btn { min-width: 92px; }
.ins-grp td { font-weight: 600; color: var(--ink); padding-top: 14px; }
.ins-pos { color: var(--up); } .ins-neg { color: var(--down); }
[hidden] { display: none !important; }
</style>
</head>
<body>
<div class="viz-root">
  <h1>Dornell Momentum research dashboard</h1>
  <div class="sub" id="generated"></div>

  <div class="filters">
    <label>Run <select id="runSel"></select></label>
    <label>Compare with <select id="cmpSel"></select></label>
    <label>Entry type <select id="typeSel"><option value="">All</option></select></label>
    <label>Side <select id="sideSel"><option value="">Both</option><option value="1">Longs</option><option value="-1">Shorts</option></select></label>
  </div>

  <div class="tabs" role="tablist" id="tabs">
    <button role="tab" data-tab="overview">Overview</button>
    <button role="tab" data-tab="excursion">MAE / MFE</button>
    <button role="tab" data-tab="replay">Replay</button>
    <button role="tab" data-tab="paths">Trade paths</button>
    <button role="tab" data-tab="conditions">Conditions</button>
    <button role="tab" data-tab="runs">All runs</button>
    <button role="tab" data-tab="montecarlo">Monte Carlo</button>
    <button role="tab" data-tab="trades">Trades</button>
    <button role="tab" data-tab="instruments">Instruments</button>
    <button role="tab" data-tab="prices">Price chart</button>
  </div>

  <section role="tabpanel" id="tab-overview" class="grid">
    <div class="span-12 tiles" id="tiles"></div>
    <div class="card span-8">
      <h2>Equity curve</h2>
      <p class="explain">Cumulative points, at each trade's exit.</p>
      <div class="legend" id="eqLegend"></div>
      <div id="equity"></div>
    </div>
    <div class="card span-4">
      <h2>Settings that differ from the comparison run</h2>
      <p class="explain">Includes CodeVersion when the strategy's logic changed.</p>
      <div id="diff"></div>
    </div>
    <div class="card span-6">
      <h2>Points by exit reason</h2>
      <p class="explain">Total points per exit; number of trades in brackets.</p>
      <div id="reasons"></div>
    </div>
    <div class="card span-6">
      <h2>Longs vs shorts</h2>
      <p class="explain">Entry-type filter applies; side filter does not.</p>
      <div id="sides"></div>
    </div>
  </section>

  <section role="tabpanel" id="tab-excursion" hidden>
    <form class="filters" id="excForm" style="margin-top:0">
      <label>Units <select id="excUnits">
        <option value="pts">Points</option>
        <option value="atr">ATR multiples (each trade / its ATR at entry)</option>
        <option value="natr">NATR (% of the entry price)</option>
      </select></label>
      <label class="check"><input id="excSplit" type="checkbox"> Split the period in half</label>
    </form>
    <div class="legend dots" id="excLegend"></div>
    <div class="grid" id="excPanels"></div>
  </section>

  <section role="tabpanel" id="tab-replay" hidden>
    <form class="filters" id="rpForm" style="margin-top:0">
      <label>Replay <select id="rpMode">
        <option value="trade">Inside the trade (minutes since entry)</option>
        <option value="calendar">Through the test period (by date)</option>
      </select></label>
      <label>Units <select id="rpUnits">
        <option value="pts">Points</option>
        <option value="atr">ATR multiples</option>
        <option value="natr">NATR (% of the entry price)</option>
      </select></label>
      <label id="rpMinLabel">Minutes to replay <input id="rpMinutes" type="number" min="5" step="5" value="180"></label>
      <label id="rpWinLabel">Highlight trades closed in the last <select id="rpWindow">
        <option value="30">30 days</option><option value="90" selected>90 days</option><option value="180">180 days</option><option value="365">365 days</option>
      </select></label>
      <label>Speed <select id="rpSpeed"><option value="1">Slow</option><option value="2" selected>Normal</option><option value="4">Fast</option></select></label>
    </form>
    <div class="card" id="rpControls" style="margin-bottom:16px">
      <div class="player">
        <button type="button" class="btn" id="rpPlay">&#9654; Play</button>
        <input type="range" id="rpSlider" min="0" max="1" step="any" value="0" aria-label="Replay position">
        <span class="pos" id="rpPos"></span>
      </div>
      <p class="explain" id="rpStatus" style="margin:10px 0 0"></p>
    </div>
    <div class="legend dots" id="rpLegend"></div>
    <div class="grid" id="rpPanels"></div>
  </section>

  <section role="tabpanel" id="tab-paths" hidden>
    <form class="filters" id="pathsForm" style="margin-top:0">
      <label>Minutes since entry to show <input id="pathMinutes" type="number" min="1" step="1" value="180"></label>
      <label class="check"><input id="pathSplit" type="checkbox"> Split the period in half</label>
      <button type="submit" class="btn">Update charts</button>
      <span class="sub" id="pathsNote"></span>
    </form>
    <div class="legend dots" id="pathsLegend"></div>
    <div class="grid" id="pathPanels"></div>
    <div class="sub" id="pngLink" style="margin-top:10px"></div>
  </section>

  <section role="tabpanel" id="tab-conditions" hidden>
    <form class="filters" id="condForm" style="margin-top:0">
      <label class="check"><input id="condSplit" type="checkbox"> Split the period in half</label>
      <span class="sub">Market conditions when each trade was entered, from completed bars only. Filters apply; the comparison run is not used here.</span>
    </form>
    <div class="grid" id="condPanels"></div>
  </section>

  <section role="tabpanel" id="tab-runs" hidden>
    <div class="card">
      <h2>All runs <span class="sub">(click a row to select it; changes are against the run before)</span></h2>
      <div class="scroll"><table id="runs"></table></div>
    </div>
  </section>

  <section role="tabpanel" id="tab-montecarlo" hidden>
    <form class="filters" id="mcForm" style="margin-top:0">
      <label>Simulations <input id="mcRuns" type="number" min="100" max="20000" step="100" value="2000"></label>
      <label>Method <select id="mcMethod">
        <option value="bootstrap">Resample trades (with replacement)</option>
        <option value="shuffle">Shuffle the order (same trades)</option>
      </select></label>
      <button type="submit" class="btn">Run simulation</button>
    </form>
    <p class="explain" id="mcExplain"></p>
    <div class="grid">
      <div class="span-12 tiles" id="mcTiles"></div>
      <div class="card span-12">
        <h2>Range of equity curves</h2>
        <p class="explain">Cumulative points by trade number. Dark band: middle 50% of simulations; light band: middle 90%; line: median. The orange line is the real sequence.</p>
        <div class="legend" id="mcLegend"></div>
        <div id="mcFan"></div>
      </div>
      <div class="card span-6">
        <h2>Final result</h2>
        <p class="explain">Total points at the end of each simulation.</p>
        <div id="mcFinal"></div>
      </div>
      <div class="card span-6">
        <h2>Worst drawdown</h2>
        <p class="explain">Largest fall from a peak in each simulation (points).</p>
        <div id="mcDD"></div>
      </div>
    </div>
  </section>

  <section role="tabpanel" id="tab-trades" hidden>
    <div class="card">
      <h2>Trades in the selected run <span class="sub">(filters apply)</span></h2>
      <div class="scroll"><table id="trades"></table></div>
    </div>
  </section>

  <section role="tabpanel" id="tab-instruments" hidden>
    <form class="filters" id="insForm" style="margin-top:0">
      <label>Instrument 1 <select id="insA"></select></label>
      <label>Instrument 2 <select id="insB"></select></label>
    </form>
    <div class="placeholder" id="insEmpty" hidden>Needs runs of two different instruments (for example MES and MGC) with the export on. Pick two different instruments above.</div>
    <div class="grid" id="insBody">
      <div class="card span-12">
        <h2 id="insTitle">MES vs MGC: the latest NinjaTrader run of each</h2>
        <p class="explain" id="insLede"></p>
        <p class="explain">Each instrument's newest run is used, so a new backtest with the export on replaces it here after the dashboard rebuilds. Dollars are NinjaTrader's P&amp;L of all contracts minus <span id="insComm"></span> commission per contract per round trip (the export has none). ATR = ATR(14) of the chart bars at entry, which puts both instruments on one scale. The run and filters above do not apply to this tab.</p>
      </div>
      <div class="card span-5">
        <h2>Headline numbers</h2>
        <table id="insHead"></table>
      </div>
      <div class="card span-7">
        <h2>Equity curve <span class="sub">(dollars after commission, by exit time)</span></h2>
        <div class="legend" id="insLegend"></div>
        <div id="insEquity"></div>
      </div>
      <div class="card span-6">
        <h2>Settings that differ</h2>
        <p class="explain">Between the two runs, leaving out the instrument itself. Empty = same template.</p>
        <div class="scroll" style="max-height:360px"><table id="insDiff"></table></div>
      </div>
      <div class="card span-6">
        <h2>What the settings mean in ATR</h2>
        <p class="explain">A % of price setting is a different distance in ATR when the instrument's volatility differs. Uses each run's median ATR at entry, in % of the entry price.</p>
        <table id="insScale"></table>
      </div>
      <div class="card span-6">
        <h2>By entry hour <span class="sub">(chart time)</span></h2>
        <div class="scroll" style="max-height:520px"><table class="cond" id="insHour"></table></div>
      </div>
      <div class="card span-6">
        <h2>By entry year</h2>
        <table class="cond" id="insYear"></table>
        <h2 style="margin-top:18px">By exit reason</h2>
        <table class="cond" id="insReason"></table>
      </div>
      <div class="card span-12">
        <h2>Parameter ladder <span class="sub">(your latest runs' settings, backtested in the Python replica)</span></h2>
        <div class="controls"><label>Ladder instrument 1 <select id="ladA"></select></label> <label>Instrument 2 <select id="ladB"></select></label></div>
        <p class="explain" id="ladLede"></p>
        <p class="explain">Each rule needs its own backtest, so these come from the Python replica of the 15m strategy (long only, after $1.30 commission), over the whole data period. Each instrument's rules and values are taken from its latest NinjaTrader run when the ladder is rerun; an instrument with no run of its own (M2K) uses the latest MES run's settings. They change only when you rerun the ladder: double-click "Update MES vs MGC ladder" on the desktop (or run <code>python ladder.py MES MGC M2K</code> in TestScripts/14_Instrument_Profile). It takes about 3 minutes, rebuilds this dashboard and opens it here.</p>
        <p class="empty" id="ladEmpty" hidden>No ladder results yet: run <code>python ladder.py MES MGC</code> in TestScripts/14_Instrument_Profile.</p>
      </div>
      <div class="card span-6 lad-part">
        <h2>Profit factor as each rule is turned on</h2>
        <p class="explain">Cumulative, top to bottom: each row adds one rule to the rows above; the last row is the baseline. Right of the dashed line (PF 1) is profitable. Point at a dot for trades and net.</p>
        <div class="legend dots" id="ladLegend1"></div>
        <div id="ladChart"></div>
      </div>
      <div class="card span-6 lad-part">
        <h2>What each rule adds when all the others are on</h2>
        <p class="explain">Profit factor of the baseline minus the baseline with that one rule taken out. Right = the rule helps, left = it hurts. Does not depend on the ladder's order.</p>
        <div class="legend dots" id="ladLegend2"></div>
        <div id="ladRules"></div>
      </div>
    </div>
  </section>

  <section role="tabpanel" id="tab-prices" hidden>
    <form class="filters" id="pxForm" style="margin-top:0">
      <label>Instrument <select id="pxSym"></select></label>
      <label>From <input type="date" id="pxFrom"></label>
      <label>To <input type="date" id="pxTo"></label>
      <label class="check"><input type="checkbox" id="pxTrades" checked> Trades of the instrument's latest run</label>
      <button class="btn" type="submit">Show</button>
      <button class="btn" type="button" id="pxPrev" title="Same length, earlier">&larr; Earlier</button>
      <button class="btn" type="button" id="pxNext" title="Same length, later">Later &rarr;</button>
      <button class="btn" type="button" id="pxAutoY" title="Fit the price axis to the bars in view">Auto y-axis</button>
    </form>
    <div class="card">
      <h2 id="pxTitle">Price chart</h2>
      <p class="explain" id="pxInfo"></p>
      <div class="legend" id="pxLegend"></div>
      <div id="pxBox" style="position:relative"><canvas id="pxCanvas"></canvas></div>
      <p class="explain" style="margin-top:8px">15m bars from the 1m CSVs in Dropbox\Trading\NinjaTrader (chart time, Stockholm), the same data as the Python replica; MES is the back-adjusted DEC26 level. Nights and weekends without bars are left out of the time axis. MACD(5, 36, 5) of the 15m closes: MACD line, signal line and histogram (MACD minus signal), computed over the whole file, so the first bars of the chosen period are already settled. Every candle is one 15m bar. The chart opens with the whole period when it fits, else its last part; mouse wheel = zoom in and out, drag = move in time. Price axis (right): drag up / down or use the wheel over it to stretch or squeeze the prices, double-click it or press "Auto y-axis" to fit the bars in view again. Zoomed out to more bars than pixels, a candle combines several bars (the title then says how many). Trades: entry &#9650; and exit &#9679; of the instrument's newest NinjaTrader run, joined by a line (green = profit, red = loss); hover for details. A new 1m export is picked up the next time the dashboard is rebuilt.</p>
    </div>
    <div class="card" style="margin-top:16px">
      <h2 id="cxTitle">Moves after MACD crosses, by year</h2>
      <p class="explain">Every MACD(5, 36, 5) histogram zero cross on the 15m bars of the instrument picked above, over its whole file (the dates above do not apply). Move = from the close of the cross bar to the close of the bar where the histogram has turned against the cross the chosen number of bars in a row, in the cross's direction. Each year's crosses are ranked by that move and the top X % shown next to all crosses. ATR = Wilder ATR(14) of the 15m bars at the cross, which puts years and instruments on one scale. Best open = the largest open profit (high for longs, low for shorts) before the end. Bottom X % = the year's worst crosses (the same share); "top ÷ bottom" = how many times bigger the average best move is than the average worst loss, and the two "together" columns add up the moves of both ends and of the middle, which with costs is what trading every cross would give. No costs: about $3 per contract per round trip (commission and a tick of slippage) comes off every move.</p>
      <form class="filters" id="cxForm" style="margin-top:4px">
        <label>Top % <input type="number" id="cxTop" value="20" min="1" max="100" step="1" style="width:90px"></label>
        <label>Side <select id="cxSide"><option value="1">Long crosses (histogram turns positive)</option><option value="-1">Short crosses (histogram turns negative)</option></select></label>
        <label>End: histogram against the cross, bars in a row <input type="number" id="cxBars" value="2" min="1" max="20" step="1" style="width:90px"></label>
        <label>Contracts <input type="number" id="cxQty" value="12" min="1" max="1000" step="1" style="width:90px"></label>
        <button class="btn" type="submit">Update</button>
      </form>
      <div class="scroll"><table id="cxTable"></table></div>
    </div>
  </section>

  <div class="tooltip" id="tip"></div>
</div>

<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("data").textContent);
const C = DATA.columns.reduce((m, c, i) => (m[c] = i, m), {});
const runs = DATA.runs;
const $ = id => document.getElementById(id);
const tip = $("tip");
const fmt = (v, d = 2) => (v > 0 ? "+" : "") + v.toFixed(d);
const el = (tag, attrs = {}, text) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};
const svgEl = (tag, attrs = {}) => {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
};
const svgText = (attrs, text) => { const t = svgEl("text", attrs); t.textContent = text; return t; };
function refLine(svg, px, top, bottom, label, right) {   // dashed reference line; label flips left near the edge
  svg.append(svgEl("line", { x1: px, x2: px, y1: top, y2: bottom, stroke: "var(--ink-2)", "stroke-dasharray": "4 3", opacity: 0.6 }));
  const nearRight = px > right - 40;
  svg.append(svgText({ class: "ref", x: nearRight ? px - 4 : px + 4, y: top + 10, "text-anchor": nearRight ? "end" : "start" }, label));
}
const hideTip = () => { tip.style.display = "none"; };
function showTip(ev) {
  tip.style.display = "block";
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let lx = ev.clientX + 14, ly = ev.clientY + 14;
  if (lx + w > innerWidth - 8) lx = ev.clientX - w - 14;
  if (ly + h > innerHeight - 8) ly = ev.clientY - h - 14;
  tip.style.left = lx + "px"; tip.style.top = ly + "px";
}

// ---- settings changes between runs ---------------------------------------------
function diffParams(a, b) {
  const keys = new Set([...Object.keys(a.params), ...Object.keys(b.params)]);
  const out = [];
  for (const k of [...keys].sort()) if (a.params[k] !== b.params[k]) out.push([k, a.params[k], b.params[k]]);
  return out;
}
const runIndex = id => runs.findIndex(r => r.id === id);
function changeText(i) {
  if (i === 0) return "first run";
  const d = diffParams(runs[i - 1], runs[i]);
  if (!d.length) return "no setting changed";
  return d.map(([k, a, b]) => `${k} ${a ?? "-"} → ${b ?? "-"}`).join(", ");
}
const runLabel = (r, i) => `${r.time} · ${changeText(i)}`;
const param = (run, k) => { const v = parseFloat(run.params[k]); return isFinite(v) ? v : null; };
const paramOn = (run, k) => (run.params[k] || "").toLowerCase() === "true";

// ---- stats -----------------------------------------------------------------------
function filtered(run) {
  const type = $("typeSel").value, side = $("sideSel").value;
  return run.trades.filter(t => (!type || t[C.type] === type) && (!side || t[C.dir] === +side));
}
function stats(trades) {
  const pts = trades.map(t => t[C.pts]);
  const wins = pts.filter(p => p > 0), losses = pts.filter(p => p < 0);   // breakeven (0) is neither
  const grossWin = wins.reduce((a, b) => a + b, 0), grossLoss = -losses.reduce((a, b) => a + b, 0);
  const sorted = [...trades].sort((a, b) => a[C.exit] < b[C.exit] ? -1 : 1);
  let cum = 0, peak = 0, dd = 0;
  for (const t of sorted) { cum += t[C.pts]; peak = Math.max(peak, cum); dd = Math.max(dd, peak - cum); }
  return {
    n: trades.length, total: grossWin - grossLoss, winRate: trades.length ? wins.length / trades.length : 0,
    avgWin: wins.length ? grossWin / wins.length : 0, avgLoss: losses.length ? -grossLoss / losses.length : 0,
    pf: grossLoss > 0 ? grossWin / grossLoss : (grossWin > 0 ? Infinity : 0), maxDD: dd,
  };
}
function niceTicks(min, max, count) {
  const span = max - min || 1, step0 = span / count, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= step0);
  const ticks = []; for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) ticks.push(+v.toFixed(10));
  return ticks;
}
function legendInto(box, series) {
  box.replaceChildren();
  for (const s of series) { const sp = el("span", {}, s.name); sp.style.setProperty("--c", `var(${s.color})`); box.append(sp); }
}

// ---- overview: tiles -----------------------------------------------------------------
function renderTiles(s, c) {
  const box = $("tiles"); box.replaceChildren();
  const items = [
    ["Total points", s.total, c && c.total, v => fmt(v, 2), true],
    ["Trades", s.n, c && c.n, v => String(v), null],
    ["Win rate", s.winRate * 100, c && c.winRate * 100, v => v.toFixed(1) + "%", true],
    ["Profit factor", s.pf, c && c.pf, v => isFinite(v) ? v.toFixed(2) : "∞", true],
    ["Avg win / avg loss", s.avgWin, null, () => `${fmt(s.avgWin)} / ${fmt(s.avgLoss)}`, null],
    ["Max drawdown (pts)", s.maxDD, c && c.maxDD, v => v.toFixed(2), false],
  ];
  for (const [label, v, cv, f, higherIsBetter] of items) {
    const tile = el("div", { class: "card tile" });
    tile.append(el("div", { class: "label" }, label), el("div", { class: "value" }, f(v)));
    const delta = el("div", { class: "delta" });
    if (cv !== null && cv !== undefined && isFinite(v) && isFinite(cv)) {
      const d = v - cv;
      if (Math.abs(d) < 1e-9) delta.textContent = "same as comparison";
      else {
        const good = higherIsBetter === null ? null : (d > 0) === higherIsBetter;
        const span = el("span", { class: good === null ? "" : good ? "up" : "down" },
          (d > 0 ? "▲ " : "▼ ") + (label === "Win rate" ? Math.abs(d).toFixed(1) + " pp" : Math.abs(d).toFixed(label === "Trades" ? 0 : 2)));
        delta.append(span, document.createTextNode(" vs comparison"));
      }
    } else delta.textContent = " ";
    tile.append(delta);
    box.append(tile);
  }
}

// ---- overview: equity curve -----------------------------------------------------------
function equitySeries(trades) {
  const sorted = [...trades].sort((a, b) => a[C.exit] < b[C.exit] ? -1 : 1);
  let cum = 0;
  return sorted.map(t => ({ t: Date.parse(t[C.exit].replace(" ", "T")), v: (cum += t[C.pts]), trade: t }));
}
function renderEquity(series) {
  const box = $("equity"); box.replaceChildren();
  const live = series.filter(s => s.points.length);
  legendInto($("eqLegend"), live.length > 1 ? live : []);
  if (!live.length) { box.append(el("div", { class: "empty" }, "No trades for this filter.")); return; }
  const W = box.clientWidth || 800, H = 300, m = { l: 52, r: 16, t: 10, b: 28 };
  const all = live.flatMap(s => s.points);
  const t0 = Math.min(...all.map(p => p.t)), t1 = Math.max(...all.map(p => p.t));
  const vs = all.map(p => p.v).concat([0]);
  const yt = niceTicks(Math.min(...vs), Math.max(...vs), 5);
  const v0 = Math.min(yt[0], ...vs), v1 = Math.max(yt[yt.length - 1], ...vs);
  const x = t => m.l + (t1 === t0 ? 0 : (t - t0) / (t1 - t0)) * (W - m.l - m.r);
  const y = v => m.t + (1 - (v - v0) / (v1 - v0 || 1)) * (H - m.t - m.b);
  const svg = svgEl("svg", { width: W, height: H, role: "img", "aria-label": "Equity curve" });
  for (const v of yt) {
    svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: v === 0 ? "var(--axis)" : "var(--grid)" }));
    svg.append(svgText({ x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }, v));
  }
  const days = (t1 - t0) / 864e5, xt = 6;
  for (let i = 0; i <= xt; i++) {
    const t = t0 + (t1 - t0) * i / xt;
    svg.append(svgText({ x: x(t), y: H - 8, "text-anchor": i === 0 ? "start" : i === xt ? "end" : "middle" },
      new Date(t).toLocaleDateString(undefined, days > 400 ? { year: "2-digit", month: "short" } : { month: "short", day: "numeric" })));
  }
  for (const s of [...live].reverse()) {
    const pts = [[x(s.points[0].t), y(0)], ...s.points.map(p => [x(p.t), y(p.v)])];
    svg.append(svgEl("path", { d: "M" + pts.map(p => p.join(",")).join("L"), fill: "none",
      stroke: `var(${s.color})`, "stroke-width": 2, "stroke-linejoin": "round" }));
  }
  const cross = svgEl("line", { y1: m.t, y2: H - m.b, stroke: "var(--axis)", visibility: "hidden" });
  svg.append(cross);
  const dots = live.map(s => { const c = svgEl("circle", { r: 4, fill: `var(${s.color})`, stroke: "var(--surface)", "stroke-width": 2, visibility: "hidden" }); svg.append(c); return c; });
  const hit = svgEl("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" });
  svg.append(hit);
  const valueAt = (s, t) => { let last = null; for (const p of s.points) { if (p.t <= t) last = p; else break; } return last; };
  hit.addEventListener("pointermove", ev => {
    const r = svg.getBoundingClientRect(), px = ev.clientX - r.left;
    const t = t0 + (px - m.l) / (W - m.l - m.r) * (t1 - t0);
    const near = live[0].points.reduce((a, p) => Math.abs(p.t - t) < Math.abs(a.t - t) ? p : a);
    cross.setAttribute("x1", x(near.t)); cross.setAttribute("x2", x(near.t)); cross.setAttribute("visibility", "visible");
    tip.replaceChildren(el("div", { class: "t-head" }, new Date(near.t).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })));
    live.forEach((s, i) => {
      const p = valueAt(s, near.t);
      if (p) { dots[i].setAttribute("cx", x(near.t)); dots[i].setAttribute("cy", y(p.v)); dots[i].setAttribute("visibility", "visible"); }
      else dots[i].setAttribute("visibility", "hidden");
      const row = el("div", { class: "t-row" }); const key = el("span", { class: "key" }); key.style.background = `var(${s.color})`;
      row.append(key, el("b", {}, p ? fmt(p.v) : "–"), el("span", {}, s.name)); tip.append(row);
    });
    const tr = near.trade;
    tip.append(el("div", { class: "t-head", style: "margin-top:6px" },
      `Trade ${tr[C.id]} (${tr[C.type]} ${tr[C.dir] > 0 ? "long" : "short"}): ${fmt(tr[C.pts])} pts, ${tr[C.reason]}`));
    showTip(ev);
  });
  hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); dots.forEach(d => d.setAttribute("visibility", "hidden")); hideTip(); });
  box.append(svg);
}

// ---- overview: exit reasons, sides, settings diff ----------------------------------------
function renderReasons(trades) {
  const box = $("reasons"); box.replaceChildren();
  if (!trades.length) { box.append(el("div", { class: "empty" }, "No trades for this filter.")); return; }
  const g = {};
  for (const t of trades) { const k = t[C.reason]; (g[k] = g[k] || { n: 0, sum: 0 }); g[k].n++; g[k].sum += t[C.pts]; }
  const rows = Object.entries(g).sort((a, b) => b[1].sum - a[1].sum);
  const lo = Math.min(0, ...rows.map(r => r[1].sum)), hi = Math.max(0, ...rows.map(r => r[1].sum));
  const span = hi - lo || 1, zero = (0 - lo) / span * 100;
  const grid = el("div", { class: "bars" });
  for (const [name, v] of rows) {
    const nm = el("div", { class: "name" }, name + " "); nm.append(el("small", {}, `(${v.n})`));
    const track = el("div", { class: "track" });
    const z = el("div", { class: "zero" }); z.style.left = zero + "%"; track.append(z);
    const bar = el("div", { class: "bar", tabindex: "0", "aria-label": `${name}: ${v.n} trades, ${fmt(v.sum)} points` });
    const w = Math.abs(v.sum) / span * 100;
    bar.style.left = (v.sum >= 0 ? zero : zero - w) + "%"; bar.style.width = Math.max(w, 0.4) + "%";
    bar.style.background = v.sum >= 0 ? "var(--pos)" : "var(--neg)";
    const show = ev => {
      tip.replaceChildren(el("div", { class: "t-head" }, name));
      tip.append(el("div", {}, `${fmt(v.sum)} pts total`), el("div", {}, `${v.n} trades, avg ${fmt(v.sum / v.n)} pts`));
      if (ev.clientX === undefined) { const r = bar.getBoundingClientRect(); ev = { clientX: r.right, clientY: r.top }; }
      showTip(ev);
    };
    bar.addEventListener("pointermove", show); bar.addEventListener("focus", show);
    bar.addEventListener("pointerleave", hideTip); bar.addEventListener("blur", hideTip);
    track.append(bar);
    grid.append(nm, track, el("div", { class: "val" }, fmt(v.sum, 1)));
  }
  box.append(grid);
}
function renderSides(run) {
  const type = $("typeSel").value;
  const base = run.trades.filter(t => !type || t[C.type] === type);
  const st = [["Longs", base.filter(t => t[C.dir] > 0)], ["Shorts", base.filter(t => t[C.dir] < 0)], ["All", base]].map(([n, t]) => [n, stats(t)]);
  const tbl = el("table");
  const head = el("tr"); head.append(el("th")); for (const [n] of st) head.append(el("th", { class: "num" }, n));
  tbl.append(head);
  const lines = [
    ["Trades", s => String(s.n)], ["Win rate", s => (s.winRate * 100).toFixed(1) + "%"],
    ["Total points", s => fmt(s.total)], ["Avg win", s => fmt(s.avgWin)], ["Avg loss", s => fmt(s.avgLoss)],
    ["Profit factor", s => isFinite(s.pf) ? s.pf.toFixed(2) : "∞"], ["Max drawdown", s => s.maxDD.toFixed(2)],
  ];
  for (const [label, f] of lines) {
    const tr = el("tr"); tr.append(el("td", {}, label));
    for (const [, s] of st) tr.append(el("td", { class: "num" }, f(s)));
    tbl.append(tr);
  }
  $("sides").replaceChildren(tbl);
}
function renderDiff(run, cmp) {
  const box = $("diff"); box.replaceChildren();
  if (!cmp) { box.append(el("div", { class: "empty" }, "No comparison run selected.")); return; }
  const d = diffParams(cmp, run);
  if (!d.length) { box.append(el("div", { class: "empty" }, "Same settings and code version.")); return; }
  const tbl = el("table");
  const h = el("tr"); h.append(el("th", {}, "Setting"), el("th", { class: "num" }, "Comparison"), el("th", { class: "num" }, "Selected")); tbl.append(h);
  for (const [k, a, b] of d) { const tr = el("tr"); tr.append(el("td", {}, k), el("td", { class: "num" }, a ?? "-"), el("td", { class: "num" }, b ?? "-")); tbl.append(tr); }
  box.append(tbl);
}

// ---- MAE / MFE: scatter ----------------------------------------------------------------
const OUTCOMES = [["win", "Winners", "--pos"], ["flat", "Breakeven", "--flat"], ["loss", "Losers", "--neg"]];
const outcome = p => p > 0 ? "win" : p < 0 ? "loss" : "flat";
function scatter(box, trades, xKey, opts) {
  box.replaceChildren();
  if (!trades.length) { box.append(el("div", { class: "empty" }, "No trades for this filter.")); return; }
  const W = box.clientWidth || 600, H = 340, m = { l: 48, r: 16, t: 12, b: 40 };
  const dom = opts.domain || trades;   // range source, so split halves share axes
  const xs = dom.map(t => t[xKey]).concat(opts.xRefs.map(r => r.v), [0]);
  const ys = dom.map(t => t[C.pts]).concat([0]);
  const xt = niceTicks(Math.min(...xs), Math.max(...xs), 6), yt = niceTicks(Math.min(...ys), Math.max(...ys), 6);
  const x0 = Math.min(xt[0], ...xs), x1 = Math.max(xt[xt.length - 1], ...xs);
  const y0 = Math.min(yt[0], ...ys), y1 = Math.max(yt[yt.length - 1], ...ys);
  const x = v => m.l + (v - x0) / (x1 - x0 || 1) * (W - m.l - m.r);
  const y = v => m.t + (1 - (v - y0) / (y1 - y0 || 1)) * (H - m.t - m.b);
  const svg = svgEl("svg", { width: W, height: H, role: "img", "aria-label": opts.label });
  for (const v of yt) {
    svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: v === 0 ? "var(--axis)" : "var(--grid)" }));
    svg.append(svgText({ x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }, v));
  }
  for (const v of xt) {
    svg.append(svgEl("line", { x1: x(v), x2: x(v), y1: m.t, y2: H - m.b, stroke: v === 0 ? "var(--axis)" : "var(--grid)" }));
    svg.append(svgText({ x: x(v), y: H - m.b + 16, "text-anchor": "middle" }, v));
  }
  svg.append(svgText({ x: m.l + (W - m.l - m.r) / 2, y: H - 4, "text-anchor": "middle" }, opts.xTitle));
  svg.append(svgText({ x: 12, y: m.t + (H - m.t - m.b) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${m.t + (H - m.t - m.b) / 2})` }, opts.yTitle || "final result (points)"));
  if (opts.diagonal) {   // exit at the best point = no giveback
    const a = Math.max(x0, y0, 0), b = Math.min(x1, y1);
    if (b > a) svg.append(svgEl("line", { x1: x(a), y1: y(a), x2: x(b), y2: y(b), stroke: "var(--axis)", "stroke-dasharray": "2 3" }));
  }
  for (const r of opts.xRefs) {
    refLine(svg, x(r.v), m.t, H - m.b, r.label, W - m.r);
  }
  const pts = trades.map(t => ({ t, px: x(t[xKey]), py: y(t[C.pts]) }));
  for (const [cls, , color] of OUTCOMES)   // winners drawn last, on top
    for (const p of pts) if (outcome(p.t[C.pts]) === cls)
      svg.append(svgEl("circle", { cx: p.px, cy: p.py, r: 4, fill: `var(${color})`, "fill-opacity": 0.7, stroke: "var(--surface)", "stroke-width": 1 }));
  const ring = svgEl("circle", { r: 7, fill: "none", stroke: "var(--ink)", "stroke-width": 1.5, visibility: "hidden" });
  svg.append(ring);
  const hit = svgEl("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" });
  svg.append(hit);
  hit.addEventListener("pointermove", ev => {   // nearest dot within 24 px
    const r = svg.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
    let best = null, bd = 24 * 24;
    for (const p of pts) { const d = (p.px - mx) ** 2 + (p.py - my) ** 2; if (d < bd) { bd = d; best = p; } }
    if (!best) { ring.setAttribute("visibility", "hidden"); hideTip(); return; }
    ring.setAttribute("cx", best.px); ring.setAttribute("cy", best.py); ring.setAttribute("visibility", "visible");
    const t = best.t;
    tip.replaceChildren(el("div", { class: "t-head" }, `Trade ${t[C.id]} · ${t[C.type]} ${t[C.dir] > 0 ? "long" : "short"} · ${t[C.entry]}`));
    for (const [label, v] of [["final", t[C.pts]], ["best (MFE)", t[C.mfe]], ["worst (MAE)", t[C.mae]]]) {
      const row = el("div", { class: "t-row" }); row.append(el("b", {}, fmt(v, opts.digits || 2)), el("span", {}, label)); tip.append(row);
    }
    tip.append(el("div", { class: "t-head", style: "margin-top:4px" }, `${t[C.reason]}, ${t[C.min]} min`));
    showTip(ev);
  });
  hit.addEventListener("pointerleave", () => { ring.setAttribute("visibility", "hidden"); hideTip(); });
  box.append(svg);
}

// ---- MAE / MFE: share curves ---------------------------------------------------------------
function shareCurve(values) {   // values >= 0; returns [[x, % of values >= x]]
  if (!values.length) return [];
  const max = Math.max(...values), step = max > 80 ? 1 : max > 25 ? 0.25 : max > 2 ? 0.05 : 0.005, out = [];
  for (let v = 0; v <= max + 1e-9; v += step) out.push([v, values.filter(a => a >= v - 1e-9).length / values.length * 100]);
  return out;
}
function curveChart(box, series, opts) {
  box.replaceChildren();
  const live = series.filter(s => s.pts.length);
  if (!live.length) { box.append(el("div", { class: "empty" }, opts.emptyText || "No trades for this filter.")); return; }
  const W = box.clientWidth || 600, H = 280, m = { l: 44, r: 16, t: 12, b: 40 };
  const xmax = Math.max(opts.xmax || 0, ...live.map(s => s.pts[s.pts.length - 1][0]), ...opts.xRefs.map(r => r.v));
  const xt = niceTicks(0, opts.xLimit ? Math.min(xmax, opts.xLimit) : xmax, 6);
  const x1 = Math.max(xt[xt.length - 1], opts.minX || 1);
  const x = v => m.l + v / x1 * (W - m.l - m.r);
  const y = v => m.t + (1 - v / 100) * (H - m.t - m.b);
  const svg = svgEl("svg", { width: W, height: H, role: "img", "aria-label": opts.label });
  for (const v of [0, 25, 50, 75, 100]) {
    svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: v === 0 ? "var(--axis)" : "var(--grid)" }));
    svg.append(svgText({ x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }, v + "%"));
  }
  for (const v of xt) svg.append(svgText({ x: x(v), y: H - m.b + 16, "text-anchor": "middle" }, v));
  svg.append(svgText({ x: m.l + (W - m.l - m.r) / 2, y: H - 4, "text-anchor": "middle" }, opts.xTitle));
  for (const r of opts.xRefs) if (r.v <= x1) {
    refLine(svg, x(r.v), m.t, H - m.b, r.label, W - m.r);
  }
  const clip = s => s.pts.filter(p => p[0] <= x1);
  for (const s of [...live].reverse())
    svg.append(svgEl("path", { d: "M" + clip(s).map(p => `${x(p[0])},${y(p[1])}`).join("L"), fill: "none",
      stroke: `var(${s.color})`, "stroke-width": 2, "stroke-linejoin": "round" }));
  const cross = svgEl("line", { y1: m.t, y2: H - m.b, stroke: "var(--axis)", visibility: "hidden" });
  svg.append(cross);
  const dots = live.map(s => { const c = svgEl("circle", { r: 4, fill: `var(${s.color})`, stroke: "var(--surface)", "stroke-width": 2, visibility: "hidden" }); svg.append(c); return c; });
  const hit = svgEl("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" });
  svg.append(hit);
  hit.addEventListener("pointermove", ev => {
    const r = svg.getBoundingClientRect();
    const xv = Math.max(0, Math.min(x1, (ev.clientX - r.left - m.l) / (W - m.l - m.r) * x1));
    const snap = opts.snap || 0.25, xs = +(Math.round(xv / snap) * snap).toFixed(4);
    cross.setAttribute("x1", x(xs)); cross.setAttribute("x2", x(xs)); cross.setAttribute("visibility", "visible");
    tip.replaceChildren(el("div", { class: "t-head" }, opts.tipHead(xs)));
    live.forEach((s, i) => {
      const p = s.pts.reduce((a, q) => q[0] <= xs + 1e-9 ? q : a, s.pts[0]);
      dots[i].setAttribute("cx", x(xs)); dots[i].setAttribute("cy", y(p[1])); dots[i].setAttribute("visibility", "visible");
      const row = el("div", { class: "t-row" }); const key = el("span", { class: "key" }); key.style.background = `var(${s.color})`;
      row.append(key, el("b", {}, p[1].toFixed(1) + "%"), el("span", {}, s.name)); tip.append(row);
    });
    showTip(ev);
  });
  hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); dots.forEach(d => d.setAttribute("visibility", "hidden")); hideTip(); });
  box.append(svg);
}
// The whole test, or its two halves by entry time (midpoint of the first and last entry).
// keep() works on any trade, so a comparison run is cut at the same dates.
function periodsFor(trades, split) {
  const entryMs = t => Date.parse(t[C.entry].replace(" ", "T"));
  const day = ms => new Date(ms).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
  if (!trades.length) return { split: false, periods: [{ label: "", keep: () => true }] };
  const times = trades.map(entryMs), tFirst = Math.min(...times), tLast = Math.max(...times), mid = tFirst + (tLast - tFirst) / 2;
  if (!split || trades.length < 2) return { split: false, periods: [{ label: `${day(tFirst)} – ${day(tLast)}`, keep: () => true }] };
  return { split: true, periods: [
    { label: `first half, ${day(tFirst)} – ${day(mid)}`, keep: t => entryMs(t) < mid },
    { label: `second half, ${day(mid)} – ${day(tLast)}`, keep: t => entryMs(t) >= mid }] };
}
function placeholderCard(title, height) {
  const ph = el("div", { class: "card span-6" });
  ph.append(el("h2", {}, title), el("p", { class: "explain" }, "\u00a0"));
  const msg = el("div", { class: "placeholder" },
    "Tick \u201cSplit the period in half\u201d above to compare the first and second half of the test period here.");
  msg.style.height = height + "px";
  ph.append(msg);
  return ph;
}
// Trades in other units: points / ATR at entry (ATR multiples), or points / entry price * 100
// (NATR, % of the entry price). Trades without that value (older exports) are left out.
const unitDivisor = (t, mode) => mode === "atr" ? t[C.atr] : t[C.eprice] > 0 ? t[C.eprice] / 100 : null;
function inUnits(trades, mode) {
  return trades.filter(t => unitDivisor(t, mode) > 0).map(t => {
    const c = t.slice(), a = unitDivisor(t, mode);
    c[C.pts] = t[C.pts] / a; c[C.mfe] = t[C.mfe] / a; c[C.mae] = t[C.mae] / a;
    return c;
  });
}
function renderExcursion(run, cmp) {
  const mode = $("excUnits").value, atrMode = mode === "atr", natrMode = mode === "natr", scaled = atrMode || natrMode;
  let f = filtered(run), fc = cmp ? filtered(cmp) : null;
  if (scaled) {
    const what = atrMode ? "ATR" : "entry price";
    const missing = f.filter(t => !(unitDivisor(t, mode) > 0)).length;
    f = inUnits(f, mode); fc = fc ? inUnits(fc, mode) : null;
    if (fc && !fc.length) fc = null;
    if (!f.length) {
      $("excLegend").replaceChildren();
      $("excPanels").replaceChildren(el("div", { class: "card span-12 empty" },
        `This run has no ${what} at entry: it was exported before that was added. Run the backtest again to use ${atrMode ? "ATR multiples" : "NATR"}.`));
      return;
    }
    if (missing) $("excPanels").dataset.note = `${missing} trades without ${what} left out`;
  }
  const U = atrMode ? "ATR" : natrMode ? "NATR %" : "points", u = atrMode ? " ATR" : natrMode ? "% NATR" : " points";
  const snap = atrMode ? 0.05 : natrMode ? 0.005 : 0.25, xLimit = atrMode ? 8 : natrMode ? 1 : 60;
  const minX = natrMode ? 0.1 : 1, digits = natrMode ? 3 : 2;
  const legend = $("excLegend"); legend.replaceChildren();
  for (const [cls, name, color] of OUTCOMES) {
    const n = f.filter(t => outcome(t[C.pts]) === cls).length;
    const sp = el("span", {}, `${name} (${n})`); sp.style.setProperty("--c", `var(${color})`); legend.append(sp);
  }
  const t1 = paramOn(run, "EnableTarget1") ? param(run, "Target1Points") : null;
  const t2 = paramOn(run, "EnableTarget2") ? param(run, "Target2Points") : null;
  const stop = paramOn(run, "EnableStopLoss") && (run.params.StopType || "Points") === "Points" ? param(run, "StopPoints") : null;
  // partial sales: drawn in the unit they are set in (v2: NATR; earlier v2 runs: points)
  const partial = (i, key) => param(run, `Partial${i}Percent`) > 0 && run.params[`Partial${i}${key}`] !== undefined ? param(run, `Partial${i}${key}`) : null;
  const pKey = natrMode ? "NATR" : !scaled ? "Points" : null;
  const p1 = pKey ? partial(1, pKey) : null, p2 = pKey ? partial(2, pKey) : null;
  const mfeRefs = (atrMode ? [] : natrMode ? [] : [t1 !== null && { v: t1, label: "T1" }, t2 !== null && { v: t2, label: "T2" }])
    .concat([p1 !== null && { v: p1, label: "P1" }, p2 !== null && { v: p2, label: "P2" }]).filter(Boolean);
  // v2: the stop is in NATR (StopNATR, 0 = off); drawn in the NATR view
  const stopNatr = natrMode && param(run, "StopNATR") > 0 ? param(run, "StopNATR") : null;
  const stopV = !scaled ? stop : stopNatr;
  const stopRefs = stopV !== null ? [{ v: -stopV, label: "stop" }] : [];
  const stopPos = stopV !== null ? [{ v: stopV, label: "stop" }] : [];
  const { split, periods } = periodsFor(f, $("excSplit").checked);
  // shared axes: every card is scaled to the whole filtered run (and the comparison run for curves)
  const both = fc ? f.concat(fc) : f;
  const mfeMax = Math.max(0, ...both.map(t => t[C.mfe]));
  const maeMax = Math.max(0, ...both.filter(t => t[C.pts] > 0).map(t => -t[C.mae]));
  const curveSets = per => {
    const sets = [{ name: "Selected: " + run.time, color: "--s1", trades: f.filter(per.keep) }];
    if (fc) sets.push({ name: "Comparison: " + cmp.time, color: "--s2", trades: fc.filter(per.keep) });
    return sets;
  };
  const kinds = [
    { title: "MFE: best open profit vs final result", height: 340,
      explain: "Each dot is a trade. Dots far below the diagonal gave back most of their best move." + (mfeRefs.length ? " Dashed: " + mfeRefs.map(r => r.label).join(", ") + "." : ""),
      draw: (holder, per) => scatter(holder, f.filter(per.keep), C.mfe, { label: "MFE vs result", domain: f, yTitle: `final result (${U})`,
        xTitle: `best open profit during the trade, MFE (${U})`, xRefs: mfeRefs, diagonal: true, digits }) },
    { title: "MAE: worst open loss vs final result", height: 340,
      explain: "How far each trade went against you first. Winners on the left needed room." + (stopRefs.length ? " Dashed: the stop." : ""),
      draw: (holder, per) => scatter(holder, f.filter(per.keep), C.mae, { label: "MAE vs result", domain: f, yTitle: `final result (${U})`,
        xTitle: `worst open loss during the trade, MAE (${U})`, xRefs: stopRefs, digits }) },
    { title: "How many trades reached each profit level", height: 280, legend: true,
      explain: `Share of trades whose best open profit reached at least X${u}. Read a target here.`,
      draw: (holder, per, legendBox) => {
        const series = curveSets(per).map(s => ({ name: s.name, color: s.color, pts: shareCurve(s.trades.map(t => Math.max(0, t[C.mfe]))) }));
        legendInto(legendBox, series.length > 1 ? series : []);
        curveChart(holder, series, { label: "Share of trades reaching each profit level", xTitle: `best open profit reached, at least (${U})`,
          xRefs: mfeRefs, xLimit, minX, xmax: mfeMax, snap, tipHead: v => `Reached at least +${v}${u}` });
      } },
    { title: "How far winners went against you first", height: 280, legend: true,
      explain: `Share of winning trades whose worst point was at least X${u} against you: a stop of X${u} would have cut them. Winners can only go as deep as the stop used in that run.`,
      draw: (holder, per, legendBox) => {
        const series = curveSets(per).map(s => ({ name: s.name, color: s.color,
          pts: shareCurve(s.trades.filter(t => t[C.pts] > 0).map(t => Math.max(0, -t[C.mae]))) }));
        legendInto(legendBox, series.length > 1 ? series : []);
        curveChart(holder, series, { label: "Share of winners going against you", xTitle: `went against you first, at least (${U})`,
          xRefs: stopPos, xLimit: natrMode ? xLimit : undefined, minX, xmax: maeMax, snap,
          tipHead: v => `Winners that first went ${v}${u} or more against you`, emptyText: "No winning trades in this period." });
      } },
  ];
  const box = $("excPanels"); box.replaceChildren();
  if (scaled) {
    const note = el("p", { class: "explain span-12" }, (atrMode
        ? "Each trade is divided by the chart-bar ATR when it was entered, so periods with different volatility compare fairly. "
        : "Each trade is shown as % of its entry price (0.17 = 12 points at 7050), the unit of the partial sales and the time exit. ")
      + "Settings fixed in points (T1, T2" + (atrMode ? ", the stop, the partial sales" : ", a stop in points") + ") are not drawn here." + (box.dataset.note ? ` (${box.dataset.note}.)` : ""));
    delete box.dataset.note;
    box.append(note);
  }
  for (const k of kinds) {   // left: whole period or first half; right: second half or placeholder
    for (const per of periods) {
      const card = el("div", { class: "card span-6" });
      const n = f.filter(per.keep).length;
      const h = el("h2", {}, k.title + " "); h.append(el("span", { class: "sub" }, `${per.label} · ${n} trades`));
      card.append(h, el("p", { class: "explain" }, k.explain));
      const legendBox = el("div", { class: "legend" });
      if (k.legend) card.append(legendBox);
      const holder = el("div"); card.append(holder); box.append(card);
      k.draw(holder, per, legendBox);
    }
    if (!split) box.append(placeholderCard(k.title + ": second period", k.height));
  }
}

// ---- Replay: MAE / MFE played back with a time slider ------------------------------------------
// Two modes. Inside the trade: minute m after entry, each trade's running MFE / MAE (from exc.js,
// 1m highs and lows) and open P&L (from paths.js, 1m closes); trades that have exited are faded at
// their final values. Through the test period: trades closed up to day d, the last N days highlighted.
const RP = { timer: null, pos: 0, max: 1, step: 1, update: null, key: "" };
function rpStop() {
  if (RP.timer) clearInterval(RP.timer);
  RP.timer = null;
  $("rpPlay").innerHTML = "&#9654; Play";
}
function rpSeek(v) {
  RP.pos = Math.max(0, Math.min(RP.max, v));
  $("rpSlider").value = RP.pos;
  if (RP.update) RP.update(RP.pos);
}
function rpToggle() {
  if (RP.timer) { rpStop(); return; }
  if (RP.pos >= RP.max - 1e-9) rpSeek(0);
  $("rpPlay").innerHTML = "&#10074;&#10074; Pause";
  RP.timer = setInterval(() => {
    rpSeek(RP.pos + RP.step * +$("rpSpeed").value);
    if (RP.pos >= RP.max - 1e-9) rpStop();
  }, 80);
}
function rpPlayer(key, max, step, startAtEnd, update) {   // keeps the position when only units or size change
  const same = RP.key === key;
  RP.key = key; RP.max = max; RP.step = step; RP.update = update;
  $("rpSlider").max = max;
  rpSeek(same ? Math.min(RP.pos, max) : startAtEnd ? max : 0);
}
function loadReplayData(run, done, fail) {
  const need = [];
  if (!(window.PATHS && PATHS[run.id])) need.push("paths.js");
  if (!(window.EXC && EXC[run.id])) need.push("exc.js");
  let left = need.length, failed = false;
  if (!left) { done(); return; }
  for (const f of need) {
    const sc = document.createElement("script");
    sc.src = run.id + "/" + f;
    sc.onload = () => { if (--left === 0 && !failed) done(); };
    sc.onerror = () => { if (!failed) { failed = true; fail(); } };
    document.head.append(sc);
  }
}
function quantile(a, p) {
  if (!a.length) return 0;
  const s = [...a].sort((u, v) => u - v);
  return s[Math.min(s.length - 1, Math.max(0, Math.round(p * (s.length - 1))))];
}
// Empty scatter frame. Values outside the range are drawn on the edge.
function rpFrame(box, o) {
  const W = box.clientWidth || 600, H = o.H || 340, m = { l: 52, r: 16, t: 12, b: 40 };
  const xt = niceTicks(o.x0, o.x1, 6), yt = niceTicks(o.y0, o.y1, 6);
  const x0 = Math.min(xt[0], o.x0), x1 = Math.max(xt[xt.length - 1], o.x1);
  const y0 = Math.min(yt[0], o.y0), y1 = Math.max(yt[yt.length - 1], o.y1);
  const x = v => m.l + (Math.max(x0, Math.min(x1, v)) - x0) / (x1 - x0 || 1) * (W - m.l - m.r);
  const y = v => m.t + (1 - (Math.max(y0, Math.min(y1, v)) - y0) / (y1 - y0 || 1)) * (H - m.t - m.b);
  const svg = svgEl("svg", { width: W, height: H, role: "img", "aria-label": o.label });
  for (const v of yt) {
    svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: v === 0 ? "var(--axis)" : "var(--grid)" }));
    svg.append(svgText({ x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }, v));
  }
  for (const v of xt) {
    svg.append(svgEl("line", { x1: x(v), x2: x(v), y1: m.t, y2: H - m.b, stroke: v === 0 ? "var(--axis)" : "var(--grid)" }));
    svg.append(svgText({ x: x(v), y: H - m.b + 16, "text-anchor": "middle" }, v));
  }
  svg.append(svgText({ x: m.l + (W - m.l - m.r) / 2, y: H - 4, "text-anchor": "middle" }, o.xTitle));
  const cy = m.t + (H - m.t - m.b) / 2;
  svg.append(svgText({ x: 12, y: cy, "text-anchor": "middle", transform: `rotate(-90 12 ${cy})` }, o.yTitle));
  if (o.diagonal) {
    const a = Math.max(x0, y0, 0), b = Math.min(x1, y1);
    if (b > a) svg.append(svgEl("line", { x1: x(a), y1: y(a), x2: x(b), y2: y(b), stroke: "var(--axis)", "stroke-dasharray": "2 3" }));
  }
  for (const r of o.xRefs || []) if (r.v >= x0 && r.v <= x1) refLine(svg, x(r.v), m.t, H - m.b, r.label, W - m.r);
  for (const r of o.yRefs || []) if (r.v >= y0 && r.v <= y1) {
    svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: y(r.v), y2: y(r.v), stroke: "var(--ink-2)", "stroke-dasharray": "4 3", opacity: 0.6 }));
    svg.append(svgText({ class: "ref", x: W - m.r - 4, y: y(r.v) - 4, "text-anchor": "end" }, r.label));
  }
  const layer = svgEl("g"); svg.append(layer);
  box.append(svg);
  return { svg, layer, x, y, W, H, m };
}
// One circle per item; place(i) returns { x, y, r, op, show } in data units for the current position.
function rpDots(fr, items, colorOf, describe) {
  const dots = items.map(it => {
    const c = svgEl("circle", { r: 4, fill: `var(${colorOf(it)})`, stroke: "var(--surface)", "stroke-width": 1 });
    fr.layer.append(c); return c;
  });
  const pos = items.map(() => ({ px: 0, py: 0, show: false }));
  const ring = svgEl("circle", { r: 7, fill: "none", stroke: "var(--ink)", "stroke-width": 1.5, visibility: "hidden" });
  const hit = svgEl("rect", { x: fr.m.l, y: fr.m.t, width: fr.W - fr.m.l - fr.m.r, height: fr.H - fr.m.t - fr.m.b, fill: "transparent" });
  fr.svg.append(ring, hit);
  let hover = null;
  const showHover = ev => {
    const r = fr.svg.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
    let best = -1, bd = 24 * 24;
    pos.forEach((p, i) => { if (!p.show) return; const d = (p.px - mx) ** 2 + (p.py - my) ** 2; if (d < bd) { bd = d; best = i; } });
    if (best < 0) { ring.setAttribute("visibility", "hidden"); hideTip(); hover = null; return; }
    hover = ev;
    ring.setAttribute("cx", pos[best].px); ring.setAttribute("cy", pos[best].py); ring.setAttribute("visibility", "visible");
    tip.replaceChildren(...describe(items[best], best)); showTip(ev);
  };
  hit.addEventListener("pointermove", showHover);
  hit.addEventListener("pointerleave", () => { hover = null; ring.setAttribute("visibility", "hidden"); hideTip(); });
  return place => {
    items.forEach((it, i) => {
      const s = place(it, i), c = dots[i], p = pos[i];
      p.show = s.show;
      if (!s.show) { c.setAttribute("visibility", "hidden"); return; }
      p.px = fr.x(s.x); p.py = fr.y(s.y);
      c.setAttribute("visibility", "visible"); c.setAttribute("cx", p.px); c.setAttribute("cy", p.py);
      c.setAttribute("r", s.r); c.setAttribute("fill-opacity", s.op); c.setAttribute("stroke-opacity", s.op);
    });
    if (hover) showHover(hover);   // keep the tooltip on the dot under the pointer while playing
  };
}
function tipLines(head, rows, foot) {
  const out = [el("div", { class: "t-head" }, head)];
  for (const [label, v] of rows) { const row = el("div", { class: "t-row" }); row.append(el("b", {}, v), el("span", {}, label)); out.push(row); }
  if (foot) out.push(el("div", { class: "t-head", style: "margin-top:4px" }, foot));
  return out;
}
function rpRefs(run, units) {   // partial sales (profit side) and the stop, in the units they are set in
  const key = units === "natr" ? "NATR" : units === "pts" ? "Points" : null;
  const part = i => key && param(run, `Partial${i}Percent`) > 0 && param(run, `Partial${i}${key}`) > 0 ? param(run, `Partial${i}${key}`) : null;
  const stop = units === "natr" ? param(run, "StopNATR")
    : units === "pts" && paramOn(run, "EnableStopLoss") && (run.params.StopType || "Points") === "Points" ? param(run, "StopPoints") : null;
  return { profit: [[part(1), "P1"], [part(2), "P2"]].filter(r => r[0] !== null).map(([v, label]) => ({ v, label })),
           stop: stop > 0 ? stop : null };
}
function rpCard(box, title, explain, span) {
  const card = el("div", { class: "card " + (span || "span-6") });
  card.append(el("h2", {}, title), el("p", { class: "explain" }, explain));
  const holder = el("div"); card.append(holder); box.append(card);
  return holder;
}
function rpLegend(f, extra) {
  const legend = $("rpLegend"); legend.replaceChildren();
  for (const [cls, name, color] of OUTCOMES) {
    const sp = el("span", {}, `${name} (${f.filter(t => outcome(t[C.pts]) === cls).length})`);
    sp.style.setProperty("--c", `var(${color})`); legend.append(sp);
  }
  if (extra) legend.append(el("span", { class: "sub", style: "--c: transparent" }, extra));
}
const outColor = t => OUTCOMES.find(o => o[0] === outcome(t[C.pts]))[2];
const byOutcome = arr => { const ord = { win: 0, flat: 1, loss: 2 }; return [...arr].sort((a, b) => ord[outcome(a.t[C.pts])] - ord[outcome(b.t[C.pts])]); };

function renderReplay(run) {
  rpStop();
  const mode = $("rpMode").value, units = $("rpUnits").value;
  $("rpMinLabel").hidden = mode !== "trade";
  $("rpWinLabel").hidden = mode !== "calendar";
  const box = $("rpPanels");
  let f = filtered(run);
  if (units !== "pts") f = inUnits(f, units);
  $("rpControls").hidden = !f.length;
  if (!f.length) {
    $("rpLegend").replaceChildren();
    box.replaceChildren(el("div", { class: "card span-12 empty" }, units === "pts" ? "No trades for this filter."
      : "This run has no ATR / entry price at entry (exported before that was added). Use points, or run the backtest again."));
    return;
  }
  if (mode === "calendar") { rpCalendar(run, f, units); return; }
  box.replaceChildren(el("div", { class: "empty span-12" }, "Loading trade paths…"));
  loadReplayData(run,
    () => { if (activeTab === "replay" && $("runSel").value === run.id && $("rpMode").value === "trade") rpInTrade(run, f, units); },
    () => box.replaceChildren(el("div", { class: "card span-12 empty" },
      "No paths.js / exc.js for this run. Run Dornell_Dashboard.py again to create them.")));
}

function rpInTrade(run, f, units) {
  const closes = PATHS[run.id], exc = EXC[run.id];
  const maxMin = Math.max(5, Math.round(+$("rpMinutes").value || 180));
  const U = units === "atr" ? "ATR" : units === "natr" ? "NATR %" : "points", dg = units === "natr" ? 3 : 2;
  const items = byOutcome(f.map(t => {
    const d = units === "pts" ? 1 : unitDivisor(t, units);
    const path = [[0, 0]]; (closes[t[C.id]] || []).forEach((v, i) => path.push([i + 1, v / d]));
    path.push([Math.max(t[C.min], path[path.length - 1][0]), t[C.pts]]);
    const e = exc[t[C.id]] || [[], []];
    return { t, path, mfe: e[0].map(v => v / d), mae: e[1].map(v => v / d) };
  }));
  const at = (it, m) => {   // running state at minute m (fractional is fine)
    const t = it.t;
    if (m >= t[C.min]) return { open: false, mfe: t[C.mfe], mae: t[C.mae], now: t[C.pts] };
    const i = Math.min(Math.floor(m), it.mfe.length) - 1;
    const now = valueAtMinute(it.path, Math.floor(m));   // completed minutes only, like MFE / MAE
    return { open: true, mfe: Math.max(0, i >= 0 ? it.mfe[i] : 0), mae: Math.min(0, i >= 0 ? it.mae[i] : 0), now: now === null ? t[C.pts] : now };
  };
  // axes: 1st-99th percentile of what is reached within the replay, so a few outliers don't squash the rest
  const finals = items.map(it => at(it, maxMin));
  const refs = rpRefs(run, units);
  const nowVals = []; for (const it of items) for (const [x, v] of it.path) if (x <= maxMin) nowVals.push(v);
  const box = $("rpPanels"); box.replaceChildren();
  const h1 = rpCard(box, "Worst vs best open P&L so far",
    "Each dot is a trade at the slider minute: how far it has gone against you (MAE) and in your favour (MFE) so far. Colour = how the trade ended. Faded dots have already exited (shown at their final values)." +
    (refs.profit.length || refs.stop ? " Dashed: " + [...refs.profit.map(r => r.label), refs.stop ? "stop" : null].filter(Boolean).join(", ") + "." : ""));
  const f1 = rpFrame(h1, { label: "MAE vs MFE so far", x0: Math.min(quantile(finals.map(s => s.mae), 0.01), refs.stop ? -refs.stop : 0), x1: 0,
    y0: 0, y1: Math.max(quantile(finals.map(s => s.mfe), 0.99), ...refs.profit.map(r => r.v)),
    xTitle: `worst open loss so far, MAE (${U})`, yTitle: `best open profit so far, MFE (${U})`,
    xRefs: refs.stop ? [{ v: -refs.stop, label: "stop" }] : [], yRefs: refs.profit });
  const h2 = rpCard(box, "Open P&L now vs final result",
    "Where each trade stands at the slider minute (x) against how it ended (y). When the dots line up along the diagonal, the open P&L already tells you the outcome.");
  const f2 = rpFrame(h2, { label: "Open P&L vs final result", x0: quantile(nowVals, 0.01), x1: quantile(nowVals, 0.99),
    y0: quantile(f.map(t => t[C.pts]), 0.01), y1: quantile(f.map(t => t[C.pts]), 0.99),
    xTitle: `open P&L at this minute (${U})`, yTitle: `final result (${U})`, diagonal: true });
  let cur = 0;
  const desc = it => { const s = at(it, cur), t = it.t;
    return tipLines(`Trade ${t[C.id]} · ${t[C.type]} ${t[C.dir] > 0 ? "long" : "short"} · ${t[C.entry]}`,
      [["open P&L now", fmt(s.now, dg)], ["best so far (MFE)", fmt(s.mfe, dg)], ["worst so far (MAE)", fmt(s.mae, dg)], ["final result", fmt(t[C.pts], dg)]],
      s.open ? `still open at minute ${Math.floor(cur)}` : `exited after ${t[C.min]} min (${t[C.reason]})`); };
  const move1 = rpDots(f1, items, it => outColor(it.t), desc);
  const move2 = rpDots(f2, items, it => outColor(it.t), desc);
  rpLegend(f, "faded = already exited");
  const pct = (a, b) => b ? `${Math.round(a / b * 100)}%` : "–";
  rpPlayer(`${run.id}|trade|${maxMin}`, maxMin, 0.5, false, m => {
    cur = m;
    const S = items.map(it => at(it, m));
    const place = (s, xv, yv) => ({ show: true, x: xv, y: yv, r: s.open ? 4 : 3, op: s.open ? 0.8 : 0.15 });
    move1((it, i) => place(S[i], S[i].mae, S[i].mfe));
    move2((it, i) => place(S[i], S[i].now, it.t[C.pts]));
    $("rpPos").textContent = `minute ${Math.floor(m)} of ${maxMin}`;
    const open = items.map((it, i) => ({ it, s: S[i] })).filter(o => o.s.open);
    const up = open.filter(o => o.s.now > 0), dn = open.filter(o => o.s.now < 0);
    const wins = a => a.filter(o => o.it.t[C.pts] > 0).length;
    $("rpStatus").textContent = `${open.length} of ${items.length} trades still open. ` +
      `Of the open trades, those in profit now end as winners ${pct(wins(up), up.length)} of the time (${up.length} trades); ` +
      `those in loss now ${pct(wins(dn), dn.length)} (${dn.length} trades).`;
  });
}

function rpCalendar(run, f, units) {
  const DAY = 864e5, ms = s => Date.parse(s.replace(" ", "T"));
  const U = units === "atr" ? "ATR" : units === "natr" ? "NATR %" : "points", dg = units === "natr" ? 3 : 2;
  const items = byOutcome(f.map(t => ({ t, exit: ms(t[C.exit]) })));
  const chrono = [...items].sort((a, b) => a.exit - b.exit);
  const t0 = Math.min(...f.map(t => ms(t[C.entry]))), tEnd = chrono[chrono.length - 1].exit;
  const days = Math.max(1, Math.ceil((tEnd - t0) / DAY));
  const win = +$("rpWindow").value;
  const refs = rpRefs(run, units);
  const pts = f.map(t => t[C.pts]);
  const box = $("rpPanels"); box.replaceChildren();
  const yr = { y0: quantile(pts, 0.005), y1: quantile(pts, 0.995) };
  const h1 = rpCard(box, "MFE: best open profit vs final result",
    `Trades closed so far. Bright dots closed in the last ${win} days; faded dots are older. Dots far below the diagonal gave back most of their best move.`);
  const f1 = rpFrame(h1, { label: "MFE vs result", x0: Math.min(0, quantile(f.map(t => t[C.mfe]), 0.005)), x1: Math.max(quantile(f.map(t => t[C.mfe]), 0.995), ...refs.profit.map(r => r.v)),
    ...yr, xTitle: `best open profit, MFE (${U})`, yTitle: `final result (${U})`, diagonal: true, xRefs: refs.profit });
  const h2 = rpCard(box, "MAE: worst open loss vs final result",
    `How far each trade went against you first. Bright dots closed in the last ${win} days.`);
  const f2 = rpFrame(h2, { label: "MAE vs result", x0: Math.min(quantile(f.map(t => t[C.mae]), 0.005), refs.stop ? -refs.stop : 0), x1: Math.max(0, quantile(f.map(t => t[C.mae]), 0.995)),
    ...yr, xTitle: `worst open loss, MAE (${U})`, yTitle: `final result (${U})`, xRefs: refs.stop ? [{ v: -refs.stop, label: "stop" }] : [] });
  const desc = it => { const t = it.t;
    return tipLines(`Trade ${t[C.id]} · ${t[C.type]} ${t[C.dir] > 0 ? "long" : "short"}`,
      [["final", fmt(t[C.pts], dg)], ["best (MFE)", fmt(t[C.mfe], dg)], ["worst (MAE)", fmt(t[C.mae], dg)]],
      `entry ${t[C.entry]} · ${t[C.reason]}`); };
  const move1 = rpDots(f1, items, it => outColor(it.t), desc);
  const move2 = rpDots(f2, items, it => outColor(it.t), desc);
  // equity curve with a cursor
  const he = rpCard(box, "Equity so far", `Cumulative result (${U}) by exit date. The shaded band is the highlight window.`, "span-12");
  let cum = 0; const eq = chrono.map(it => [it.exit, cum += it.t[C.pts]]);
  const W = he.clientWidth || 900, H = 200, m = { l: 52, r: 16, t: 10, b: 26 };
  const ys = eq.map(p => p[1]).concat([0]), yt = niceTicks(Math.min(...ys), Math.max(...ys), 4);
  const ya = Math.min(yt[0], ...ys), yb = Math.max(yt[yt.length - 1], ...ys);
  const X = v => m.l + (v - t0) / (tEnd - t0 || 1) * (W - m.l - m.r), Y = v => m.t + (1 - (v - ya) / (yb - ya || 1)) * (H - m.t - m.b);
  const svg = svgEl("svg", { width: W, height: H, role: "img", "aria-label": "Equity so far" });
  for (const v of yt) {
    svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: v === 0 ? "var(--axis)" : "var(--grid)" }));
    svg.append(svgText({ x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, v));
  }
  const y0d = new Date(t0).getFullYear(), y1d = new Date(tEnd).getFullYear();
  for (let yy = y0d + 1; yy <= y1d; yy++) { const xv = X(Date.UTC(yy, 0, 1)); svg.append(svgText({ x: xv, y: H - 8, "text-anchor": "middle" }, yy)); }
  const band = svgEl("rect", { y: m.t, height: H - m.t - m.b, fill: "var(--select)" });
  const ghost = svgEl("path", { d: "M" + eq.map(p => `${X(p[0])},${Y(p[1])}`).join("L"), fill: "none", stroke: "var(--axis)", "stroke-width": 1.5 });
  const line = svgEl("path", { fill: "none", stroke: "var(--s1)", "stroke-width": 2, "stroke-linejoin": "round" });
  const cursor = svgEl("line", { y1: m.t, y2: H - m.b, stroke: "var(--ink-2)" });
  svg.append(band, ghost, line, cursor);
  svg.addEventListener("click", ev => {   // click the curve to jump there
    const r = svg.getBoundingClientRect(), v = t0 + (ev.clientX - r.left - m.l) / (W - m.l - m.r) * (tEnd - t0);
    rpStop(); rpSeek((v - t0) / DAY);
  });
  svg.style.cursor = "pointer";
  he.append(svg);
  rpLegend(f, `bright = closed in the last ${win} days`);
  const day = v => new Date(v).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
  rpPlayer(`${run.id}|calendar`, days, Math.max(0.5, days / 1200), true, d => {
    const cut = t0 + d * DAY, from = cut - win * DAY;
    const place = (it, xv) => it.exit > cut ? { show: false }
      : it.exit > from ? { show: true, x: xv, y: it.t[C.pts], r: 5, op: 0.9 } : { show: true, x: xv, y: it.t[C.pts], r: 3, op: 0.12 };
    move1(it => place(it, it.t[C.mfe]));
    move2(it => place(it, it.t[C.mae]));
    const done = eq.filter(p => p[0] <= cut);
    line.setAttribute("d", done.length ? "M" + done.map(p => `${X(p[0])},${Y(p[1])}`).join("L") : "");
    cursor.setAttribute("x1", X(Math.min(cut, tEnd))); cursor.setAttribute("x2", X(Math.min(cut, tEnd)));
    band.setAttribute("x", X(Math.max(t0, from))); band.setAttribute("width", Math.max(0, X(Math.min(cut, tEnd)) - X(Math.max(t0, from))));
    $("rpPos").textContent = day(Math.min(cut, tEnd));
    const so = items.filter(it => it.exit <= cut), rec = so.filter(it => it.exit > from);
    const sum = a => a.reduce((s, it) => s + it.t[C.pts], 0);
    const wr = a => a.length ? Math.round(a.filter(it => it.t[C.pts] > 0).length / a.length * 100) + "%" : "–";
    const med = (a, k) => { const v = median(a.map(it => it.t[k])); return v === null ? "–" : fmt(v, dg); };
    $("rpStatus").textContent = `So far: ${so.length} trades, ${fmt(sum(so), dg)} ${U}, ${wr(so)} winners. ` +
      `Last ${win} days: ${rec.length} trades, ${fmt(sum(rec), dg)} ${U}, ${wr(rec)} winners, median MFE ${med(rec, C.mfe)}, median MAE ${med(rec, C.mae)}.`;
  });
}

// ---- other tabs ----------------------------------------------------------------------------
// ---- trade paths (drawn from <run>/paths.js) --------------------------------------------------
function loadPaths(run, done) {
  if (window.PATHS && PATHS[run.id]) { done(); return; }
  const sc = document.createElement("script");
  sc.src = run.id + "/paths.js";
  sc.onload = done;
  sc.onerror = () => { $("pathPanels").replaceChildren(el("div", { class: "empty span-12" },
    "No paths.js for this run. Run Dornell_Dashboard.py again to create it.")); };
  document.head.append(sc);
}
function tradePath(t, closes) {   // [[minute, points]] from entry (0, 0) to the exit fill
  const pts = [[0, 0]];
  (closes || []).forEach((v, i) => pts.push([i + 1, v]));
  pts.push([Math.max(t[C.min], pts[pts.length - 1][0]), t[C.pts]]);
  return pts;
}
function cutAt(path, maxMin) {   // keep the part up to maxMin, interpolating the cut point
  const out = [];
  for (let i = 0; i < path.length; i++) {
    const [x, y] = path[i];
    if (x <= maxMin) { out.push([x, y]); continue; }
    const [px, py] = path[i - 1];
    out.push([maxMin, py + (y - py) * (maxMin - px) / (x - px || 1)]);
    break;
  }
  return out;
}
function valueAtMinute(path, m) {   // interpolated P&L at minute m, null once the trade has exited
  if (m > path[path.length - 1][0]) return null;
  for (let i = 1; i < path.length; i++) if (path[i][0] >= m) {
    const [px, py] = path[i - 1], [x, y] = path[i];
    return py + (y - py) * (m - px) / (x - px || 1);
  }
  return path[path.length - 1][1];
}
function median(a) { if (!a.length) return null; const s = [...a].sort((p, q) => p - q), h = s.length >> 1; return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2; }
function renderPaths(run) {
  const box = $("pathPanels");
  box.replaceChildren(el("div", { class: "empty span-12" }, "Loading paths…"));
  $("pngLink").replaceChildren();
  if (run.png) { $("pngLink").append(document.createTextNode("Image from Dornell_Trade_Paths.py: "));
    $("pngLink").append(el("a", { href: run.png, target: "_blank" }, "trade_paths.png")); }
  loadPaths(run, () => { if (activeTab === "paths" && $("runSel").value === run.id) drawPaths(run); });
}
function drawPaths(run) {
  const box = $("pathPanels"); box.replaceChildren();
  const maxMin = Math.max(1, Math.round(+$("pathMinutes").value || 180));
  const closes = PATHS[run.id];
  const side = $("sideSel").value;
  const sides = [[1, "Longs"], [-1, "Shorts"]].filter(([d]) => !side || d === +side);
  const typed = filtered(run);
  const { split, periods } = periodsFor(typed, $("pathSplit").checked);
  const groups = [];
  for (const [d, name] of sides) for (const per of periods) {
    const trades = typed.filter(t => t[C.dir] === d && per.keep(t));
    groups.push({ name, period: per.label, trades, paths: trades.map(t => ({ t, path: tradePath(t, closes[t[C.id]]) })) });
  }
  // shared y scale over the visible part of every path
  let ymin = 0, ymax = 0;
  for (const g of groups) for (const p of g.paths) for (const [, y] of cutAt(p.path, maxMin)) { ymin = Math.min(ymin, y); ymax = Math.max(ymax, y); }
  const stop = paramOn(run, "EnableStopLoss") && (run.params.StopType || "Points") === "Points" ? param(run, "StopPoints") : null;
  const t1 = paramOn(run, "EnableTarget1") ? param(run, "Target1Points") : null;
  const t2 = paramOn(run, "EnableTarget2") ? param(run, "Target2Points") : null;
  const tmin = paramOn(run, "EnableTimeExit") ? param(run, "TimeExitMinutes") : null;
  const yRefs = [stop !== null && { v: -stop, label: "stop" }, t1 !== null && { v: t1, label: "T1" }, t2 !== null && { v: t2, label: "T2" }].filter(Boolean);
  for (const r of yRefs) { ymin = Math.min(ymin, r.v); ymax = Math.max(ymax, r.v); }
  const legend = $("pathsLegend"); legend.replaceChildren();
  for (const [cls, name, color] of OUTCOMES) {
    const n = groups.reduce((a, g) => a + g.trades.filter(t => outcome(t[C.pts]) === cls).length, 0);
    const sp = el("span", {}, `${name} (${n})`); sp.style.setProperty("--c", `var(${color})`); legend.append(sp);
  }
  $("pathsNote").textContent = "Thick lines: median of the trades still open at each minute (3 or more). Dots: exits.";
  // Two columns: left = first half (or the whole period), right = second half or a placeholder.
  for (const g of groups) {
    const card = el("div", { class: "card span-6" });
    const s = stats(g.trades);
    const h = el("h2", {}, `${g.name}: ${s.n} trades, ${fmt(s.total)} pts `); h.append(el("span", { class: "sub" }, g.period));
    card.append(h, el("p", { class: "explain" }, s.n
      ? `${(s.winRate * 100).toFixed(1)}% winners, avg win ${fmt(s.avgWin)}, avg loss ${fmt(s.avgLoss)}` : "No trades in this period."));
    const holder = el("div"); card.append(holder); box.append(card);
    pathPanel(holder, g, { maxMin, ymin, ymax, yRefs, tmin });
    if (!split) {
      const ph = el("div", { class: "card span-6" });
      ph.append(el("h2", {}, `${g.name}: second period`), el("p", { class: "explain" }, " "));
      const msg = el("div", { class: "placeholder" },
        "Tick “Split the period in half” above and press Update charts to compare the first and second half of the test period here.");
      msg.style.height = PANEL_HEIGHT + "px";
      ph.append(msg); box.append(ph);
    }
  }
}
const PANEL_HEIGHT = 380 + 18 + 120 + 34;   // pathPanel's svg height (H1 + gap + H2 + bottom margin)
function pathPanel(box, g, o) {
  const W = box.clientWidth || 600, H1 = 380, H2 = 120, gap = 18, m = { l: 48, r: 40, t: 12, b: 34 };
  const H = H1 + gap + H2 + m.b, pw = W - m.l - m.r;
  const x = v => m.l + v / o.maxMin * pw;
  const yt = niceTicks(o.ymin, o.ymax, 6);
  const y0 = Math.min(yt[0], o.ymin), y1 = Math.max(yt[yt.length - 1], o.ymax);
  const y = v => m.t + (1 - (v - y0) / (y1 - y0 || 1)) * (H1 - m.t);
  const svg = svgEl("svg", { width: W, height: H, role: "img", "aria-label": `${g.name} trade paths` });
  for (const v of yt) {
    svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: v === 0 ? "var(--axis)" : "var(--grid)" }));
    svg.append(svgText({ x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }, v));
  }
  for (const r of o.yRefs) {
    svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: y(r.v), y2: y(r.v), stroke: "var(--ink-2)", "stroke-dasharray": "4 3", opacity: 0.6 }));
    svg.append(svgText({ class: "ref", x: W - m.r + 4, y: y(r.v) + 3 }, r.label));
  }
  const xt = niceTicks(0, o.maxMin, 8);
  const top2 = H1 + gap, bottom2 = top2 + H2;
  for (const v of xt) {
    for (const [a, b] of [[m.t, H1], [top2, bottom2]]) svg.append(svgEl("line", { x1: x(v), x2: x(v), y1: a, y2: b, stroke: "var(--grid)" }));
    svg.append(svgText({ x: x(v), y: bottom2 + 16, "text-anchor": "middle" }, v));
  }
  svg.append(svgText({ x: m.l + pw / 2, y: H - 2, "text-anchor": "middle" }, "minutes since entry"));
  if (o.tmin !== null && o.tmin <= o.maxMin) {
    refLine(svg, x(o.tmin), m.t, bottom2, "time exit", W - m.r);
  }
  // paths: losers, breakeven, then winners on top
  const alpha = Math.min(0.6, Math.max(0.08, 25 / Math.max(1, g.paths.length)));
  for (const [cls, , color] of OUTCOMES.slice().reverse()) {
    let d = "";
    const dots = [];
    for (const p of g.paths) {
      if (outcome(p.t[C.pts]) !== cls) continue;
      const c = cutAt(p.path, o.maxMin);
      d += "M" + c.map(([a, b]) => `${x(a).toFixed(1)},${y(b).toFixed(1)}`).join("L");
      const last = p.path[p.path.length - 1];
      if (last[0] <= o.maxMin) dots.push(last);
    }
    if (d) svg.append(svgEl("path", { d, fill: "none", stroke: `var(${color})`, "stroke-opacity": alpha, "stroke-width": 1 }));
    for (const [a, b] of dots) svg.append(svgEl("circle", { cx: x(a), cy: y(b), r: 2.5, fill: `var(${color})`, "fill-opacity": Math.min(1, alpha * 1.5) }));
  }
  // medians and open counts per whole minute
  const step = o.maxMin > 600 ? 5 : 1, grid = [];
  for (let mm = 0; mm <= o.maxMin; mm += step) grid.push(mm);
  const per = OUTCOMES.map(([cls, name, color]) => {
    const ps = g.paths.filter(p => outcome(p.t[C.pts]) === cls).map(p => p.path);
    const med = [], cnt = [];
    for (const mm of grid) {
      const vals = ps.map(pp => valueAtMinute(pp, mm)).filter(v => v !== null);
      cnt.push(vals.length); med.push(vals.length >= 3 ? median(vals) : null);
    }
    return { cls, name, color, med, cnt };
  });
  const maxCnt = Math.max(1, ...per.flatMap(q => q.cnt));
  const yc = v => bottom2 - v / maxCnt * H2;
  for (const v of niceTicks(0, maxCnt, 3)) svg.append(svgText({ x: m.l - 8, y: yc(v) + 4, "text-anchor": "end" }, v));
  svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: bottom2, y2: bottom2, stroke: "var(--axis)" }));
  svg.append(svgText({ x: 12, y: top2 + H2 / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${top2 + H2 / 2})` }, "open"));
  svg.append(svgText({ x: 12, y: H1 / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${H1 / 2})` }, "open P&L (points, 1m close)"));
  for (const q of per) {
    if (q.cls === "flat") continue;   // breakeven median sits on 0; counts still shown below
    let d = "", pen = false;
    q.med.forEach((v, i) => { if (v === null) { pen = false; return; } d += (pen ? "L" : "M") + `${x(grid[i]).toFixed(1)},${y(v).toFixed(1)}`; pen = true; });
    if (d) {
      svg.append(svgEl("path", { d, fill: "none", stroke: "var(--surface)", "stroke-width": 5, "stroke-linejoin": "round" }));
      svg.append(svgEl("path", { d, fill: "none", stroke: `var(${q.color})`, "stroke-width": 3, "stroke-linejoin": "round" }));
    }
  }
  for (const q of per) {
    const d = "M" + grid.map((mm, i) => `${x(mm).toFixed(1)},${yc(q.cnt[i]).toFixed(1)}` + (i + 1 < grid.length ? `H${x(grid[i + 1]).toFixed(1)}` : "")).join("L");
    svg.append(svgEl("path", { d, fill: "none", stroke: `var(${q.color})`, "stroke-width": 2 }));
  }
  // hover: minute readout
  const cross = svgEl("line", { y1: m.t, y2: bottom2, stroke: "var(--ink-2)", visibility: "hidden" });
  svg.append(cross);
  const hit = svgEl("rect", { x: m.l, y: m.t, width: pw, height: bottom2 - m.t, fill: "transparent" });
  svg.append(hit);
  hit.addEventListener("pointermove", ev => {
    const r = svg.getBoundingClientRect();
    const i = Math.max(0, Math.min(grid.length - 1, Math.round((ev.clientX - r.left - m.l) / pw * o.maxMin / step)));
    cross.setAttribute("x1", x(grid[i])); cross.setAttribute("x2", x(grid[i])); cross.setAttribute("visibility", "visible");
    tip.replaceChildren(el("div", { class: "t-head" }, `${g.name}, minute ${grid[i]}`));
    for (const q of per) {
      const row = el("div", { class: "t-row" }); const key = el("span", { class: "key" }); key.style.background = `var(${q.color})`;
      row.append(key, el("b", {}, String(q.cnt[i])), el("span", {}, `${q.name.toLowerCase()} open` +
        (q.cls !== "flat" && q.med[i] !== null ? `, median ${fmt(q.med[i])}` : "")));
      tip.append(row);
    }
    showTip(ev);
  });
  hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
  box.append(svg);
}
function renderRuns(selId, cmpId) {
  const tbl = $("runs"); tbl.replaceChildren();
  const h = el("tr");
  for (const [t, num] of [["Run", 0], ["Settings changed from the run before", 0], ["Trades", 1], ["Win %", 1], ["Total pts", 1], ["PF", 1], ["Max DD", 1], ["Longs", 1], ["Shorts", 1]])
    h.append(el("th", { class: num ? "num" : "" }, t));
  tbl.append(h);
  for (let i = runs.length - 1; i >= 0; i--) {
    const r = runs[i], f = filtered(r), s = stats(f);
    const longs = stats(f.filter(t => t[C.dir] > 0)).total, shorts = stats(f.filter(t => t[C.dir] < 0)).total;
    const tr = el("tr", { class: "run" + (r.id === selId ? " selected" : r.id === cmpId ? " compared" : ""), tabindex: "0" });
    const first = el("td", {}, r.time); first.append(el("div", { class: "changes" }, `${r.instrument} · ${r.chart}`));
    tr.append(first, el("td", { class: "changes" }, changeText(i)), el("td", { class: "num" }, String(s.n)),
      el("td", { class: "num" }, (s.winRate * 100).toFixed(1)), el("td", { class: "num" }, fmt(s.total)),
      el("td", { class: "num" }, isFinite(s.pf) ? s.pf.toFixed(2) : "∞"), el("td", { class: "num" }, s.maxDD.toFixed(1)),
      el("td", { class: "num" }, fmt(longs, 1)), el("td", { class: "num" }, fmt(shorts, 1)));
    const pick = () => { $("cmpSel").value = selId; $("runSel").value = r.id; setTab("overview"); };
    tr.addEventListener("click", pick);
    tr.addEventListener("keydown", e => { if (e.key === "Enter") pick(); });
    tbl.append(tr);
  }
}
function renderTrades(trades) {
  const tbl = $("trades"); tbl.replaceChildren();
  const h = el("tr");
  for (const [t, num] of [["#", 1], ["Type", 0], ["Side", 0], ["Entry", 0], ["Exit", 0], ["Points", 1], ["Exit reason", 0], ["Best (MFE)", 1], ["Worst (MAE)", 1], ["Minutes", 1], ["ATR at entry", 1]])
    h.append(el("th", { class: num ? "num" : "" }, t));
  tbl.append(h);
  for (const t of trades) {
    const tr = el("tr");
    tr.append(el("td", { class: "num" }, String(t[C.id])), el("td", {}, t[C.type]), el("td", {}, t[C.dir] > 0 ? "Long" : "Short"),
      el("td", {}, t[C.entry]), el("td", {}, t[C.exit]), el("td", { class: "num" }, fmt(t[C.pts])), el("td", {}, t[C.reason]),
      el("td", { class: "num" }, fmt(t[C.mfe])), el("td", { class: "num" }, fmt(t[C.mae])), el("td", { class: "num" }, String(t[C.min])),
      el("td", { class: "num" }, t[C.atr] ? t[C.atr].toFixed(2) : "–"));
    tbl.append(tr);
  }
}

// ---- Conditions: how trades did by the market conditions at entry ----------------------------------
const MIN_TRADES = 20;   // buckets with fewer trades are greyed out: too few to read anything into
const ctx = k => t => { const v = t[C[k]]; return v === null || v === undefined || !isFinite(v) ? null : v; };
const sideOf = (k, t) => { const v = ctx(k)(t); return v === null ? null : v * t[C.dir]; };
const CONDITIONS = [
  { name: "MACD area at entry", explain: "Area between the MACD and its signal line since the cross, in bps of price, when the entry was decided.",
    value: ctx("area"), digits: 1, unit: " bps" },
  { name: "MACD area at entry (% of ATR)", explain: "Area of the entry's MACD since the cross, in % of the ATR over AreaATRPeriod bars, when the entry was decided (version 2 runs).",
    value: ctx("areaatr"), digits: 1, unit: "%" },
  { name: "Bars since the MACD cross", explain: "Chart bars from the cross to the entry. Low: the area grew fast.",
    value: ctx("crossage"), digits: 0, unit: " bars" },
  { name: "Distance from the SMA in the trade's direction", explain: "Close minus SMA, in ATR. Negative: entered on the far side of the SMA (a pullback).",
    value: t => sideOf("smadist", t), digits: 2, unit: " ATR" },
  { name: "SMA slope in the trade's direction", explain: "How far the chart SMA moved per bar over the last SlopeBars bars, in points. Negative: the SMA was moving against the trade.",
    value: t => sideOf("slope", t), digits: 2, unit: " pts/bar" },
  { name: "1h and 4h SMAs agree with the trade", explain: "The 15m SMA above (long) or below (short) both the 1h and 4h SMAs.",
    value: ctx("stack"), fixed: [["Agree", null, t => t[C.stack] === 1], ["Do not agree", null, t => t[C.stack] === 0]] },
  { name: "Volatility: ATR at entry", explain: "Chart-bar ATR when the entry filled, in points.",
    value: ctx("atr"), digits: 2, unit: " pts" },
  { name: "Efficiency ratio in the trade's direction", explain: "Net move over the last ERBars bars divided by all the bar-to-bar moves: +1 price went straight the trade's way, 0 it went nowhere, -1 straight against.",
    value: t => sideOf("er", t), fixed: [
      ["Against (below 0)", null, t => sideOf("er", t) < 0],
      ["Choppy (0 to 0.3)", null, t => sideOf("er", t) >= 0 && sideOf("er", t) < 0.3],
      ["Directional (0.3 to 0.6)", null, t => sideOf("er", t) >= 0.3 && sideOf("er", t) < 0.6],
      ["Straight (0.6 and up)", null, t => sideOf("er", t) >= 0.6]] },
  { name: "ATR filter 1: points", explain: "The ATR of ATR filter 1 when the entry was decided, in points.",
    value: ctx("f1pts"), digits: 2, unit: " pts" },
  { name: "ATR filter 1: relative", explain: "That ATR divided by the long ATR (RelativeATRPeriod bars). 1 = normal, above 1 = busier than usual.",
    value: ctx("f1rel"), digits: 2, unit: "x" },
  { name: "ATR filter 1: NATR", explain: "That ATR as % of price: comparable across years and price levels.",
    value: ctx("f1natr"), digits: 3, unit: "%" },
  { name: "NATR filter 2", explain: "The ATR of NATR filter 2 (its own length) as % of price, at the last closed bar (version 2 runs).",
    value: ctx("f2natr"), digits: 3, unit: "%" },
  { name: "Bollinger width change", explain: "Bollinger width now compared with BBShrinkBars bars ago, in %. Negative: the bands narrowed.",
    value: ctx("bbchg"), digits: 0, unit: "%" },
  { name: "Volatility: Bollinger width", explain: "Upper minus lower Bollinger band of the chart bars, averaged over the last BBWidthBars bars, in points.",
    value: ctx("bbw"), digits: 2, unit: " pts" },
  { name: "Volatility compared with normal", explain: "ATR divided by its 100-bar average. Above 1: busier than usual.",
    value: ctx("atrr"), fixed: [
      ["Quieter than usual (below 0.8)", null, t => t[C.atrr] < 0.8],
      ["Normal (0.8 to 1.2)", null, t => t[C.atrr] >= 0.8 && t[C.atrr] < 1.2],
      ["Busier than usual (1.2 and up)", null, t => t[C.atrr] >= 1.2]] },
  { name: "Time of day", explain: "Entry time, in the chart's time zone.",
    value: t => entryDate(t).getHours(), fixed: [0, 4, 8, 12, 16, 20].map(h =>
      [`${String(h).padStart(2, "0")}:00 to ${String(h + 4).padStart(2, "0")}:00`, null, t => Math.floor(entryDate(t).getHours() / 4) * 4 === h]) },
  { name: "Weekday", explain: "Day of the entry.",
    value: t => entryDate(t).getDay(), fixed: [1, 2, 3, 4, 5, 0, 6].map(d =>
      [["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"][d], null, t => entryDate(t).getDay() === d]) },
];
const entryDate = t => new Date(t[C.entry].replace(" ", "T"));
// Buckets are cut on the whole filtered run, so both halves use the same edges.
function bucketsFor(cond, trades) {
  const vals = trades.map(cond.value);
  if (vals.every(v => v === null)) return null;
  let out;
  if (cond.fixed) out = cond.fixed.map(([label, , test]) => ({ label, test: t => cond.value(t) !== null && test(t) }))
    .filter(b => trades.some(b.test));   // e.g. no weekend rows when nothing traded then
  else {
    const s = vals.filter(v => v !== null).sort((a, b) => a - b);
    if (s.length < 3 * MIN_TRADES) return null;
    const lo = pct(s, 1 / 3), hi = pct(s, 2 / 3), f = v => v.toFixed(cond.digits) + cond.unit;
    if (lo === hi) out = [   // most trades share one value: below / exactly / above it
      { label: `Below ${f(lo)}`, test: t => { const v = cond.value(t); return v !== null && v < lo; } },
      { label: `Exactly ${f(lo)}`, test: t => cond.value(t) === lo },
      { label: `Above ${f(lo)}`, test: t => { const v = cond.value(t); return v !== null && v > lo; } },
    ];
    else out = [
      { label: `Low: below ${f(lo)}`, test: t => { const v = cond.value(t); return v !== null && v < lo; } },
      { label: `Middle: ${f(lo)} to ${f(hi)}`, test: t => { const v = cond.value(t); return v !== null && v >= lo && v < hi; } },
      { label: `High: ${f(hi)} and up`, test: t => { const v = cond.value(t); return v !== null && v >= hi; } },
    ];
  }
  const needs = cond.needs ? ctx(cond.needs) : () => 1;
  if (trades.some(t => cond.value(t) === null && needs(t) !== null))   // e.g. before the ATR average exists
    out.push({ label: cond.missing || "Not recorded", test: t => cond.value(t) === null && needs(t) !== null });
  out = out.filter(b => trades.some(b.test));
  // Nothing to compare when fewer than two buckets have enough trades (e.g. every trade has the same value).
  const big = out.map(b => trades.filter(b.test).length).filter(n => n >= MIN_TRADES).length;
  return big >= 2 ? out : { constant: out.map(b => `${b.label} (${trades.filter(b.test).length})`).join(", ") };
}
function bucketStats(trades) {
  const n = trades.length, total = trades.reduce((a, t) => a + t[C.pts], 0);
  return { n, total, avg: n ? total / n : 0, win: n ? trades.filter(t => t[C.pts] > 0).length / n : 0 };
}
function miniBar(avg, scale) {
  const box = el("span", { class: "mini" }); box.append(el("span", { class: "zero" }));
  const w = scale > 0 ? Math.min(1, Math.abs(avg) / scale) * 50 : 0;
  if (w > 0) {
    const b = el("span", { class: "bar" });
    b.style.width = w + "%"; b.style.background = avg >= 0 ? "var(--pos)" : "var(--neg)";
    if (avg >= 0) { b.style.left = "50%"; b.style.borderRadius = "0 3px 3px 0"; }
    else { b.style.right = "50%"; b.style.borderRadius = "3px 0 0 3px"; }
    box.append(b);
  }
  return box;
}
function conditionCard(cond, buckets, trades, periods, split) {
  const card = el("div", { class: "card " + (split ? "span-12" : "span-6") });
  card.append(el("h2", {}, cond.name), el("p", { class: "explain" }, cond.explain));
  const perTrades = periods.map(p => trades.filter(p.keep));
  const cells = buckets.map(b => perTrades.map(pt => ({ ...bucketStats(pt.filter(b.test)), of: pt.length })));
  const scale = Math.max(0, ...cells.flat().filter(c => c.n >= MIN_TRADES).map(c => Math.abs(c.avg)));
  const tbl = el("table", { class: "cond" });
  if (split) {
    const g = el("tr"); g.append(el("th"));
    for (const p of periods) g.append(el("th", { class: "grp first", colspan: 3 }, p.label.replace(/^./, c => c.toUpperCase())));
    tbl.append(g);
  }
  const h = el("tr"); h.append(el("th", {}, "Condition at entry"));
  for (let i = 0; i < periods.length; i++)
    h.append(el("th", { class: "num" + (split ? " first" : "") }, "Trades (share)"), el("th", { class: "num" }, "Win %"), el("th", { class: "num" }, "Avg points"));
  if (!split) h.append(el("th", { class: "num" }, "Total"));
  tbl.append(h);
  buckets.forEach((b, bi) => {
    const tr = el("tr"); tr.append(el("td", {}, b.label));
    cells[bi].forEach((c, pi) => {
      const few = c.n < MIN_TRADES ? " few" : "";
      const nCell = el("td", { class: "num" + few + (split ? " first" : "") }, c.n ? `${c.n} (${Math.round(100 * c.n / (c.of || 1))}%)` : "0");
      const wCell = el("td", { class: "num" + few }, c.n ? (100 * c.win).toFixed(0) + "%" : "–");
      const aCell = el("td", { class: "num" + few });
      if (c.n) {
        const wrap = el("span", { class: "avgcell" }); wrap.append(miniBar(c.avg, scale), el("span", {}, fmt(c.avg)));
        aCell.append(wrap);
        aCell.addEventListener("pointermove", ev => {
          tip.replaceChildren(el("div", { class: "t-head" }, b.label + (split ? " · " + periods[pi].label : "")),
            el("div", {}, `${c.n} trades, ${(100 * c.win).toFixed(1)}% winners`),
            el("div", {}, `average ${fmt(c.avg)} points, total ${fmt(c.total, 1)}`),
            ...(c.n < MIN_TRADES ? [el("div", { class: "sub" }, `Fewer than ${MIN_TRADES} trades: too few to trust`)] : []));
          showTip(ev);
        });
        aCell.addEventListener("pointerleave", hideTip);
      } else aCell.textContent = "–";
      tr.append(nCell, wCell, aCell);
      if (!split) tr.append(el("td", { class: "num" + few }, fmt(c.total, 1)));
    });
    tbl.append(tr);
  });
  card.append(tbl);
  return card;
}
// Best and worst bucket picked on the first half only, then checked on the second half,
// which played no part in picking them. (Picking on the whole period and then checking
// both halves says "yes" ~85% of the time for weekday or time of day even with no effect.)
function conditionSummary(rows, trades) {
  const [h1, h2] = periodsFor(trades, true).periods, t1 = trades.filter(h1.keep), t2 = trades.filter(h2.keep);
  const out = [];
  for (const { cond, buckets } of rows) {
    const st = buckets.map(b => ({ b, ...bucketStats(t1.filter(b.test)) })).filter(q => q.n >= MIN_TRADES);
    if (st.length < 2) continue;
    st.sort((a, b) => b.avg - a.avg);
    const best = st[0], worst = st[st.length - 1];
    const b2 = bucketStats(t2.filter(best.b.test)), w2 = bucketStats(t2.filter(worst.b.test));
    const enough = b2.n >= MIN_TRADES / 2 && w2.n >= MIN_TRADES / 2;
    out.push({ cond, best, worst, gap1: best.avg - worst.avg, b2, w2, gap2: enough ? b2.avg - w2.avg : null });
  }
  out.sort((a, b) => (b.gap2 ?? -Infinity) - (a.gap2 ?? -Infinity));
  const card = el("div", { class: "card span-12" });
  card.append(el("h2", {}, "Does a difference from the first half carry into the second?"),
    el("p", { class: "explain" }, `For each condition, the best and worst bucket are picked on the ${h1.label} (buckets with at least ${MIN_TRADES} trades), `
      + `then the same two buckets are checked on the ${h2.label}, which played no part in picking them. `
      + `With no real effect, about half of the conditions still carry over by luck, so judge by the size of the second-half gap, not the tick alone.`));
  if (!out.length) { card.append(el("div", { class: "empty" }, "Not enough trades per bucket in the first half to compare.")); return card; }
  const tbl = el("table", { class: "cond" });
  const g = el("tr"); g.append(el("th"), el("th", { class: "grp first", colspan: 3 }, "Picked on the first half"),
    el("th", { class: "grp first", colspan: 4 }, "Checked on the second half"));
  const h = el("tr");
  for (const [t, cls] of [["Condition", ""], ["Best bucket", "first"], ["Worst bucket", ""], ["Gap", "num"], ["Best", "num first"], ["Worst", "num"], ["Gap", "num"], ["Carried over?", ""]])
    h.append(el("th", { class: cls }, t));
  tbl.append(g, h);
  const avgN = (st) => `${fmt(st.avg)} (${st.n})`;
  for (const q of out) {
    const tr = el("tr");
    const held = q.gap2 === null ? el("td", { class: "sub" }, "too few trades")
      : el("td", { class: q.gap2 > 0 ? "gap-yes" : "gap-no" }, q.gap2 > 0 ? "✓ Yes" : "✗ No");
    tr.append(el("td", {}, q.cond.name), el("td", { class: "first" }, `${q.best.b.label}: ${avgN(q.best)}`),
      el("td", {}, `${q.worst.b.label}: ${avgN(q.worst)}`), el("td", { class: "num" }, q.gap1.toFixed(2)),
      el("td", { class: "num first" }, avgN(q.b2)), el("td", { class: "num" }, avgN(q.w2)),
      el("td", { class: "num" }, q.gap2 === null ? "–" : fmt(q.gap2)), held);
    tbl.append(tr);
  }
  card.append(tbl);
  return card;
}
function renderConditions(run) {
  const box = $("condPanels"); box.replaceChildren();
  const f = filtered(run);
  if (!f.length) { box.append(el("div", { class: "card span-12 empty" }, "No trades with these filters.")); return; }
  const { split, periods } = periodsFor(f, $("condSplit").checked);
  const rows = [], missing = [], constant = [];
  for (const cond of CONDITIONS) {
    const buckets = bucketsFor(cond, f);
    if (!buckets) missing.push(cond.name);
    else if (buckets.constant) constant.push(`${cond.name}: ${buckets.constant}`);
    else rows.push({ cond, buckets });
  }
  box.append(conditionSummary(rows, f));
  if (missing.length) box.append(el("div", { class: "card span-12 empty" },
    `Not in this run: ${missing.join(", ")}. Runs exported before entry conditions were recorded lack them; run the backtest again.`));
  if (constant.length) {
    const c = el("div", { class: "card span-12" });
    c.append(el("h2", {}, "Same for (nearly) every trade, so nothing to compare"),
      el("p", { class: "explain" }, "Usually set by the entry rules themselves, not by the market."));
    for (const line of constant) c.append(el("div", { class: "sub" }, line));
    box.append(c);
  }
  for (const { cond, buckets } of rows) box.append(conditionCard(cond, buckets, f, periods, split));
}

// ---- Monte Carlo --------------------------------------------------------------------------------
function rng(seed) {   // mulberry32: same seed gives the same simulations, so numbers don't jump
  return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
const pct = (sorted, q) => sorted[Math.min(sorted.length - 1, Math.max(0, Math.round(q * (sorted.length - 1))))];
function simulate(pts, nSims, method) {
  const n = pts.length, rand = rng(12345), finals = new Float64Array(nSims), dds = new Float64Array(nSims);
  const paths = Array.from({ length: n + 1 }, () => new Float64Array(nSims));
  const work = Array.from(pts);
  for (let s = 0; s < nSims; s++) {
    if (method === "shuffle") for (let i = n - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [work[i], work[j]] = [work[j], work[i]]; }
    let cum = 0, peak = 0, dd = 0;
    for (let i = 0; i < n; i++) {
      cum += method === "shuffle" ? work[i] : pts[Math.floor(rand() * n)];
      peak = Math.max(peak, cum); dd = Math.max(dd, peak - cum);
      paths[i + 1][s] = cum;
    }
    finals[s] = cum; dds[s] = dd;
  }
  const bands = paths.map(col => { const c = Float64Array.from(col).sort(); return [pct(c, 0.05), pct(c, 0.25), pct(c, 0.5), pct(c, 0.75), pct(c, 0.95)]; });
  return { finals: Float64Array.from(finals).sort(), dds: Float64Array.from(dds).sort(), bands };
}
function renderMonteCarlo(run) {
  const f = [...filtered(run)].sort((a, b) => a[C.exit] < b[C.exit] ? -1 : 1);
  const pts = f.map(t => t[C.pts]);
  const nSims = Math.max(100, Math.min(20000, Math.round(+$("mcRuns").value || 2000)));
  const method = $("mcMethod").value;
  $("mcExplain").textContent = method === "bootstrap"
    ? `Each simulation draws ${pts.length} trades at random from this run's trades (a trade can be drawn more than once), so both the total and the drawdown vary. It shows how much of the result could be luck.`
    : `Each simulation uses exactly this run's ${pts.length} trades in a random order: the total is always the same, only the path and the drawdown change.`;
  for (const id of ["mcTiles", "mcFan", "mcFinal", "mcDD", "mcLegend"]) $(id).replaceChildren();
  if (pts.length < 5) { $("mcFan").append(el("div", { class: "empty" }, "Need at least 5 trades for this filter.")); return; }
  const sim = simulate(pts, nSims, method);
  const actual = stats(f);
  const lossShare = sim.finals.filter(v => v < 0).length / nSims;
  const deeper = sim.dds.filter(v => v > actual.maxDD).length / nSims;
  const tiles = [
    method === "shuffle"
      ? ["Chance of a deeper drawdown than the real one", (deeper * 100).toFixed(1) + "%", `${nSims} orderings of the same trades`]
      : ["Chance of ending below 0", (lossShare * 100).toFixed(1) + "%", `${nSims} simulations`],
    ["Median result", fmt(pct(sim.finals, 0.5)), `real: ${fmt(actual.total)}`],
    ["Bad case (5th percentile)", fmt(pct(sim.finals, 0.05)), "1 in 20 simulations ended lower"],
    ["Median worst drawdown", pct(sim.dds, 0.5).toFixed(2), `real: ${actual.maxDD.toFixed(2)}`],
    ["Bad-case drawdown (95th pct.)", pct(sim.dds, 0.95).toFixed(2), "1 in 20 simulations fell further"],
  ];
  for (const [label, value, note] of tiles) {
    const tile = el("div", { class: "card tile" });
    tile.append(el("div", { class: "label" }, label), el("div", { class: "value" }, value), el("div", { class: "delta" }, note));
    $("mcTiles").append(tile);
  }
  // fan chart
  const real = [0]; f.forEach(t => real.push(real[real.length - 1] + t[C.pts]));
  legendInto($("mcLegend"), [{ name: "Median of simulations", color: "--s1" }, { name: "Real sequence", color: "--s2" }]);
  const box = $("mcFan"), W = box.clientWidth || 900, H = 320, m = { l: 52, r: 16, t: 10, b: 34 }, n = pts.length;
  const lo = Math.min(0, ...sim.bands.map(b => b[0]), ...real), hi = Math.max(0, ...sim.bands.map(b => b[4]), ...real);
  const yt = niceTicks(lo, hi, 6), y0 = Math.min(yt[0], lo), y1 = Math.max(yt[yt.length - 1], hi);
  const x = i => m.l + i / n * (W - m.l - m.r), y = v => m.t + (1 - (v - y0) / (y1 - y0 || 1)) * (H - m.t - m.b);
  const svg = svgEl("svg", { width: W, height: H, role: "img", "aria-label": "Monte Carlo equity range" });
  for (const v of yt) {
    svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: v === 0 ? "var(--axis)" : "var(--grid)" }));
    svg.append(svgText({ x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }, v));
  }
  for (const v of niceTicks(0, n, 8)) svg.append(svgText({ x: x(v), y: H - m.b + 16, "text-anchor": "middle" }, v));
  svg.append(svgText({ x: m.l + (W - m.l - m.r) / 2, y: H - 2, "text-anchor": "middle" }, "trade number"));
  const area = (a, b) => "M" + sim.bands.map((q, i) => `${x(i)},${y(q[a])}`).join("L") + "L" + sim.bands.map((q, i) => `${x(i)},${y(q[b])}`).reverse().join("L") + "Z";
  svg.append(svgEl("path", { d: area(0, 4), fill: "var(--band-outer)" }));
  svg.append(svgEl("path", { d: area(1, 3), fill: "var(--band-inner)" }));
  svg.append(svgEl("path", { d: "M" + sim.bands.map((q, i) => `${x(i)},${y(q[2])}`).join("L"), fill: "none", stroke: "var(--s1)", "stroke-width": 2 }));
  svg.append(svgEl("path", { d: "M" + real.map((v, i) => `${x(i)},${y(v)}`).join("L"), fill: "none", stroke: "var(--s2)", "stroke-width": 2 }));
  const cross = svgEl("line", { y1: m.t, y2: H - m.b, stroke: "var(--ink-2)", visibility: "hidden" }); svg.append(cross);
  const hit = svgEl("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }); svg.append(hit);
  hit.addEventListener("pointermove", ev => {
    const r = svg.getBoundingClientRect(), i = Math.max(0, Math.min(n, Math.round((ev.clientX - r.left - m.l) / (W - m.l - m.r) * n)));
    cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("visibility", "visible");
    const q = sim.bands[i];
    tip.replaceChildren(el("div", { class: "t-head" }, `After trade ${i}`));
    for (const [label, v, color] of [["real", real[i], "--s2"], ["median", q[2], "--s1"], ["middle 50%", null, null], ["middle 90%", null, null]]) {
      const row = el("div", { class: "t-row" });
      if (color) { const key = el("span", { class: "key" }); key.style.background = `var(${color})`; row.append(key, el("b", {}, fmt(v)), el("span", {}, label)); }
      else row.append(el("b", {}, label === "middle 50%" ? `${fmt(q[1])} to ${fmt(q[3])}` : `${fmt(q[0])} to ${fmt(q[4])}`), el("span", {}, label));
      tip.append(row);
    }
    showTip(ev);
  });
  hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
  box.append(svg);
  histogram($("mcFinal"), sim.finals, [{ v: 0, label: "0" }, { v: actual.total, label: "real" }, { v: pct(sim.finals, 0.05), label: "5%" }], "total points");
  histogram($("mcDD"), sim.dds, [{ v: actual.maxDD, label: "real" }, { v: pct(sim.dds, 0.95), label: "95%" }], "worst drawdown (points)");
}
function histogram(box, sorted, refs, xTitle) {
  const W = box.clientWidth || 600, H = 240, m = { l: 44, r: 16, t: 18, b: 34 };
  // axis covers the middle 99% of simulations; the rare extremes fall into the edge bars
  const lo = Math.min(pct(sorted, 0.005), ...refs.map(r => r.v)), hi = Math.max(pct(sorted, 0.995), ...refs.map(r => r.v));
  const xt = niceTicks(lo, hi, 6), x0 = Math.min(xt[0], lo), x1 = Math.max(xt[xt.length - 1], hi);
  const nb = 40, bw = (x1 - x0) / nb || 1, counts = new Array(nb).fill(0);
  for (const v of sorted) counts[Math.max(0, Math.min(nb - 1, Math.floor((v - x0) / bw)))]++;
  const cmax = Math.max(...counts);
  const x = v => m.l + (v - x0) / (x1 - x0 || 1) * (W - m.l - m.r), y = c => m.t + (1 - c / cmax) * (H - m.t - m.b);
  const svg = svgEl("svg", { width: W, height: H, role: "img", "aria-label": xTitle });
  svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, stroke: "var(--axis)" }));
  for (const v of xt) svg.append(svgText({ x: x(v), y: H - m.b + 16, "text-anchor": "middle" }, v));
  svg.append(svgText({ x: m.l + (W - m.l - m.r) / 2, y: H - 2, "text-anchor": "middle" }, xTitle));
  svg.append(svgText({ x: m.l - 8, y: m.t + 4, "text-anchor": "end" }, (cmax / sorted.length * 100).toFixed(0) + "%"));
  counts.forEach((c, i) => {
    if (!c) return;
    const a = x(x0 + i * bw) + 1, b = x(x0 + (i + 1) * bw) - 1;
    const rect = svgEl("rect", { x: a, y: y(c), width: Math.max(1, b - a), height: H - m.b - y(c), rx: 2, fill: "var(--s1)", "fill-opacity": 0.85 });
    rect.addEventListener("pointermove", ev => {
      tip.replaceChildren(el("div", { class: "t-head" }, `${fmt(x0 + i * bw, 1)} to ${fmt(x0 + (i + 1) * bw, 1)}`),
        el("div", {}, `${(c / sorted.length * 100).toFixed(1)}% of simulations`));
      showTip(ev);
    });
    rect.addEventListener("pointerleave", hideTip);
    svg.append(rect);
  });
  for (const r of refs) refLine(svg, x(r.v), m.t - 10, H - m.b, r.label, W - m.r);
  box.replaceChildren(svg);
}

// ---- MES vs MGC: the latest run of each instrument --------------------------------------------
const INS_COMM = 1.30;              // $ per contract per round trip; the export has no commission
const INS_COLORS = ["--s1", "--s2"];
const INS_SKIP = new Set(["Instrument", "PointValue", "TickSize", "CodeVersion"]);
const insRoot = r => (r.instrument || "").split(" ")[0] || "?";
const insMoney = v => v == null ? "—" : (v < 0 ? "−$" : "$") + Math.abs(Math.round(v)).toLocaleString("en-US");
const insNum = (v, d = 2) => v === Infinity ? "no losses" : v == null || !isFinite(v) ? "—" : v.toFixed(d);
const insNet = t => t[C.cur] == null ? null : t[C.cur] - INS_COMM * (t[C.qty] || 0);
const insAtr = t => t[C.atr] ? t[C.pts] / t[C.atr] : null;
const insMean = a => { const v = a.filter(x => x != null && isFinite(x)); return v.length ? v.reduce((p, q) => p + q, 0) / v.length : null; };
const insMedian = a => { const v = a.filter(x => x != null && isFinite(x)).sort((p, q) => p - q); return v.length ? v[Math.floor(v.length / 2)] : null; };
function insStats(trades) {
  const net = trades.map(insNet).filter(v => v != null);
  const win = net.filter(v => v > 0).reduce((a, b) => a + b, 0), loss = -net.filter(v => v < 0).reduce((a, b) => a + b, 0);
  let cum = 0, peak = 0, dd = 0;
  for (const t of [...trades].sort((a, b) => a[C.exit] < b[C.exit] ? -1 : 1)) {
    const v = insNet(t); if (v == null) continue;
    cum += v; peak = Math.max(peak, cum); dd = Math.max(dd, peak - cum);
  }
  return { n: trades.length, net: net.length ? win - loss : null, pf: loss > 0 ? win / loss : (win > 0 ? Infinity : null),
           gross: trades.some(t => t[C.cur] != null) ? trades.reduce((a, t) => a + (t[C.cur] || 0), 0) : null,
           win: trades.length ? net.filter(v => v > 0).length / trades.length : null, dd,
           atr: insMean(trades.map(insAtr)), mfe: insMean(trades.map(t => t[C.atr] ? t[C.mfe] / t[C.atr] : null)),
           mae: insMean(trades.map(t => t[C.atr] ? t[C.mae] / t[C.atr] : null)), min: insMean(trades.map(t => t[C.min])),
           natr: insMedian(trades.map(t => t[C.atr] && t[C.eprice] ? t[C.atr] / t[C.eprice] * 100 : null)) };
}
function insLatest() {   // instrument root -> its newest run (runs are in time order; runs without trades are not loaded)
  const latest = new Map();
  for (const r of runs) latest.set(insRoot(r), r);
  return latest;
}
function insFillSelects() {   // the two instrument pickers: default MES and MGC (else the newest), remembered in the browser
  const latest = insLatest();
  const roots = [...latest.keys()].sort((a, b) => latest.get(b).id < latest.get(a).id ? -1 : 1);
  const order = ["MES", "MGC"].filter(s => latest.has(s));
  for (const s of roots) if (order.length < 2 && !order.includes(s)) order.push(s);
  let saved = [];
  try { saved = JSON.parse(localStorage.getItem("dornellInstruments") || "[]"); } catch (e) { }
  [$("insA"), $("insB")].forEach((sel, i) => {
    sel.replaceChildren();
    for (const s of roots) sel.append(el("option", { value: s }, `${s} (latest run ${latest.get(s).time})`));
    sel.value = latest.has(saved[i]) ? saved[i] : (order[i] || roots[0] || "");
    sel.addEventListener("change", () => {
      try { localStorage.setItem("dornellInstruments", JSON.stringify([$("insA").value, $("insB").value])); } catch (e) { }
      renderInstruments();
    });
  });
}
function insPick() {   // the newest run of each of the two picked instruments
  const latest = insLatest();
  const syms = [$("insA").value, $("insB").value].filter(s => latest.has(s));
  if (syms.length === 2 && syms[0] === syms[1]) return [];
  return syms.map(s => ({ sym: s, run: latest.get(s) }));
}
function insCell(tr, text, cls) { const td = el("td", { class: cls || "" }, text); tr.append(td); return td; }
function insSigned(td, v) { if (v != null) td.classList.add(v >= 0 ? "ins-pos" : "ins-neg"); return td; }
function insGroupTable(table, picks, keyOf, keys, label) {
  table.replaceChildren();
  const h1 = el("tr"); h1.append(el("th"));
  for (const p of picks) h1.append(el("th", { class: "grp first", colspan: 3 }, p.sym));
  const h2 = el("tr"); h2.append(el("th", {}, label));
  for (const p of picks) ["Trades", "Net", "PF"].forEach((h, i) => h2.append(el("th", { class: "num" + (i ? "" : " first") }, h)));
  table.append(el("thead")); table.tHead.append(h1, h2);
  const body = el("tbody"); table.append(body);
  for (const k of keys) {
    const tr = el("tr"); insCell(tr, String(k));
    for (const p of picks) {
      const s = insStats(p.run.trades.filter(t => keyOf(t) === k));
      insCell(tr, s.n ? String(s.n) : "", "num first" + (s.n && s.n < 10 ? " few" : ""));
      insSigned(insCell(tr, s.n ? insMoney(s.net) : "", "num" + (s.n && s.n < 10 ? " few" : "")), s.n ? s.net : null);
      insCell(tr, s.n ? insNum(s.pf) : "", "num" + (s.n && s.n < 10 ? " few" : ""));
    }
    body.append(tr);
  }
}

function renderInstruments() {
  const picks = insPick();
  const ok = picks.length === 2;
  $("insEmpty").hidden = ok; $("insBody").hidden = !ok;
  if (!ok) return;
  $("insTitle").textContent = `${picks[0].sym} vs ${picks[1].sym}: the latest NinjaTrader run of each`;
  $("insComm").textContent = "$" + INS_COMM.toFixed(2);
  const S = picks.map(p => insStats(p.run.trades));
  const span = r => { const e = r.trades.map(t => t[C.entry]).sort(); return `${e[0].slice(0, 10)} to ${e[e.length - 1].slice(0, 10)}`; };
  $("insLede").textContent = picks.map((p, i) => `${p.sym}: run ${p.run.time} (${p.run.instrument}, ${p.run.chart}), ${S[i].n} trades, ${span(p.run)}`).join("  ·  ")
    + `. ${picks[0].sym} ends at PF ${insNum(S[0].pf)} (${insMoney(S[0].net)}), ${picks[1].sym} at PF ${insNum(S[1].pf)} (${insMoney(S[1].net)}).`;

  // headline table
  const head = $("insHead"); head.replaceChildren();
  const hr = el("tr"); hr.append(el("th")); for (const p of picks) hr.append(el("th", { class: "num" }, p.sym));
  head.append(el("thead")); head.tHead.append(hr);
  const hb = el("tbody"); head.append(hb);
  const rows = [
    ["Trades", s => String(s.n)], ["Net after commission", s => insMoney(s.net), s => s.net], ["Net before commission", s => insMoney(s.gross), s => s.gross],
    ["Profit factor", s => insNum(s.pf)], ["Win rate", s => s.win == null ? "—" : (s.win * 100).toFixed(0) + "%"],
    ["Max drawdown", s => insMoney(-s.dd)], ["Avg trade (ATR)", s => insNum(s.atr, 3), s => s.atr],
    ["Avg best open profit, MFE (ATR)", s => insNum(s.mfe)], ["Avg worst open loss, MAE (ATR)", s => insNum(s.mae)],
    ["Avg minutes in trade", s => insNum(s.min, 0)], ["ATR at entry (% of price, median)", s => s.natr == null ? "—" : s.natr.toFixed(3) + "%"],
  ];
  for (const [label, f, sign] of rows) {
    const tr = el("tr"); insCell(tr, label);
    S.forEach(s => { const td = insCell(tr, f(s), "num"); if (sign) insSigned(td, sign(s)); });
    hb.append(tr);
  }

  // equity curves
  legendInto($("insLegend"), picks.map((p, i) => ({ name: `${p.sym} (${p.run.time})`, color: INS_COLORS[i] })));
  const series = picks.map(p => {
    let cum = 0;
    return [...p.run.trades].sort((a, b) => a[C.exit] < b[C.exit] ? -1 : 1)
      .map(t => { cum += insNet(t) || 0; return { t: Date.parse(t[C.exit].replace(" ", "T")), v: cum }; });
  });
  const box = $("insEquity"), W = box.clientWidth || 700, H = 300, m = { l: 64, r: 14, t: 10, b: 28 };
  const all = series.flat(), t0 = Math.min(...all.map(p => p.t)), t1 = Math.max(...all.map(p => p.t));
  const lo = Math.min(0, ...all.map(p => p.v)), hi = Math.max(0, ...all.map(p => p.v));
  const yt = niceTicks(lo, hi, 6), y0 = Math.min(yt[0], lo), y1 = Math.max(yt[yt.length - 1], hi);
  const x = v => m.l + (v - t0) / (t1 - t0 || 1) * (W - m.l - m.r), y = v => m.t + (1 - (v - y0) / (y1 - y0 || 1)) * (H - m.t - m.b);
  const svg = svgEl("svg", { width: W, height: H, role: "img", "aria-label": "Equity curves of the two runs in dollars" });
  for (const v of yt) {
    svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: v === 0 ? "var(--axis)" : "var(--grid)" }));
    svg.append(svgText({ x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }, insMoney(v)));
  }
  // date axis: years for long runs, months for short ones; as many labels as fit (about 70 px each)
  const fit = Math.max(2, Math.floor((W - m.l - m.r) / 70));
  const MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const ticks = [];
  if ((t1 - t0) > 730 * 864e5) {
    for (let yr = new Date(t0).getFullYear() + 1; yr <= new Date(t1).getFullYear(); yr++) ticks.push([new Date(yr, 0, 1), String(yr)]);
  } else {
    for (let d = new Date(new Date(t0).getFullYear(), new Date(t0).getMonth() + 1, 1); d.getTime() <= t1; d = new Date(d.getFullYear(), d.getMonth() + 1, 1))
      ticks.push([d, `${MON[d.getMonth()]} ${String(d.getFullYear()).slice(2)}`]);
  }
  const every = Math.max(1, Math.ceil(ticks.length / fit));
  ticks.forEach(([d, label], i) => {
    if (i % every) return;
    svg.append(svgEl("line", { x1: x(d.getTime()), x2: x(d.getTime()), y1: H - m.b, y2: H - m.b + 4, stroke: "var(--axis)" }));
    svg.append(svgText({ x: x(d.getTime()), y: H - 8, "text-anchor": "middle" }, label));
  });
  series.forEach((pts, i) => {
    if (!pts.length) return;
    svg.append(svgEl("path", { d: "M" + [{ t: pts[0].t, v: 0 }, ...pts].map(p => `${x(p.t)},${y(p.v)}`).join("L"),
      fill: "none", stroke: `var(${INS_COLORS[i]})`, "stroke-width": 1.75 }));
  });
  const cross = svgEl("line", { y1: m.t, y2: H - m.b, stroke: "var(--ink-2)", visibility: "hidden" }); svg.append(cross);
  const hit = svgEl("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }); svg.append(hit);
  hit.addEventListener("pointermove", ev => {
    const r = svg.getBoundingClientRect(), tt = t0 + (ev.clientX - r.left - m.l) / (W - m.l - m.r) * (t1 - t0);
    cross.setAttribute("x1", x(tt)); cross.setAttribute("x2", x(tt)); cross.setAttribute("visibility", "visible");
    const vals = series.map((pts, i) => { let v = 0; for (const p of pts) { if (p.t > tt) break; v = p.v; } return [picks[i].sym, insMoney(v)]; });
    tip.replaceChildren(...tipLines(new Date(tt).toISOString().slice(0, 10), vals)); showTip(ev);
  });
  hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
  box.replaceChildren(svg);

  // settings that differ
  const [a, b] = picks.map(p => p.run);
  const diffs = diffParams(a, b).filter(([k]) => !INS_SKIP.has(k));
  const dt = $("insDiff"); dt.replaceChildren();
  const dh = el("tr"); dh.append(el("th", {}, "Setting"), el("th", {}, picks[0].sym), el("th", {}, picks[1].sym));
  dt.append(el("thead")); dt.tHead.append(dh);
  const db = el("tbody"); dt.append(db);
  if (!diffs.length) { const tr = el("tr"); tr.append(el("td", { colspan: 3, class: "empty" }, "None: both runs use the same settings.")); db.append(tr); }
  for (const [k, va, vb] of diffs) { const tr = el("tr"); insCell(tr, k); insCell(tr, va ?? "-"); insCell(tr, vb ?? "-"); db.append(tr); }

  // settings in ATR
  const st = $("insScale"); st.replaceChildren();
  const sh = el("tr"); sh.append(el("th", {}, "Setting")); for (const p of picks) sh.append(el("th", { class: "num" }, p.sym));
  st.append(el("thead")); st.tHead.append(sh);
  const sb = el("tbody"); st.append(sb);
  const scaleRows = [["Stop loss", "StopNATR", "StopATR"], ["Partial sale 1", "Partial1NATR", "Partial1ATR"],
                     ["Partial sale 2", "Partial2NATR", "Partial2ATR"], ["Min NATR filter", "MinNATR", null]];
  for (const [label, pctKey, atrKey] of scaleRows) {
    const tr = el("tr"); insCell(tr, label);
    picks.forEach((p, i) => {
      const r = p.run, atrMode = (r.params.ExitUnit || "PercentOfPrice") === "ATR" && atrKey;
      const used = label.startsWith("Partial") ? param(r, label.endsWith("1") ? "Partial1Percent" : "Partial2Percent") > 0 : true;
      let text = "off";
      if (atrMode) { const v = param(r, atrKey); if (v > 0 && used) text = `${v} ATR (ATR mode) = ${S[i].natr ? (v * S[i].natr).toFixed(3) + " %" : "?"}`; }
      else { const v = param(r, pctKey); if (v > 0 && used) text = `${v} % = ${S[i].natr ? (v / S[i].natr).toFixed(2) + " ATR" : "?"}`; }
      insCell(tr, text, "num");
    });
    sb.append(tr);
  }

  // by hour, year, exit reason
  const hours = [...new Set(picks.flatMap(p => p.run.trades.map(t => +t[C.entry].slice(11, 13))))].sort((p, q) => p - q);
  insGroupTable($("insHour"), picks, t => +t[C.entry].slice(11, 13), hours, "Hour");
  const years = [...new Set(picks.flatMap(p => p.run.trades.map(t => t[C.entry].slice(0, 4))))].sort();
  insGroupTable($("insYear"), picks, t => t[C.entry].slice(0, 4), years, "Year");
  const reasons = [...new Set(picks.flatMap(p => p.run.trades.map(t => t[C.reason])))].sort();
  insGroupTable($("insReason"), picks, t => t[C.reason], reasons, "Exit reason");
  renderLadder();
}

// ---- parameter ladder (Python replica, ladder.json from TestScripts/14 ladder.py) ---------------
// general names; each instrument's own values (from its latest run) are in the tooltips and the text above
const LAD_STEP = { bare: "Bare (all off)", area: "+ MACD area", hours: "+ Entry hours", noentry: "+ No-entry window", sma: "+ SMA trend filter",
  natr: "+ NATR(8) filter", regime: "+ Regime NATR", dollars: "+ Dollar floor", ext: "+ Max SMA distance", pullback: "+ Pullback entry",
  handover: "+ Hand-over 1h/4h", partials: "+ Partial sales", stop: "+ Stop loss" };
const LAD_RULE = { area: "MACD area", hours: "Entry hours", noentry: "No-entry window", sma: "SMA trend filter", natr: "NATR(8) filter", regime: "Regime NATR", dollars: "Dollar floor",
  ext: "Max SMA distance", pullback: "Pullback entry", handover: "Hand-over 1h/4h",
  partials: "Partial sales", stop: "Stop loss" };
const ladLabel = (sym, key) => ((DATA.ladder.source || {})[sym] || {}).labels?.[key] || LAD_RULE[key] || key;
const ladValue = (sym, key) => ((DATA.ladder.source || {})[sym] || {}).values?.[key];
// y-axis label: the rule's name, and under it each instrument's value in its colour (one grey value when equal)
function ladValueParts(syms, key) {
  if (key === "bare") return [];
  const vals = syms.map(s => ladValue(s, key));
  if (vals.some(v => v == null)) return [];
  if (vals.every(v => v === vals[0])) return [[vals[0] + (syms.length > 1 ? " (both)" : ""), "var(--ink-2)"]];
  return vals.flatMap((v, i) => (i ? [["  ·  ", "var(--ink-2)"]] : []).concat([[`${syms[i]} ${v}`, `var(${INS_COLORS[i]})`]]));
}
function ladLabelWidth(syms, keys, names) {   // rough text width (11 px font), before the svg is on the page
  return Math.max(...keys.map(k => Math.max((names[k] || k).length * 6.3, ladValueParts(syms, k).reduce((a, [t]) => a + t.length * 5.9, 0))));
}
function ladYLabel(svg, xRight, yc, name, parts) {
  svg.append(svgText({ x: xRight, y: parts.length ? yc - 2 : yc + 4, "text-anchor": "end", style: "fill:var(--ink)" }, name));
  if (!parts.length) return;
  const t = svgEl("text", { x: xRight, y: yc + 12, "text-anchor": "end", style: "font-size:10.5px" });
  for (const [text, color] of parts) { const s = svgEl("tspan", { style: `fill:${color}` }); s.textContent = text; t.append(s); }
  svg.append(t);
}
const ladRows = (sym, view) => (DATA.ladder.results[sym] || []).filter(r => r.view === view);
const ladRow = (sym, view, key) => ladRows(sym, view).find(r => r.key === key) || null;
const ladBase = sym => ladRow(sym, "ladder", "stop");
const ladDelta = (sym, key) => { const a = ladBase(sym), b = ladRow(sym, "without", key); return a && b && a.pf != null && b.pf != null ? a.pf - b.pf : null; };

function ladPick(L) {   // the two ladder pickers: default MES and MGC, remembered in the browser
  const all = Object.keys(L.results), A = $("ladA"), B = $("ladB");
  if (!A.options.length) {
    let saved = [];
    try { saved = JSON.parse(localStorage.getItem("dornellLadder") || "[]"); } catch (e) { }
    const def = ["MES", "MGC"].filter(s => all.includes(s)).concat(all).filter((s, i, a) => a.indexOf(s) === i);
    [A, B].forEach((sel, i) => {
      for (const s of all) sel.append(el("option", { value: s }, s));
      sel.value = all.includes(saved[i]) ? saved[i] : (def[i] || all[0]);
      sel.addEventListener("change", () => {
        try { localStorage.setItem("dornellLadder", JSON.stringify([A.value, B.value])); } catch (e) { }
        renderLadder();
      });
    });
  }
  return A.value === B.value ? [A.value] : [A.value, B.value];
}
function renderLadder() {
  const L = DATA.ladder;
  $("ladEmpty").hidden = !!L;
  for (const c of document.querySelectorAll(".lad-part")) c.hidden = !L;
  if (!L) { $("ladLede").textContent = ""; return; }
  const syms = ladPick(L);
  const ba = ladBase(syms[0]), bb = ladBase(syms[1]);
  const src = L.source || {};
  const runTime = name => name ? `${name.slice(0, 4)}-${name.slice(4, 6)}-${name.slice(6, 8)} ${name.slice(9, 11)}:${name.slice(11, 13)}` : null;
  const from = syms.map(s => {
    const x = src[s] || {};
    const what = x.borrowed ? `${s} has no run of its own and uses the settings of the MES run of ${runTime(x.run)}`
      : x.run ? `${s} uses the settings of its run of ${runTime(x.run)}` : `${s} uses the built-in baseline (no run found)`;
    const vals = x.labels ? ` (${["hours", "stop"].map(k => x.labels[k]).filter(Boolean).join(", ")})` : "";
    const miss = x.notes && x.notes.length ? `; not reproduced: ${x.notes.join(", ")}` : "";
    return what + vals + miss;
  }).join(". ");
  $("ladLede").textContent = `Replica backtest ${L.start} to ${L.end}, made ${L.made}. ${from}. With all its rules on, ${syms[0]} ends at PF ${insNum(ba && ba.pf)} (${insMoney(ba && ba.net)}) ${syms[1] ? ` and ${syms[1]} at PF ${insNum(bb && bb.pf)} (${insMoney(bb && bb.net)})` : ""}.`;
  legendInto($("ladLegend1"), syms.map((s, i) => ({ name: s, color: INS_COLORS[i] })));
  legendInto($("ladLegend2"), syms.map((s, i) => ({ name: s, color: INS_COLORS[i] })));
  ladStepChart($("ladChart"), syms);
  ladRuleChart($("ladRules"), syms, ladRows(syms[0], "without").map(r => r.key));
}

function ladStepChart(box, syms) {
  const steps = ladRows(syms[0], "ladder").map(r => r.key);
  const W = box.clientWidth || 600, rowH = 40;
  const m = { l: Math.min(W * 0.5, ladLabelWidth(syms, steps, LAD_STEP) + 14), r: 64, t: 22, b: 6 }, H = m.t + m.b + rowH * steps.length;
  const all = syms.flatMap(s => ladRows(s, "ladder").map(r => r.pf)).filter(v => v != null);
  const lo = Math.min(0.8, ...all), hi = Math.max(1.2, ...all);
  const xt = niceTicks(lo, hi, Math.max(3, Math.floor((W - m.l - m.r) / 70)));
  const x0 = Math.min(xt[0], lo), x1 = Math.max(xt[xt.length - 1], hi);
  const x = v => m.l + (v - x0) / (x1 - x0 || 1) * (W - m.l - m.r), y = i => m.t + rowH * (i + 0.5);
  const svg = svgEl("svg", { width: W, height: H, role: "img", "aria-label": "Profit factor per instrument at each step of the ladder" });
  for (const v of xt) {
    svg.append(svgEl("line", { x1: x(v), x2: x(v), y1: m.t - 4, y2: H - m.b, stroke: "var(--grid)" }));
    svg.append(svgText({ x: x(v), y: m.t - 8, "text-anchor": "middle" }, v.toFixed(1)));
  }
  svg.append(svgEl("line", { x1: x(1), x2: x(1), y1: m.t - 4, y2: H - m.b, stroke: "var(--ink-2)", "stroke-dasharray": "4 3", opacity: 0.7 }));
  steps.forEach((k, i) => ladYLabel(svg, m.l - 10, y(i), LAD_STEP[k] || k, ladValueParts(syms, k)));
  syms.forEach((s, si) => {
    const rows = ladRows(s, "ladder").filter(r => r.pf != null), c = `var(${INS_COLORS[si]})`;
    if (!rows.length) return;
    const idx = r => steps.indexOf(r.key);
    svg.append(svgEl("path", { d: "M" + rows.map(r => `${x(r.pf)},${y(idx(r))}`).join("L"), fill: "none", stroke: c, "stroke-width": 1.5, opacity: 0.5 }));
    for (const r of rows) {
      const dot = svgEl("circle", { cx: x(r.pf), cy: y(idx(r)), r: 5, fill: c, tabindex: 0 });
      dot.addEventListener("pointermove", ev => {
        tip.replaceChildren(...tipLines(`${s} · ${r.key === "bare" ? "every rule off" : "+ " + ladLabel(s, r.key)}`,
          [["profit factor", insNum(r.pf)], ["net", insMoney(r.net)], ["trades", r.n.toLocaleString("en-US")], ["avg trade (ATR)", insNum(r.avg_atr, 3)]]));
        showTip(ev);
      });
      dot.addEventListener("pointerleave", hideTip);
      svg.append(dot);
    }
    const last = rows[rows.length - 1];
    svg.append(svgText({ x: x(last.pf) + 9, y: y(idx(last)) + (si ? 14 : -6), style: `fill:${c}` }, `${s} ${insNum(last.pf)}`));
  });
  box.replaceChildren(svg);
}

function ladRuleChart(box, syms, rules) {
  const W = box.clientWidth || 600, rowH = 40, bh = 11;
  const m = { l: Math.min(W * 0.5, ladLabelWidth(syms, rules, LAD_RULE) + 14), r: 48, t: 22, b: 6 }, H = m.t + m.b + rowH * rules.length;
  const vals = rules.flatMap(k => syms.map(s => ladDelta(s, k))).filter(v => v != null);
  const ext = Math.max(0.1, ...vals.map(Math.abs));
  const xt = niceTicks(-ext, ext, Math.max(3, Math.floor((W - m.l - m.r) / 70)));
  const x0 = Math.min(xt[0], -ext), x1 = Math.max(xt[xt.length - 1], ext);
  const x = v => m.l + (v - x0) / (x1 - x0 || 1) * (W - m.l - m.r);
  const svg = svgEl("svg", { width: W, height: H, role: "img", "aria-label": "Profit factor each rule adds, per instrument" });
  for (const v of xt) {
    svg.append(svgEl("line", { x1: x(v), x2: x(v), y1: m.t - 4, y2: H - m.b, stroke: v === 0 ? "var(--axis)" : "var(--grid)" }));
    svg.append(svgText({ x: x(v), y: m.t - 8, "text-anchor": "middle" }, (v > 0 ? "+" : "") + v.toFixed(1)));
  }
  rules.forEach((k, i) => {
    const yc = m.t + rowH * (i + 0.5);
    ladYLabel(svg, m.l - 10, yc, LAD_RULE[k] || k, ladValueParts(syms, k));
    syms.forEach((s, si) => {
      const v = ladDelta(s, k); if (v == null) return;
      const yy = yc - bh - 1 + si * (bh + 2), c = `var(${INS_COLORS[si]})`;
      const bar = svgEl("rect", { x: Math.min(x(0), x(v)), y: yy, width: Math.max(1, Math.abs(x(v) - x(0))), height: bh, rx: 2, fill: c });
      const w = ladRow(s, "without", k), b = ladBase(s);
      bar.addEventListener("pointermove", ev => {
        tip.replaceChildren(...tipLines(`${s} · ${ladLabel(s, k)}`,
          [["PF with the rule", insNum(b.pf)], ["PF without it", insNum(w.pf)], ["net without it", insMoney(w.net)]]));
        showTip(ev);
      });
      bar.addEventListener("pointerleave", hideTip);
      svg.append(bar);
      svg.append(svgText({ x: x(v) + (v >= 0 ? 4 : -4), y: yy + bh - 1, "text-anchor": v >= 0 ? "start" : "end" }, fmt(v)));
    });
  });
  box.replaceChildren(svg);
}

// ---- Price chart: 15m candles and MACD(5, 36, 5) of one instrument, from prices/<SYM>_15m.js ----------------
// Times are NinjaTrader chart time (Stockholm) kept as if UTC, so they print unchanged in any browser time zone.
const PX = { cache: {}, state: null, hover: -1 };
const PX_MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const pxPad = v => String(v).padStart(2, "0");
const pxDay = t => { const d = new Date(t); return `${d.getUTCFullYear()}-${pxPad(d.getUTCMonth() + 1)}-${pxPad(d.getUTCDate())}`; };
const pxTime = t => { const d = new Date(t); return `${pxDay(t)} ${pxPad(d.getUTCHours())}:${pxPad(d.getUTCMinutes())}`; };
const pxParse = s => Date.parse(s.replace(" ", "T").slice(0, 19) + "Z");
const pxFirstAfter = (T, v) => { let lo = 0, hi = T.length; while (lo < hi) { const m = (lo + hi) >> 1; if (T[m] > v) hi = m; else lo = m + 1; } return lo; };
const pxFirstAtOrAfter = (T, v) => { let lo = 0, hi = T.length; while (lo < hi) { const m = (lo + hi) >> 1; if (T[m] >= v) hi = m; else lo = m + 1; } return lo; };

function pxDecode(raw) {
  const n = raw.dc.length + 1, tk = raw.tick;
  const T = new Float64Array(n), O = new Float64Array(n), H = new Float64Array(n), L = new Float64Array(n), Cl = new Float64Array(n);
  let m = raw.t0, c = raw.c0;
  for (let i = 0; i < n; i++) {
    if (i) { m += raw.dt[i - 1]; c += raw.dc[i - 1]; }
    T[i] = m * 60000; Cl[i] = c * tk; O[i] = (c + raw.o[i]) * tk; H[i] = (c + raw.h[i]) * tk; L[i] = (c + raw.l[i]) * tk;
  }
  const ema = (src, len) => {   // NinjaTrader EMA: starts at the first value
    const k = 2 / (len + 1), out = new Float64Array(src.length); let v = src[0];
    for (let i = 0; i < src.length; i++) { v = i ? k * src[i] + (1 - k) * v : src[i]; out[i] = v; }
    return out;
  };
  const f = ema(Cl, 5), s = ema(Cl, 36), M = new Float64Array(n);
  for (let i = 0; i < n; i++) M[i] = f[i] - s[i];
  const S = ema(M, 5), D = new Float64Array(n);
  for (let i = 0; i < n; i++) D[i] = M[i] - S[i];
  const dec = (String(tk).split(".")[1] || "").length;
  const A = new Float64Array(n);   // Wilder ATR(14)
  for (let i = 0; i < n; i++) {
    const tr = i ? Math.max(H[i] - L[i], Math.abs(H[i] - Cl[i - 1]), Math.abs(L[i] - Cl[i - 1])) : H[i] - L[i];
    A[i] = i ? A[i - 1] + (tr - A[i - 1]) / 14 : tr;
  }
  return { n, T, O, H, L, C: Cl, M, S, D, A, tick: tk, dec };
}
function pxLoad(sym, done) {
  const take = () => { if (window.PRICES && PRICES[sym]) { PX.cache[sym] = pxDecode(PRICES[sym]); delete PRICES[sym]; } return PX.cache[sym]; };
  if (PX.cache[sym] || take()) return done(PX.cache[sym]);
  const info = (DATA.prices || []).find(p => p.sym === sym);
  if (!info) return;
  $("pxInfo").textContent = `Loading ${sym} …`;
  const s = document.createElement("script");
  s.src = info.file;
  s.onload = () => { if (take()) done(PX.cache[sym]); };
  s.onerror = () => { $("pxInfo").textContent = `Could not load ${info.file}: it should be next to dashboard.html.`; };
  document.head.append(s);
}
function pxFillControls() {
  const list = DATA.prices || [], sel = $("pxSym");
  for (const p of list) sel.append(el("option", { value: p.sym }, `${p.sym} (${p.start.slice(0, 10)} to ${p.end.slice(0, 10)})`));
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem("dornellPrices") || "{}"); } catch (e) { }
  sel.value = list.some(p => p.sym === saved.sym) ? saved.sym : (list.some(p => p.sym === "MES") ? "MES" : (list[0] || {}).sym || "");
  if (saved.from && saved.to) { $("pxFrom").value = saved.from; $("pxTo").value = saved.to; }
  pxKeepRange();
}
function pxKeepRange() {   // a range outside the picked instrument's data becomes its last week
  const p = (DATA.prices || []).find(q => q.sym === $("pxSym").value);
  if (!p) return;
  const f = $("pxFrom").value, t = $("pxTo").value;
  if (f && t && f <= p.end.slice(0, 10) && t >= p.start.slice(0, 10) && f <= t) return;
  const end = Date.parse(p.end.slice(0, 10) + "T00:00Z");
  $("pxTo").value = pxDay(end); $("pxFrom").value = pxDay(end - 6 * 864e5);
}
function pxShift(dir) {
  const f = Date.parse($("pxFrom").value + "T00:00Z"), t = Date.parse($("pxTo").value + "T00:00Z");
  if (!(t >= f)) return;
  const span = t - f + 864e5;
  $("pxFrom").value = pxDay(f + dir * span); $("pxTo").value = pxDay(t + dir * span);
  renderPrices();
}
function renderPrices() {
  const sym = $("pxSym").value;
  if (!sym) { $("pxInfo").textContent = "No price files: put a 1m CSV (<SYM>_1MIN.csv) in Dropbox\\Trading\\NinjaTrader and rebuild the dashboard."; return; }
  try { localStorage.setItem("dornellPrices", JSON.stringify({ sym, from: $("pxFrom").value, to: $("pxTo").value })); } catch (e) { }
  pxLoad(sym, d => { if ($("pxSym").value === sym && activeTab === "prices") { pxBuild(sym, d); cxRender(sym, d); } });
}
function pxBuild(sym, d) {
  const t0 = Date.parse($("pxFrom").value + "T00:00Z"), t1 = Date.parse($("pxTo").value + "T00:00Z") + 864e5;
  PX.state = null; PX.hover = -1;
  const cv = $("pxCanvas");
  const blank = msg => { $("pxInfo").textContent = msg; cv.width = 0; cv.height = 0; cv.style.height = "0px"; $("pxLegend").replaceChildren(); $("pxTitle").textContent = "Price chart"; };
  if (!(t1 > t0)) return blank("Pick a From date on or before the To date.");
  const a = pxFirstAfter(d.T, t0), b = pxFirstAfter(d.T, t1), n = b - a;
  if (n <= 0) return blank(`No ${sym} bars in that period (data from ${pxTime(d.T[0])} to ${pxTime(d.T[d.n - 1])}).`);
  // trades of the instrument's newest run that touch the period: bar index of entry and exit
  const run = insLatest().get(sym), trades = [];
  if ($("pxTrades").checked && run) {
    for (const t of run.trades) {
      const te = pxParse(t[C.entry]), tx = pxParse(t[C.exit]);
      if (tx < t0 || te > t1 || t[C.eprice] == null) continue;
      trades.push({ t, ie: pxFirstAtOrAfter(d.T, te), ix: pxFirstAtOrAfter(d.T, tx), pe: t[C.eprice], px: t[C.eprice] + t[C.dir] * t[C.pts], net: insNet(t) });
    }
  }
  const W = $("pxBox").clientWidth || 900, m = { l: 8, r: 78, t: 8 }, plotW = W - m.l - m.r;
  // first view: the whole period when every candle can be at least 2 px wide, else its last part at 5 px
  const fit = Math.floor(plotW / 2), vn = n <= fit ? n : Math.floor(plotW / 5);
  PX.state = { sym, d, a, b, n, trades, run, W, m, hp: 430, gapH: 26, hm: 150, plotW, vs: b - vn, ve: b, yAuto: true, yLo: 0, yHi: 1 };
  PX.state.H = m.t + PX.state.hp + PX.state.gapH + PX.state.hm + 24;
  const last = d.C[b - 1], chg = last - d.O[a];
  let hi = -Infinity, lo = Infinity; for (let i = a; i < b; i++) { if (d.H[i] > hi) hi = d.H[i]; if (d.L[i] < lo) lo = d.L[i]; }
  $("pxInfo").textContent = `${n} bars · open ${d.O[a].toFixed(d.dec)} · close ${last.toFixed(d.dec)} (${chg >= 0 ? "+" : ""}${chg.toFixed(d.dec)}, ${(chg / d.O[a] * 100).toFixed(2)} %) · high ${hi.toFixed(d.dec)} · low ${lo.toFixed(d.dec)}`
    + ($("pxTrades").checked ? (run ? ` · ${trades.length} trades of run ${run.time}` : ` · no ${sym} run with trades`) : "")
    + " · wheel = zoom, drag = move; drag or wheel on the price axis = stretch it, double-click it = auto";
  legendInto($("pxLegend"), [{ name: "MACD (5, 36, 5)", color: "--s1" }, { name: "Signal", color: "--s2" }]);
  pxDraw();
}
function pxGroups(S) {   // the visible bars, combined only when there are more than 1 per pixel
  const { d, vs, ve, plotW } = S, n = ve - vs, k = Math.max(1, Math.ceil(n / plotW)), g = Math.ceil(n / k);
  const G = { o: [], h: [], l: [], c: [], m: [], s: [], d: [], ta: [], tb: [], i0: [], i1: [] };
  for (let j = 0; j < g; j++) {
    const i0 = vs + j * k, i1 = Math.min(ve, i0 + k) - 1;
    let hi = -Infinity, lo = Infinity;
    for (let i = i0; i <= i1; i++) { if (d.H[i] > hi) hi = d.H[i]; if (d.L[i] < lo) lo = d.L[i]; }
    G.o.push(d.O[i0]); G.h.push(hi); G.l.push(lo); G.c.push(d.C[i1]);
    G.m.push(d.M[i1]); G.s.push(d.S[i1]); G.d.push(d.D[i1]); G.ta.push(d.T[i0] - 15 * 60000); G.tb.push(d.T[i1]); G.i0.push(i0); G.i1.push(i1);
  }
  return { k, g, G };
}
function pxDraw() {
  const S = PX.state, cv = $("pxCanvas");
  if (!S) return;
  const { d, m, hp, gapH, hm, W, H, plotW } = S, dpr = window.devicePixelRatio || 1;
  const { k, g, G } = pxGroups(S), cw = plotW / g;
  S.k = k; S.g = g; S.G = G; S.cw = cw;
  // y range: auto = the visible bars (and visible trade prices), else the range the user stretched
  if (S.yAuto) {
    let lo = Math.min(...G.l), hi = Math.max(...G.h);
    for (const tr of S.trades) { if (tr.ie >= S.vs && tr.ie < S.ve) { lo = Math.min(lo, tr.pe); hi = Math.max(hi, tr.pe); } if (tr.ix >= S.vs && tr.ix < S.ve) { lo = Math.min(lo, tr.px); hi = Math.max(hi, tr.px); } }
    const pad = (hi - lo) * 0.05 || d.tick * 4; S.yLo = lo - pad; S.yHi = hi + pad;
  }
  const mLo0 = Math.min(0, ...G.m, ...G.s, ...G.d), mHi0 = Math.max(0, ...G.m, ...G.s, ...G.d), mPad = (mHi0 - mLo0) * 0.08 || d.tick;
  const mLo = mLo0 - mPad, mHi = mHi0 + mPad;
  $("pxTitle").textContent = `${S.sym} 15m · ${pxTime(G.ta[0])} to ${pxTime(G.tb[g - 1])}` + (k > 1 ? ` · zoomed out: each candle = ${k} × 15m bars` : "")
    + (S.yAuto ? "" : " · y-axis set by hand");
  cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); cv.style.height = H + "px"; cv.style.width = W + "px";
  const cx = cv.getContext("2d"); cx.setTransform(dpr, 0, 0, dpr, 0, 0); cx.clearRect(0, 0, W, H);
  const css = getComputedStyle(document.querySelector(".viz-root")), col = v => css.getPropertyValue(v).trim();
  const ink = col("--ink"), ink2 = col("--ink-2"), grid = col("--grid"), axis = col("--axis"), up = col("--up"), down = col("--down");
  const x = j => m.l + (j + 0.5) * cw, right = m.l + plotW;
  const yP = v => m.t + (1 - (v - S.yLo) / (S.yHi - S.yLo)) * hp;
  const mTop = m.t + hp + gapH, yM = v => mTop + (1 - (v - mLo) / (mHi - mLo)) * hm;
  cx.font = "11px system-ui, -apple-system, 'Segoe UI', sans-serif"; cx.textBaseline = "middle"; cx.lineWidth = 1;
  // time grid and labels: about every 120 px, day and time for short views
  const spanDays = (G.tb[g - 1] - G.ta[0]) / 864e5, every = Math.max(1, Math.ceil(120 / cw));
  const lab = t => { const dt = new Date(t), day = `${dt.getUTCDate()} ${PX_MON[dt.getUTCMonth()]}`;
    return spanDays <= 12 ? `${day} ${pxPad(dt.getUTCHours())}:${pxPad(dt.getUTCMinutes())}` : spanDays <= 500 ? day : `${PX_MON[dt.getUTCMonth()]} ${dt.getUTCFullYear()}`; };
  cx.textAlign = "center";
  for (let j = 0; j < g; j += every) {
    if (x(j) < m.l + 30 || x(j) > right - 30) continue;
    cx.strokeStyle = grid; cx.beginPath(); cx.moveTo(Math.round(x(j)) + 0.5, m.t); cx.lineTo(Math.round(x(j)) + 0.5, mTop + hm); cx.stroke();
    cx.fillStyle = ink2; cx.fillText(lab(G.tb[j]), x(j), mTop + hm + 13);
  }
  // price grid
  const pTicks = niceTicks(S.yLo, S.yHi, 8).filter(v => v >= S.yLo && v <= S.yHi);
  for (const v of pTicks) { cx.strokeStyle = grid; cx.beginPath(); cx.moveTo(m.l, Math.round(yP(v)) + 0.5); cx.lineTo(right, Math.round(yP(v)) + 0.5); cx.stroke(); }
  // candles (clipped to the price pane, since a stretched axis can push them outside)
  cx.save(); cx.beginPath(); cx.rect(m.l, m.t, plotW, hp); cx.clip();
  const bw = Math.max(1, Math.min(16, cw * 0.7));
  for (let j = 0; j < g; j++) {
    const c = G.c[j] >= G.o[j] ? up : down, xc = Math.round(x(j)) + 0.5;
    cx.strokeStyle = c; cx.fillStyle = c;
    cx.beginPath(); cx.moveTo(xc, yP(G.h[j])); cx.lineTo(xc, yP(G.l[j])); cx.stroke();
    const y1 = yP(Math.max(G.o[j], G.c[j])), y2 = yP(Math.min(G.o[j], G.c[j]));
    cx.fillRect(xc - bw / 2, y1, bw, Math.max(1, y2 - y1));
  }
  // trades: dashed line from entry to exit, triangle at the entry, dot at the exit
  S.marks = [];
  const gOf = i => Math.floor((i - S.vs) / k);
  for (const tr of S.trades) {
    const ge = gOf(tr.ie), gx = gOf(tr.ix);
    if (gx < 0 || ge >= g) continue;
    const c = tr.net == null ? ink2 : tr.net > 0 ? up : down;
    const xe = ge < 0 ? m.l : x(ge), xx = gx >= g ? right : x(gx);
    cx.strokeStyle = c; cx.setLineDash([4, 3]); cx.beginPath(); cx.moveTo(xe, yP(tr.pe)); cx.lineTo(xx, yP(tr.px)); cx.stroke(); cx.setLineDash([]);
    cx.fillStyle = c;
    if (ge >= 0) {
      const ye = yP(tr.pe), s = tr.t[C.dir] > 0 ? 1 : -1;
      cx.beginPath(); cx.moveTo(xe, ye); cx.lineTo(xe - 6, ye + 9 * s); cx.lineTo(xe + 6, ye + 9 * s); cx.closePath(); cx.fill();
      S.marks.push({ x: xe, y: ye + 5 * s, tr });
    }
    if (gx < g) { cx.beginPath(); cx.arc(xx, yP(tr.px), 4, 0, 2 * Math.PI); cx.fill(); S.marks.push({ x: xx, y: yP(tr.px), tr }); }
  }
  cx.restore();
  // MACD pane: grid, histogram, MACD and signal lines
  const mTicks = niceTicks(mLo, mHi, 4).filter(v => v >= mLo && v <= mHi);
  for (const v of mTicks) { cx.strokeStyle = Math.abs(v) < 1e-12 ? axis : grid; cx.beginPath(); cx.moveTo(m.l, Math.round(yM(v)) + 0.5); cx.lineTo(right, Math.round(yM(v)) + 0.5); cx.stroke(); }
  const zero = yM(0), hwid = Math.max(1, cw * 0.6);
  cx.globalAlpha = 0.6;
  for (let j = 0; j < g; j++) { cx.fillStyle = G.d[j] >= 0 ? col("--band-inner") : col("--neg"); const yv = yM(G.d[j]); cx.fillRect(x(j) - hwid / 2, Math.min(yv, zero), hwid, Math.max(1, Math.abs(yv - zero))); }
  cx.globalAlpha = 1;
  for (const [arr, v] of [[G.m, "--s1"], [G.s, "--s2"]]) {
    cx.strokeStyle = col(v); cx.lineWidth = 1.5; cx.beginPath();
    for (let j = 0; j < g; j++) { if (j) cx.lineTo(x(j), yM(arr[j])); else cx.moveTo(x(j), yM(arr[j])); }
    cx.stroke();
  }
  cx.lineWidth = 1;
  // y-axes on the right: an axis line, tick marks and labels for price and MACD
  cx.strokeStyle = axis; cx.beginPath(); cx.moveTo(right + 0.5, m.t); cx.lineTo(right + 0.5, m.t + hp); cx.moveTo(right + 0.5, mTop); cx.lineTo(right + 0.5, mTop + hm); cx.stroke();
  cx.textAlign = "left"; cx.fillStyle = ink;
  const pDec = Math.min(d.dec, 4);
  for (const v of pTicks) { const yy = Math.round(yP(v)) + 0.5; cx.beginPath(); cx.moveTo(right, yy); cx.lineTo(right + 5, yy); cx.stroke(); cx.fillText(v.toFixed(pDec), right + 8, yy); }
  for (const v of mTicks) { const yy = Math.round(yM(v)) + 0.5; cx.beginPath(); cx.moveTo(right, yy); cx.lineTo(right + 5, yy); cx.stroke(); cx.fillText(Math.abs(v) < 1e-12 ? "0" : String(+v.toPrecision(3)), right + 8, yy); }
  cx.fillStyle = ink2; cx.fillText("MACD", right + 8, mTop - 9);
  // last close of the view as a tag on the axis
  const lc = G.c[g - 1], ly = yP(lc);
  if (ly >= m.t && ly <= m.t + hp) {
    cx.fillStyle = G.c[g - 1] >= G.o[g - 1] ? up : down; cx.fillRect(right + 1, ly - 8, m.r - 4, 16);
    cx.fillStyle = "#ffffff"; cx.fillText(lc.toFixed(pDec), right + 8, ly);
  }
  // crosshair with the price at the mouse on the axis
  if (PX.hover >= 0 && PX.hover < g) {
    cx.strokeStyle = ink2; cx.globalAlpha = 0.5; cx.setLineDash([3, 3]);
    cx.beginPath(); cx.moveTo(Math.round(x(PX.hover)) + 0.5, m.t); cx.lineTo(Math.round(x(PX.hover)) + 0.5, mTop + hm);
    if (PX.my >= m.t && PX.my <= m.t + hp) { cx.moveTo(m.l, PX.my + 0.5); cx.lineTo(right, PX.my + 0.5); }
    cx.stroke(); cx.setLineDash([]); cx.globalAlpha = 1;
    if (PX.my >= m.t && PX.my <= m.t + hp) {
      const v = S.yLo + (1 - (PX.my - m.t) / hp) * (S.yHi - S.yLo);
      cx.fillStyle = ink2; cx.fillRect(right + 1, PX.my - 8, m.r - 4, 16); cx.fillStyle = col("--surface"); cx.fillText(v.toFixed(pDec), right + 8, PX.my);
    }
  }
  S.x = x; S.yP = yP; S.mTop = mTop; S.right = right;
}
// mouse: wheel = zoom time (on the price axis: stretch prices), drag = move, drag on the price axis = stretch prices
function pxZoomTime(S, factor, atX) {
  const n = S.ve - S.vs, nn = Math.max(20, Math.min(S.n, Math.round(n * factor)));
  const frac = Math.min(1, Math.max(0, (atX - S.m.l) / S.plotW)), anchor = S.vs + frac * n;
  let vs = Math.round(anchor - frac * nn); vs = Math.max(S.a, Math.min(S.b - nn, vs));
  S.vs = vs; S.ve = vs + nn;
}
function pxStretchY(S, factor) {
  const mid = (S.yLo + S.yHi) / 2, half = (S.yHi - S.yLo) / 2 * factor;
  S.yAuto = false; S.yLo = mid - half; S.yHi = mid + half;
}
function pxWheel(ev) {
  const S = PX.state; if (!S) return;
  ev.preventDefault();
  const r = $("pxCanvas").getBoundingClientRect(), mx = ev.clientX - r.left, f = ev.deltaY > 0 ? 1.15 : 1 / 1.15;
  if (mx > S.right) pxStretchY(S, f); else pxZoomTime(S, f, mx);
  hideTip(); pxDraw();
}
function pxDown(ev) {
  const S = PX.state; if (!S) return;
  const r = $("pxCanvas").getBoundingClientRect();
  PX.drag = { x: ev.clientX, y: ev.clientY, vs: S.vs, ve: S.ve, lo: S.yLo, hi: S.yHi, axis: ev.clientX - r.left > S.right, yAuto: S.yAuto };
  $("pxCanvas").setPointerCapture(ev.pointerId);
}
function pxUp(ev) { PX.drag = null; try { $("pxCanvas").releasePointerCapture(ev.pointerId); } catch (e) { } }
function pxMove(ev) {
  const S = PX.state; if (!S) return;
  const r = $("pxCanvas").getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
  const D = PX.drag;
  if (D) {
    const dx = ev.clientX - D.x, dy = ev.clientY - D.y;
    if (D.axis) {   // drag up = stretch (fewer points per pixel), down = squeeze
      const f = Math.exp(dy / 200), mid = (D.lo + D.hi) / 2, half = (D.hi - D.lo) / 2 * f;
      S.yAuto = false; S.yLo = mid - half; S.yHi = mid + half;
    } else {
      const n = D.ve - D.vs, shift = Math.round(-dx / (S.plotW / n));
      let vs = Math.max(S.a, Math.min(S.b - n, D.vs + shift)); S.vs = vs; S.ve = vs + n;
      if (!D.yAuto) { const per = (D.hi - D.lo) / S.hp; S.yLo = D.lo + dy * per; S.yHi = D.hi + dy * per; }
    }
    hideTip(); pxDraw(); return;
  }
  $("pxCanvas").style.cursor = mx > S.right ? "ns-resize" : "crosshair";
  const j = Math.floor((mx - S.m.l) / S.cw);
  PX.my = my;
  if (j < 0 || j >= S.g || mx > S.right || my > S.mTop + S.hm) { if (PX.hover !== -1) { PX.hover = -1; pxDraw(); } hideTip(); return; }
  PX.hover = j; pxDraw();
  const d = S.d, G = S.G, f = v => v.toFixed(d.dec);
  const mark = (S.marks || []).find(q => Math.abs(q.x - mx) <= 7 && Math.abs(q.y - my) <= 8);
  if (mark) {
    const t = mark.tr.t;
    tip.replaceChildren(...tipLines(`Trade ${t[C.id]} · ${t[C.dir] > 0 ? "long" : "short"} · ${t[C.type]}`, [
      ["entry " + t[C.entry].slice(0, 16), f(mark.tr.pe)], ["exit " + t[C.exit].slice(0, 16), f(mark.tr.px)],
      ["points per contract", fmt(t[C.pts])], ["contracts", String(t[C.qty] ?? "—")], ["net after commission", insMoney(mark.tr.net)]],
      t[C.reason] ? "exit: " + t[C.reason] : ""));
  } else {
    const head = S.k > 1 ? `${pxTime(G.ta[j])} to ${pxTime(G.tb[j])}` : `bar closing ${pxTime(G.tb[j])}`;
    tip.replaceChildren(...tipLines(head, [["open", f(G.o[j])], ["high", f(G.h[j])], ["low", f(G.l[j])], ["close", f(G.c[j])],
      ["MACD", G.m[j].toPrecision(4)], ["signal", G.s[j].toPrecision(4)], ["histogram", G.d[j].toPrecision(4)]]));
  }
  showTip(ev);
}
// ---- Moves after MACD crosses, by year (table under the price chart) ----------------------------------
const PX_PV = { MES: 5, MNQ: 2, M2K: 5, MYM: 0.5, MGC: 10, SIL: 1000, MCL: 100, MBT: 0.1, M6E: 12500 };   // $ per point per contract
function cxMoves(d, dir, against) {   // every cross of one side: year, move (points), % of price, ATR, bars, best open
  const out = [], Hs = d.D;
  for (let i = 40; i < d.n - 1; i++) {
    if (!(dir * Hs[i] > 0 && dir * Hs[i - 1] <= 0)) continue;
    let j = i + 1, run = 0, best = -Infinity;
    for (; j < d.n; j++) {
      best = Math.max(best, dir > 0 ? d.H[j] - d.C[i] : d.C[i] - d.L[j]);
      run = dir * (Hs[j] - Hs[j - 1]) < 0 ? run + 1 : 0;
      if (run >= against) break;
    }
    if (j >= d.n) break;
    const mv = dir * (d.C[j] - d.C[i]);
    out.push({ y: new Date(d.T[i]).getUTCFullYear(), pts: mv, pct: mv / d.C[i] * 100, atr: d.A[i] > 0 ? mv / d.A[i] : null, a: d.A[i], bars: j - i, best });
  }
  return out;
}
function cxRender(sym, d) {
  const top = Math.min(100, Math.max(1, +$("cxTop").value || 20)), dir = +$("cxSide").value, against = Math.max(1, Math.round(+$("cxBars").value || 2));
  const qty = Math.max(1, Math.round(+$("cxQty").value || 1)), pv = PX_PV[sym];
  const moves = cxMoves(d, dir, against), side = dir > 0 ? "long" : "short";
  $("cxTitle").textContent = `${sym}: moves after ${side} MACD crosses, by year · top ${top} % · end after ${against} bar${against > 1 ? "s" : ""} against`;
  const tb = $("cxTable"); tb.replaceChildren();
  const h1 = el("tr"); h1.append(el("th"), el("th", { class: "grp first", colspan: 3 }, "All crosses"), el("th", { class: "grp first", colspan: pv ? 12 : 8 }, `Top ${top} % of crosses`));
  const h2 = el("tr");
  const heads = [["Year", ""], ["Crosses", "num first"], ["Avg move (pts)", "num"], ["Right way", "num"], ["Crosses", "num first"], ["Avg move (pts)", "num"]];
  if (pv) heads.push(["$ per contract", "num"], [`$ for ${qty}`, "num"]);
  heads.push([`Cut-off: top ${top} % moved at least (pts)`, "num"]);
  if (pv) heads.push(["Cut-off $ per contract", "num"], [`Cut-off $ for ${qty}`, "num"]);
  heads.push(["% of price", "num"], ["In ATR", "num"], ["Bars held", "num"], ["Best open (pts)", "num"], ["Best open (ATR)", "num"]);
  // bottom X %: the worst crosses of the year, and how the two ends compare
  h1.append(el("th", { class: "grp first", colspan: pv ? 7 : 5 }, `Bottom ${top} % of crosses`), el("th", { class: "grp first", colspan: 3 }, `Top ${top} % vs bottom ${top} %`));
  heads.push(["Crosses", "num first"], ["Avg move (pts)", "num"]);
  if (pv) heads.push(["$ per contract", "num"], [`$ for ${qty}`, "num"]);
  heads.push([`Cut-off: bottom ${top} % moved at most (pts)`, "num"], ["In ATR", "num"], ["Bars held", "num"]);
  heads.push(["Avg size, top ÷ bottom", "num first"], [pv ? `Top + bottom together, $ for ${qty}` : "Top + bottom together (pts)", "num"],
             [pv ? `Middle ${Math.max(0, 100 - 2 * top)} % together, $ for ${qty}` : `Middle ${Math.max(0, 100 - 2 * top)} % together (pts)`, "num"]);
  for (const [t, c] of heads) h2.append(el("th", { class: c }, t));
  tb.append(el("thead")); tb.tHead.append(h1, h2);
  tb.classList.add("cond");
  const body = el("tbody"); tb.append(body);
  const mean = (a, f) => { const v = a.map(f).filter(x => x != null && isFinite(x)); return v.length ? v.reduce((p, q) => p + q, 0) / v.length : null; };
  const f2 = v => v == null ? "—" : v.toFixed(d.dec > 2 ? d.dec : 2);
  const usd = v => v == null ? "—" : (v < 0 ? "−$" : "$") + Math.abs(Math.round(v)).toLocaleString("en-US");
  const years = [...new Set(moves.map(m => m.y))].sort();
  const rowFor = (label, list, bold) => {
    const sorted = [...list].sort((p, q) => q.pts - p.pts), k = Math.max(1, Math.round(sorted.length * top / 100)), best = sorted.slice(0, k);
    const tr = el("tr"); if (bold) tr.style.fontWeight = "600";
    const cell = (t, c) => tr.append(el("td", { class: c }, t));
    const avgAll = mean(list, m => m.pts), avgTop = mean(best, m => m.pts);
    cell(label, ""); cell(String(list.length), "num first");
    const a = el("td", { class: "num " + (avgAll >= 0 ? "ins-pos" : "ins-neg") }, f2(avgAll)); tr.append(a);
    cell((list.filter(m => m.pts > 0).length / list.length * 100).toFixed(0) + " %", "num");
    cell(String(best.length), "num first"); cell(f2(avgTop), "num");
    if (pv) { cell(usd(avgTop * pv), "num"); cell(usd(avgTop * pv * qty), "num"); }
    const cut = best[best.length - 1].pts;
    cell(f2(cut), "num");
    if (pv) { cell(usd(cut * pv), "num"); cell(usd(cut * pv * qty), "num"); }
    cell(mean(best, m => m.pct).toFixed(2) + " %", "num");
    cell(f2(mean(best, m => m.atr)), "num"); cell(mean(best, m => m.bars).toFixed(1), "num");
    cell(f2(mean(best, m => m.best)), "num"); cell(f2(mean(best, m => m.a > 0 ? m.best / m.a : null)), "num");
    // bottom group: the k worst (when top + bottom would overlap, they share crosses)
    const worst = sorted.slice(-k), avgBot = mean(worst, m => m.pts);
    const signed = (t, v, c) => tr.append(el("td", { class: c + (v == null ? "" : v >= 0 ? " ins-pos" : " ins-neg") }, t));
    cell(String(worst.length), "num first"); signed(f2(avgBot), avgBot, "num");
    if (pv) { signed(usd(avgBot * pv), avgBot, "num"); signed(usd(avgBot * pv * qty), avgBot, "num"); }
    cell(f2(worst[0].pts), "num"); cell(f2(mean(worst, m => m.atr)), "num"); cell(mean(worst, m => m.bars).toFixed(1), "num");
    // relation: how much bigger the best moves are than the worst, and what the two ends and the middle add up to
    const sum = a => a.reduce((p, m) => p + m.pts, 0);
    const ends = sum(best) + sum(worst), middle = sorted.length > 2 * k ? sum(sorted.slice(k, sorted.length - k)) : 0;
    cell(avgBot < 0 ? (avgTop / -avgBot).toFixed(2) : "—", "num first");
    signed(pv ? usd(ends * pv * qty) : f2(ends), ends, "num");
    signed(pv ? usd(middle * pv * qty) : f2(middle), middle, "num");
    body.append(tr);
  };
  for (const y of years) rowFor(String(y), moves.filter(m => m.y === y));
  if (years.length > 1) rowFor("All years", moves, true);
  if (!pv) tb.append(el("caption", { style: "caption-side:bottom; text-align:left; color:var(--ink-2); font-size:12px; padding-top:6px" }, `No point value known for ${sym}: dollars left out.`));
}

function pxAutoY() { const S = PX.state; if (!S) return; S.yAuto = true; pxDraw(); }

// ---- tabs and wiring -------------------------------------------------------------------------
const TABS = ["overview", "excursion", "replay", "paths", "conditions", "runs", "montecarlo", "trades", "instruments", "prices"];
let activeTab = TABS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "overview";
function setTab(name) {
  activeTab = name;
  history.replaceState(null, "", "#" + name);
  for (const b of document.querySelectorAll("#tabs button")) b.setAttribute("aria-selected", b.dataset.tab === name ? "true" : "false");
  for (const t of TABS) $("tab-" + t).hidden = t !== name;
  document.querySelector(".filters").hidden = name === "instruments" || name === "prices";   // run and filters do not apply there
  render();
}
function fillSelects() {
  const runSel = $("runSel"), cmpSel = $("cmpSel");
  cmpSel.append(el("option", { value: "" }, "None"));
  for (let i = runs.length - 1; i >= 0; i--) {
    runSel.append(el("option", { value: runs[i].id }, runLabel(runs[i], i)));
    cmpSel.append(el("option", { value: runs[i].id }, runLabel(runs[i], i)));
  }
  runSel.value = runs[runs.length - 1].id;
  cmpSel.value = runs.length > 1 ? runs[runs.length - 2].id : "";
}
function render() {   // only the visible tab is drawn (charts need its width)
  hideTip();
  rpStop();
  const run = runs[runIndex($("runSel").value)];
  const cmpRaw = $("cmpSel").value ? runs[runIndex($("cmpSel").value)] : null;
  const cmp = cmpRaw && cmpRaw !== run ? cmpRaw : null;
  const f = filtered(run);
  if (activeTab === "overview") {
    renderTiles(stats(f), cmp ? stats(filtered(cmp)) : null);
    const series = [{ name: "Selected: " + run.time, color: "--s1", points: equitySeries(f) }];
    if (cmp) series.push({ name: "Comparison: " + cmp.time, color: "--s2", points: equitySeries(filtered(cmp)) });
    renderEquity(series);
    renderDiff(run, cmp);
    renderReasons(f);
    renderSides(run);
  } else if (activeTab === "excursion") renderExcursion(run, cmp);
  else if (activeTab === "replay") renderReplay(run);
  else if (activeTab === "paths") renderPaths(run);
  else if (activeTab === "conditions") renderConditions(run);
  else if (activeTab === "runs") renderRuns(run.id, cmp ? cmp.id : null);
  else if (activeTab === "montecarlo") renderMonteCarlo(run);
  else if (activeTab === "trades") renderTrades(f);
  else if (activeTab === "instruments") renderInstruments();
  else if (activeTab === "prices") renderPrices();
}
$("generated").textContent = `${runs.length} runs · updated ${DATA.generated} · ${runs[runs.length - 1].instrument}`;
fillSelects();
insFillSelects();
$("insForm").addEventListener("submit", e => e.preventDefault());
pxFillControls();
$("pxForm").addEventListener("submit", e => { e.preventDefault(); renderPrices(); });
$("pxSym").addEventListener("change", () => { pxKeepRange(); renderPrices(); });
$("pxTrades").addEventListener("change", renderPrices);
$("pxPrev").addEventListener("click", () => pxShift(-1));
$("pxNext").addEventListener("click", () => pxShift(1));
$("pxAutoY").addEventListener("click", pxAutoY);
$("cxForm").addEventListener("submit", e => { e.preventDefault(); const s = $("pxSym").value; if (PX.cache[s]) cxRender(s, PX.cache[s]); });
for (const id of ["cxSide"]) $(id).addEventListener("change", () => { const s = $("pxSym").value; if (PX.cache[s]) cxRender(s, PX.cache[s]); });
const pxc = $("pxCanvas");
pxc.addEventListener("pointermove", pxMove);
pxc.addEventListener("pointerdown", pxDown);
pxc.addEventListener("pointerup", pxUp);
pxc.addEventListener("pointercancel", pxUp);
pxc.addEventListener("wheel", pxWheel, { passive: false });
pxc.addEventListener("dblclick", ev => { const S = PX.state; if (S && ev.clientX - pxc.getBoundingClientRect().left > S.right) pxAutoY(); });
pxc.addEventListener("pointerleave", () => { if (PX.drag) return; hideTip(); if (PX.hover !== -1) { PX.hover = -1; pxDraw(); } });
for (const type of [...new Set(runs.flatMap(r => r.trades.map(t => t[C.type])))].sort())
  $("typeSel").append(el("option", {}, type));
for (const b of document.querySelectorAll("#tabs button")) b.addEventListener("click", () => setTab(b.dataset.tab));
$("tabs").addEventListener("keydown", e => {   // arrow keys move between tabs
  if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
  const i = (TABS.indexOf(activeTab) + (e.key === "ArrowRight" ? 1 : -1) + TABS.length) % TABS.length;
  setTab(TABS[i]); document.querySelector(`#tabs button[data-tab="${TABS[i]}"]`).focus();
});
for (const id of ["runSel", "cmpSel", "typeSel", "sideSel"]) $(id).addEventListener("change", render);
$("pathsForm").addEventListener("submit", e => { e.preventDefault(); render(); });
const SPLITS = ["pathSplit", "excSplit", "condSplit"];   // one setting, shown on three tabs
for (const a of SPLITS)
  $(a).addEventListener("change", () => { for (const b of SPLITS) $(b).checked = $(a).checked; render(); });
$("condForm").addEventListener("submit", e => e.preventDefault());
$("excForm").addEventListener("submit", e => { e.preventDefault(); render(); });
$("excUnits").addEventListener("change", render);
$("rpForm").addEventListener("submit", e => { e.preventDefault(); render(); });
for (const id of ["rpMode", "rpUnits", "rpWindow", "rpMinutes"]) $(id).addEventListener("change", render);
$("rpPlay").addEventListener("click", rpToggle);
$("rpSlider").addEventListener("input", () => { rpStop(); rpSeek(+$("rpSlider").value); });
$("mcForm").addEventListener("submit", e => { e.preventDefault(); render(); });
let resizeTimer; addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(render, 150); });
setTab(activeTab);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
