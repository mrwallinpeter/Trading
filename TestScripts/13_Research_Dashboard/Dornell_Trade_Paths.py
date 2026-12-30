"""
Dornell Momentum trade paths: how every trade developed, minute by minute.

Reads a research export written by DornellMomentumStrategy
(Strategies/DornellMomentumStrategy.cs, setting "10 - Research export"):
    Trades.csv       one row per closed trade
    TradePaths.csv   one row per 1-minute bar close while in a trade
    Parameters.csv   the strategy settings used

Draws longs (left) and shorts (right) side by side on the same scales. One line
per trade: open profit/loss in points (from the 1-minute closes) against
minutes since entry, ending at the actual exit fill. Winners are green,
losers red. The thick lines are the medians of the winners and losers that are
still open at each minute. Dashed lines mark the stop, target 1, target 2 and
the time-exit checkpoint from the run's settings. The lower panel counts how
many winners and losers are still open at each minute.

Usage:
    python Dornell_Trade_Paths.py                  newest run in the default folder
    python Dornell_Trade_Paths.py <run folder>
    python Dornell_Trade_Paths.py --type Area      only area entries (or Cross)
    python Dornell_Trade_Paths.py --max-minutes 120 --show
    python Dornell_Trade_Paths.py <run folder> --open   (what the strategy runs after a backtest)

The PNG is saved in the run folder as trade_paths[_<type>].png.
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

RESEARCH_DIR = Path(r"C:\Users\mrwal\Dropbox\Trading\NinjaTrader\ResearchStatistics")

WIN_COLOUR = "#2e7d32"
LOSS_COLOUR = "#c62828"


def newest_run(root: Path) -> Path:
    runs = [p.parent for p in root.glob("*/TradePaths.csv")]
    if not runs:
        sys.exit(f"No strategy export (TradePaths.csv) found under {root}")
    # By the export file's time: saving a PNG into a run folder changes the folder's time.
    return max(runs, key=lambda p: (p / "Trades.csv").stat().st_mtime)


def read_parameters(run: Path) -> dict:
    file = run / "Parameters.csv"
    if not file.exists():
        return {}
    df = pd.read_csv(file, dtype=str, keep_default_na=False)
    return dict(zip(df["parameter"], df["value"]))


def param_on(params: dict, name: str) -> bool:
    return params.get(name, "False").lower() == "true"


def param_float(params: dict, name: str):
    try:
        return float(params[name])
    except (KeyError, ValueError):
        return None


def build_paths(trades: pd.DataFrame, paths: pd.DataFrame) -> dict:
    """trade_id -> (minutes array, points array), from entry (0, 0) to the exit fill."""
    out = {}
    grouped = dict(tuple(paths.groupby("trade_id")))
    for t in trades.itertuples():
        rows = grouped.get(t.trade_id)
        if rows is None:
            minutes, points = np.array([]), np.array([])
        else:
            rows = rows.sort_values("bar")
            minutes = rows["bar"].to_numpy(dtype=float)       # bar k closes k minutes after entry
            points = rows["close_points"].to_numpy(dtype=float)
        exit_minute = max(float(t.minutes), minutes[-1] if len(minutes) else 0.0)
        out[t.trade_id] = (
            np.concatenate([[0.0], minutes, [exit_minute]]),
            np.concatenate([[0.0], points, [float(t.points)]]),
        )
    return out


def median_path(path_list, max_minute: int):
    """Median open P&L at each whole minute over the trades still open then."""
    grid = np.arange(0, max_minute + 1)
    values = np.full((len(path_list), len(grid)), np.nan)
    for i, (x, y) in enumerate(path_list):
        last = x[-1]
        inside = grid <= last
        values[i, inside] = np.interp(grid[inside], x, y)
    counts = np.sum(~np.isnan(values), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)    # minutes where no trade is open
        med = np.nanmedian(values, axis=0)
    med[counts < 3] = np.nan            # too few trades left to mean anything
    return grid, med, counts


def draw_side(ax, ax_open, trades, trade_paths, params, max_minute, side):
    """Paths, medians, reference lines and open-trade counts for one direction."""
    ax.axhline(0, color="black", linewidth=0.8)
    add_reference_lines(ax, ax_open, params, max_minute)
    ax.grid(alpha=0.3)
    ax_open.grid(alpha=0.3)
    ax_open.set_xlabel("minutes since entry")
    ax_open.set_xlim(0, max_minute)
    if trades.empty:
        ax.set_title(f"{side}: no trades", fontsize=11)
        return

    winners = trades[trades["points"] > 0]
    losers = trades[trades["points"] <= 0]
    n = len(trades)
    alpha = float(np.clip(25.0 / n, 0.08, 0.6))

    # Losers first so the winners are drawn on top.
    for group, colour in ((losers, LOSS_COLOUR), (winners, WIN_COLOUR)):
        for tid in group["trade_id"]:
            x, y = trade_paths[tid]
            exited = x[-1] <= max_minute
            if not exited:      # cut at the x-axis limit so the y-axis fits the visible part
                keep = x < max_minute
                x, y = np.append(x[keep], max_minute), np.append(y[keep], np.interp(max_minute, x, y))
            ax.plot(x, y, color=colour, alpha=alpha, linewidth=0.9)
            if exited:          # dot = exit fill
                ax.plot(x[-1], y[-1], "o", color=colour, alpha=min(1.0, alpha * 1.5), markersize=2.5)

    for group, colour, label in ((winners, WIN_COLOUR, "winners"), (losers, LOSS_COLOUR, "losers")):
        if group.empty:
            continue
        grid, med, counts = median_path([trade_paths[t] for t in group["trade_id"]], max_minute)
        ax.plot(grid, med, color=colour, linewidth=3, label=f"median of open {label}")
        ax_open.step(grid, counts, where="post", color=colour, linewidth=1.5, label=f"{label} still open")

    avg_win = winners["points"].mean() if not winners.empty else 0.0
    avg_loss = losers["points"].mean() if not losers.empty else 0.0
    ax.set_title(
        f"{side}: {n} trades, {len(winners)} winners ({len(winners) / n:.0%})\n"
        f"avg win {avg_win:+.2f} pts, avg loss {avg_loss:+.2f} pts, total {trades['points'].sum():+.2f} pts",
        fontsize=11,
    )
    ax.legend(loc="upper left", fontsize=9)
    ax_open.legend(loc="upper right", fontsize=9)


def add_reference_lines(ax, ax_open, params, max_minute):
    """Stop, T1, T2 and the time-exit checkpoint from the run's settings."""
    refs = []
    if param_on(params, "EnableStopLoss") and params.get("StopType", "Points") == "Points" and param_float(params, "StopPoints"):
        refs.append((-param_float(params, "StopPoints"), "stop"))
    if param_on(params, "EnableTarget1") and param_float(params, "Target1Points"):
        refs.append((param_float(params, "Target1Points"), "T1"))
    if param_on(params, "EnableTarget2") and param_float(params, "Target2Points"):
        refs.append((param_float(params, "Target2Points"), "T2 (trail starts)"))
    for level, text in refs:
        ax.axhline(level, color="grey", linestyle="--", linewidth=0.8)
        ax.annotate(text, (1.0, level), xycoords=("axes fraction", "data"), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8, color="grey")
    tmin = param_float(params, "TimeExitMinutes")
    if param_on(params, "EnableTimeExit") and tmin and tmin <= max_minute:
        for a in (ax, ax_open):
            a.axvline(tmin, color="grey", linestyle=":", linewidth=1)
        need = param_float(params, "TimeExitMinPoints")
        ax.annotate(f"time exit: best < {need:g} pts" if need is not None else "time exit",
                    (tmin, 1.0), xycoords=("data", "axes fraction"), xytext=(4, -12),
                    textcoords="offset points", fontsize=8, color="grey")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", nargs="?", help="export folder (default: newest under the Research folder)")
    parser.add_argument("--type", help="only this entry type, e.g. Area or Cross")
    parser.add_argument("--max-minutes", type=float, help="cut the x axis here")
    parser.add_argument("--show", action="store_true", help="also open the chart in a window")
    parser.add_argument("--open", action="store_true", help="open the dashboard in the browser (the PNG if the dashboard failed)")
    args = parser.parse_args()

    run = Path(args.run) if args.run else newest_run(RESEARCH_DIR)
    trades = pd.read_csv(run / "Trades.csv")
    paths = pd.read_csv(run / "TradePaths.csv")
    params = read_parameters(run)
    if args.type:
        trades = trades[trades["entry_type"] == args.type]
    if trades.empty:
        sys.exit(f"No closed trades in {run}" + (f" of type {args.type}" if args.type else ""))

    trade_paths = build_paths(trades, paths)
    longest = max(x[-1] for x, _ in trade_paths.values())
    max_minute = int(np.ceil(min(longest, args.max_minutes) if args.max_minutes else longest))

    # Longs on the left, shorts on the right, same scales so they can be compared.
    fig, axes = plt.subplots(
        2, 2, figsize=(18, 8.5), sharex=True, sharey="row", gridspec_kw={"height_ratios": [3.2, 1]}
    )
    for col, (direction, side) in enumerate(((1, "Longs"), (-1, "Shorts"))):
        draw_side(axes[0, col], axes[1, col], trades[trades["direction"] == direction],
                  trade_paths, params, max_minute, side)
    axes[0, 0].set_ylabel("open profit/loss (points, 1m close)")
    axes[1, 0].set_ylabel("trades open")

    n = len(trades)
    kind = f"{args.type} trades" if args.type else "all trades"
    fig.suptitle(f"Dornell Momentum trade paths ({kind}, {params.get('Instrument', '')}): "
                 f"{n} trades, total {trades['points'].sum():+.2f} pts", fontsize=12)

    fig.tight_layout()
    out = run / (f"trade_paths_{args.type}.png" if args.type else "trade_paths.png")
    fig.savefig(out, dpi=130)
    print(f"{n} trades from {run}")
    print(f"Saved {out}")
    # Rebuild the dashboard (Dornell_Dashboard.py, same folder) so it includes this run.
    dashboard = None
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import Dornell_Dashboard
        dashboard = Dornell_Dashboard.build(run.parent)
        print(f"Dashboard {dashboard}")
    except Exception as ex:  # the chart is still saved; the dashboard is optional
        print(f"Dashboard not updated: {ex}")
    if args.open:
        os.startfile(dashboard or out)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
