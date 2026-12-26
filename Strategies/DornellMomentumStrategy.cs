#region Using declarations
using System;
using System.Collections.Generic;
using System.ComponentModel.DataAnnotations;
using System.Globalization;
using System.IO;
using System.Reflection;
using System.Text;
using System.Windows.Media;
using NinjaTrader.Cbi;
using NinjaTrader.Data;
using NinjaTrader.Gui;
using NinjaTrader.Gui.Chart;
using NinjaTrader.Gui.Tools;
using NinjaTrader.NinjaScript;
using NinjaTrader.NinjaScript.Indicators;
using NinjaTrader.NinjaScript.DrawingTools;
#endregion

namespace NinjaTrader.NinjaScript.Strategies
{
    // What the optimizer fitness "Dornell: best within limits" ranks by.
    public enum DornellOptimizeTarget { NetProfit, ProfitFactor }

    // DornellMomentumStrategy, version 2 (rebuilt 2026-12-14). Version 1 is kept in
    // Archive/DornellMomentum_v1_2026-12-14.
    //
    // Momentum (known at each chart-bar close) is measured on the main MACD of the chart bars
    // (lengths in the settings; shown as background shading). The MACDs 20/144/20 and 80/576/80
    // (simulated 1h and 4h) are used only for their histograms in the exit hand-over (07b).
    //   area = sum of MACD histogram / ATR(AreaATRPeriod) x 100 over the chart bars since the
    //          histogram last crossed zero, in % of ATR.
    //   Fade: n bars after the cross a bar counts 0.5^(n / half-life), so early bars count most
    //   (0 = off, all bars count fully).
    //   Deduct (AreaDeduct): a bar whose histogram is smaller than the bar before is subtracted
    //   instead of added.
    //   Momentum starts once the area since the cross reaches the MACD's start area: up after a
    //   cross above zero, down after a cross below. Each cross can start momentum once.
    //   Momentum ends when the histogram is at most EndHist % of its largest bar since the cross
    //   (then not again until the next cross), and always when the histogram crosses zero.
    //   Restart (RestartMode, off by default; main MACD only, once per cross): after a "smaller
    //   histogram" end, the momentum starts again without a new cross when the histogram makes a
    //   new high of at least RestartHistPct % of its largest bar since the cross and is rising
    //   (HistogramNewHigh), or when a fresh area reaches RestartArea (FreshArea): the growth of the
    //   histogram above its lowest bar since the end, with the same fade and deduct as the area.
    //   The restarted momentum ends at EndHist % of its own largest bar; entry name "Restart".
    //   The indicator DornellPPOMACD shows the main MACD's signal with AreaInATR on and its other
    //   end rules off (EndStopATR 0, EndStopNATR 0, EndBelow 0); keep the rules identical.
    //
    // Entries (one position at a time; the order goes to the 1m series and fills at the next 1m
    // bar open):
    //   Area entry (main MACD): once per momentum, in its direction, on the first chart-bar close
    //     from its start on which the strategy is flat. A start area of 0 starts the momentum
    //     on the zero-cross bar itself. Start window (AreaStartMaxBars, 0 = off): the start area
    //     must be reached within that many chart bars of the cross (1 = on the cross bar),
    //     otherwise that stretch has no momentum (label
    //     "area x/start in n bars"). Minimum entry area (AreaEntryMinArea,
    //     0 = off): when the area on that bar is below it, that momentum is skipped (label
    //     "area x<min"), so only momentum that passes the start with a strong bar is traded.
    //   Pullback entry (all entries; EntryPullbackATR 0 = at market): instead of a market order, a
    //     limit order EntryPullbackATR x ATR(14) of the chart bars below (long) / above (short) the
    //     close of the bar that triggered the entry, valid for EntryPullbackBars chart bars. Not
    //     filled by then: cancelled, no trade (label "no pullback").
    //   Long and short trades can each be switched off.
    //   Entry hours (all entries; EntryFrom = EntryTo = always): entries only when decided on a chart
    //     bar closing from EntryFrom up to (not including) EntryTo, chart time, HHMM; may span
    //     midnight (e.g. 2200 to 0100). Open trades are not affected.
    //   No-entry window (all entries; NoEntryFrom = NoEntryTo = off): no entry decided on a chart bar
    //     closing from NoEntryFrom up to (not including) NoEntryTo, New York time, HHMM, so US data
    //     times (e.g. 1000 to 1030) stay right when the US and Europe change clocks on different
    //     dates. Open trades and pullback orders already working are not affected.
    //   SMA filter (all entries): long only when the 15m SMA is above the 1h SMA and/or the 4h SMA,
    //     short only when it is below. With SMA15mSlopeBars > 0 the 15m-above-1h condition also
    //     needs the 15m SMA higher (long) / lower (short) than SMA15mSlopeBars 15m bars ago. The
    //     "1h SMA rising" alternative compares with SMA1hRisingBars 1h bars ago; the "4h SMA rising"
    //     alternative (AreaSMA4hRising) with SMA4hRisingBars 4h bars ago. Either one allows the entry.
    //   SMA duration filter (all entries; 1h and 4h each 0 = off): no long when the 15m SMA has been
    //     below the 1h (4h) SMA for more than SMA1hMaxBars (SMA4hMaxBars) 15m bars in a row; no
    //     short when it has been above for that long. A short dip to the wrong side is allowed.
    //   NATR filters 1 and 2: no entry when NATR = ATR / close x 100 (% of price) of the chart
    //     bars, each filter with its own ATR length, is below its minimum or above its maximum
    //     (0 = off). Filter 2 can look back: it checks ATRFilter2Windows windows, the first at the
    //     last closed chart bar and each next one ATRFilter2Interval bars further back (4 windows,
    //     interval 2 = 0, 2, 4 and 6 bars back). Every window must pass.
    //   Volume start (VolumeStart on) replaces the main MACD's start area: its momentum starts on
    //     the first chart bar after the zero cross (within the start window) on which the volume
    //     passes, whatever the area. Volume passes = the median filter OR the absolute filter, both
    //     on the short volume SMA (average volume of the last VolShortBars chart bars). Median
    //     filter (VolMedianOn): the SMA is at least VolMinPct % and (VolMaxPct > 0) at most
    //     VolMaxPct % above the median volume of the entry-hours bars of the previous VolMedianDays
    //     days (chart dates). Absolute filter (VolAbsMin > 0): the SMA is at least VolAbsMin
    //     contracts. Without volume there is no momentum and no entry.
    //   ROC start (RocStart, off by default) for the main MACD: after its histogram crosses zero, on
    //     each close of a RocMinutes-minute candle up to RocMaxCandles candles after the cross bar,
    //     for each length k from RocCandlesFrom to RocCandlesTo candles:
    //     ROC(k) = (close - close k candles ago) / close k candles ago x 100, normalized by
    //     NATR = ATR(RocNATRPeriod) of the chart bars / close x 100 (last closed chart bar) and
    //     divided by k (per candle). When ROC(k) / NATR / k in the histogram's direction is at least
    //     RocMin for any k, the momentum starts
    //     on that candle and the entry is decided at its close (same filters, pullback and exits;
    //     entry name "Roc"). "Or area": the area start stays as well, whichever comes first.
    //     "Instead of area": the area no longer starts the main MACD's momentum.
    //   A filtered entry is skipped for that momentum, not delayed.
    //   Chart labels ("Show rejected entries"): a rejected entry is labelled with the filter that
    //   stopped it. Each stretch between two zero crosses of a MACD whose entry is on (and whose
    //   direction is on) that had no entry and no rejection gets a label at its last bar:
    //   "area 22/30" (the area peaked at 22, below the start area 30) or "in trade".
    // Exits (market exits, filled at the next 1m open; the first one due is taken):
    //   time exit       (TimeExitMinutes, 0 = off) once TimeExitMinutes have passed since the
    //                   entry fill, if the best move since entry (1m highs/lows) has not reached
    //                   TimeExitMinNATR % of the entry price (0 = exit regardless); checked on 1m
    //                   bar closes. A trade that reached it is not time-exited;
    //   histogram exit  (EnableHistExit, HistExitPct; 0 = off) at a chart-bar close, when the histogram of the
    //                   trade's MACD, on the trade's side of zero, is at most HistExitPct % of its
    //                   largest bar since the real zero cross, or has crossed zero against the
    //                   trade (only after it has been on the trade's side during the trade);
    //   MACD slope exit (EnableSlopeExit, off by default) at a chart-bar close, when the slope of
    //                   the trade's MACD line, in the trade's direction, is below SlopeExitValue:
    //                   (MACD now - MACD SlopeExitBars bars ago) / SlopeExitBars, in % of the area
    //                   ATR (AreaATRPeriod), the unit of the area and histogram; 0 = the MACD line
    //                   has stopped rising (long) / falling (short);
    //   hand-over to higher timeframes (07b, off by default; meant for a 15m chart): when the
    //                   histogram or slope exit of the trade's MACD is due, the trade is kept if
    //                   the next enabled higher timeframe passes HandoverCondition (its histogram
    //                   still increasing, or above HandoverPeakPct % of its peak since the cross,
    //                   or its MACD line still rising; in the trade's direction, against one bar
    //                   of that timeframe ago) and, with HandoverSMAStacked, the SMAs are stacked
    //                   in the trade's direction (long: 15m SMA above 1h SMA above 4h SMA). From
    //                   then on only that timeframe's histogram exit counts; when it is due, the
    //                   next timeframe is asked the same way; the last one exits. The higher
    //                   timeframes are simulated on the chart bars: 1h = MACD 20/144/20, 4h =
    //                   80/576/80 (4 and 16 chart bars per bar). Exit names: HistExit1h, HistExit4h.
    //                   Hand-over stop (per timeframe, 0 = keep the current stop): at the hand-over
    //                   the stop moves to the chart-bar close - k x ATR(HandoverStopATRPeriod) of
    //                   the real 1h / 4h series, tighter or wider (HandoverStopNeverWiden:
    //                   only tighter); with HandoverStopTrailing it then follows the highest
    //                   (long) / lowest (short) chart-bar close since the hand-over, only forward;
    //   partial sales 1 and 2   sell Partial1Percent / Partial2Percent of the contracts with a
    //                   limit order Partial1NATR / Partial2NATR % of the entry price in profit
    //                   (0 % = off; e.g. 0.17 = 12 points at 7050), the price rounded to the
    //                   tick and the quantity to whole contracts (a half rounds down), placed
    //                   when the entry has filled;
    //                   the other exits close what is left;
    //   stop loss       (StopNATR, 0 = off) a stop order on the 1m series StopNATR % of the entry
    //                   price against the trade (e.g. 0.3 = 21 points at 7050), placed on the
    //                   entry fill; after a partial sale it covers only the contracts left; it
    //                   is cancelled when another exit closes the trade;
    //   session close.
    //
    // Research export (optional, off by default): writes a folder per run with
    //   Trades.csv      one row per closed trade (entry, exit, points, MFE/MAE, exit reason) and
    //                   the market conditions when the entry was decided;
    //   TradePaths.csv  one row per 1m bar while in a trade (open P&L, excursions);
    //   Parameters.csv  the settings used.
    // Dropbox/Trading/NinjaTrader/Testscripts/Dornell_Trade_Paths.py plots the paths; with
    // "Make trade-path chart when done" on, the strategy runs it on its own export when the
    // backtest ends (State.Terminated), which also rebuilds the dashboard.
    // When the exit of one level may hand the trade over to the next higher timeframe.
    public enum DornellHandover
    {
        HistogramRising,        // its histogram is higher (in the trade's direction) than one bar of it ago
        HistogramAbovePeak,     // its histogram is on the trade's side and above HandoverPeakPct % of its peak since the cross
        MacdLineRising          // its MACD line is higher (in the trade's direction) than one bar of it ago
    }

    // ROC start of the main MACD's momentum.
    public enum DornellRocStart { Off, OrArea, InsteadOfArea }

    // Restart of the main MACD's momentum after a "smaller histogram" end, without a new cross.
    public enum DornellRestart { Off, HistogramNewHigh, FreshArea }

    public class DornellMomentumStrategy : Strategy
    {
        private const int MinuteSeries = 4;         // BarsArray[4]: orders and the time exit
        private const int ResearchATRPeriod = 14;   // ATR of the research export (atr_entry etc.)
        private const int RocSeries = 5;            // BarsArray[5]: ROC candles (only when the ROC start is on)

        private ATR areaAtr;                // ATR the area is measured in
        private ATR natr1Atr, natr2Atr;     // ATRs of the two NATR filters, each with its own length
        private ATR atr;                    // research export only
        private SMA atrAverage;             // 100-bar average of that ATR, research export only
        private SMA[] tfSma;                // chart bars, 15m, 1h, 4h
        private MacdArea areaMain;          // main MACD
        private bool valid;
        private Brush upShade, downShade;

        // The trade (reset when the position goes flat).
        private int tradeNumber;
        private string activeSignal;        // unique entry name per trade
        private string activeEntry;         // entry type: Area or Roc
        private MacdArea activeMacd;        // the MACD of the trade's entry
        private int tradeDir;               // +1 long, -1 short
        private bool entryPending, exitPending;
        private Order entryOrder;           // the working entry order (limit order of a pullback entry)
        private int entryDeadline;          // chart bar at whose close an unfilled pullback entry is cancelled
        private string exitDue;             // name of the MACD exit that is due (done on the next 1m bar), or null
        private bool tradeSawSide;          // the trade's MACD histogram has been on the trade's side
        // Exit hand-over: level 0 = the trade's MACD, 1 = 1h, 2 = 4h (simulated on the chart).
        private MacdArea areaH1, areaH4;    // MACD 20/144/20 and 80/576/80, the simulated 1h and 4h, for exits only
        private MacdArea[] levelMacd;       // per level
        private static readonly int[] LevelBars = { 1, 4, 16 };     // chart bars per bar of the level
        private static readonly string[] LevelName = { "", "1h", "4h" };
        private int exitLevel = -1;         // the level whose exits count now; -1 = not set yet
        private bool levelSawSide;          // that level's histogram has been on the trade's side
        private ATR[] stopAtr;              // per level: ATR(HandoverStopATRPeriod) of the real series, for the hand-over stop
        private double trailRef = double.NaN;   // best chart-bar close since the hand-over (trailing hand-over stop)
        // 15m bars in a row the 15m SMA has been below / above the 1h and 4h SMA (SMA duration filter).
        private int below1h, above1h, below4h, above4h;
        private Order[] partialOrders;      // working limit orders of the two partial sales, null when none
        private Order stopOrder;            // the working stop loss order, null when none
        private double currentStop = double.NaN;   // its price (StopNATR), NaN when none
        private int[] partialQuantity;      // contracts of each partial sale, 0 = none
        private DateTime entryTime = DateTime.MinValue;
        private double entryPrice = double.NaN, bestPrice = double.NaN;   // bestPrice: best 1m high (long) / low (short) since entry

        // Research export (null when off). Path rows are written on each 1m close in a trade.
        private StreamWriter exportPaths, exportTrades;
        private string exportRunFolder;     // this run's export folder (for the Python chart)
        private int exportTradeCount, exportBars;
        private double exportEntryQty, exportEntryValue, exportExitQty, exportExitValue;
        private double exportMfe, exportMae;
        private double exportEntryAtr = double.NaN;
        private DateTime exportExitTime;
        private string exportExitName;
        // Market conditions when the entry was decided (known at that moment; exported per trade).
        private double ctxArea, ctxCrossAge, ctxSmaDistAtr, ctxAtrRatio, ctxSlope, ctxNatr1, ctxNatr2;
        private bool ctxStack;
        private int ctxAgainst1h = -1, ctxAgainst4h = -1;
        // Higher-timeframe structure at entry, in ATR and signed so + = in the trade's favour.
        private double ctx15v1h, ctx15v4h, ctxClose1h, ctxClose4h, ctxSlope1h, ctxSlope4h, ctxRange1d;
        // Volume at entry: the entry bar's volume, the short volume SMA, and that SMA / the median.
        private double ctxVolume, ctxVolShort, ctxVolRatio;
        // Volume start: today's entry-hours bar volumes, those of the previous days, and the median
        // of the previous VolMedianDays days (fixed for the day).
        private Queue<List<double>> volDays;
        private List<double> volToday;
        private DateTime volDate;
        private double volMedian;
        // ROC start: ATR for its NATR, the close time of the main MACD's last cross bar, ROC candles
        // closed since then, and the id of the momentum the ROC started (-1 = none).
        private ATR rocAtr;
        private DateTime rocCrossTime;
        private int rocCandleCount, rocStartedId;
        // Restart (main MACD): restarts since the cross, whether the current momentum is a restart
        // (its own peak), the lowest histogram since the end, the fresh area, its bar count, the
        // previous bar's histogram and the id of the restarted momentum.
        private int restartCount, restartAge, restartId = -1;
        private bool restartWave;
        private double restartPeak, restartTrough, restartArea, restartPrevHist;
        // Add at the 1h hand-over: its entry name, orders, contracts filled / closed of the add and
        // of the first entry, and the add's stop price (never looser than the trade's stop).
        private string addSignal;
        private Order addOrder, addStopOrder;
        private bool addDone;
        private int addFilled, addExited, mainFilled, mainExited;
        private double addStop = double.NaN;
        // Written to Parameters.csv so the dashboard shows when trading logic changed between
        // runs. Change it whenever entries, exits or the momentum signal change.
        private const string CodeVersion = "2026-12-26 v2 handover, no-entry window, volume start, SMA slope over n bars, ROC start, restart, add at 1h hand-over";
        private static readonly TimeZoneInfo NewYorkZone = TimeZoneInfo.FindSystemTimeZoneById("Eastern Standard Time");

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Name = "DornellMomentumStrategy";
                Description = "Trades momentum from the area between the MACD and its signal line, in % of ATR.";
                Calculate = Calculate.OnBarClose;
                EntriesPerDirection = 1;
                EntryHandling = EntryHandling.AllEntries;
                IsExitOnSessionCloseStrategy = true;
                ExitOnSessionCloseSeconds = 30;
                BarsRequiredToTrade = 0;
                MaximumBarsLookBack = MaximumBarsLookBack.Infinite;

                MACDFast = 5; MACDSlow = 36; MACDSmooth = 5;
                AreaATRPeriod = 920;        // two trading weeks of 15m bars
                AreaStart = 30; AreaHalfLife = 4;
                AreaDeduct = true;
                AreaStartMaxBars = 0;
                EndHist = 10;

                Contracts = 1;
                EnableLongs = EnableShorts = true;
                EnableAreaEntries = true;
                EntryPullbackATR = 0; EntryPullbackBars = 2;

                ATRFilterPeriod = 10; MinNATR = MaxNATR = 0;
                ATRFilter2Period = 4; MinNATR2 = MaxNATR2 = 0;
                ATRFilter2Windows = 1; ATRFilter2Interval = 1;
                AreaSMA1h = AreaSMA4h = AreaSMA1hRising = AreaSMA4hRising = false;
                SMA1hMaxBars = SMA4hMaxBars = 0;
                SMA15mSlopeBars = 0; SMA1hRisingBars = SMA4hRisingBars = 1;
                AreaEntryMinArea = 0; EntryFrom = EntryTo = 0; NoEntryFrom = NoEntryTo = 0;
                VolumeStart = false; VolShortBars = 3; VolMedianOn = true; VolMedianDays = 20; VolMinPct = 20; VolMaxPct = 0; VolAbsMin = 0;
                RestartMode = DornellRestart.Off; RestartHistPct = 100; RestartArea = 40;
                RocStart = DornellRocStart.Off; RocMinutes = 3; RocCandlesFrom = 3; RocCandlesTo = 3; RocNATRPeriod = 14; RocMin = 0.67; RocMaxCandles = 50;
                TimeExitMinutes = 90;
                TimeExitMinNATR = 0.1;
                EnableHistExit = true;
                HistExitPct = 0;
                EnableSlopeExit = false;
                SlopeExitValue = 0;
                SlopeExitBars = 1;
                Htf1hOn = Htf4hOn = false;
                HandoverSMAStacked = true;
                HandoverCondition = DornellHandover.HistogramRising;
                HandoverPeakPct = 50;
                Htf1hStopATR = Htf4hStopATR = 0;
                HandoverStopATRPeriod = 14;
                HandoverStopTrailing = HandoverStopNeverWiden = false;
                Htf1hHistExitPct = Htf4hHistExitPct = 20;
                Partial1Percent = Partial2Percent = 0;
                Partial1NATR = 0.17; Partial2NATR = 0.34;
                StopNATR = 0;
                AddOnHandover = false; AddContracts = 6;

                ShowSMAChart = ShowSMA15m = ShowSMA1h = ShowSMA4h = true;
                SMAChartPeriod = SMA15mPeriod = SMA1hPeriod = SMA4hPeriod = 20;
                ShowShading = true;
                ShadingOpacity = 15;
                ShowLabels = true;
                ShowRejected = true;
                ShowInfo = true;

                EnableExport = false;
                ExportFolder = string.Empty;
                RunPythonChart = true;
                PythonExe = @"C:\Users\mrwal\AppData\Local\Python\bin\python.exe";
                PythonScript = @"C:\Users\mrwal\Dropbox\Trading\NinjaTrader\Testscripts\Dornell_Trade_Paths.py";
                PythonArgs = "--max-minutes 180";
                SlopeBars = 5;

                OptTarget = DornellOptimizeTarget.NetProfit;
                OptMinR2 = 0.8;
                OptMaxProbability = 5;
                OptMinTrades = 50;

                // Multi-timeframe SMAs; the 15m/1h/4h values are used by the SMA filter.
                AddPlot(new Stroke(Brushes.DodgerBlue, 1), PlotStyle.Line, "SMA chart");
                AddPlot(new Stroke(Brushes.Orange, 2), PlotStyle.Line, "SMA 15m");
                AddPlot(new Stroke(Brushes.DarkViolet, 2), PlotStyle.Line, "SMA 1h");
                AddPlot(new Stroke(Brushes.Black, 2), PlotStyle.Line, "SMA 4h");
            }
            else if (State == State.Configure)
            {
                AddDataSeries(BarsPeriodType.Minute, 15);   // BarsArray[1]
                AddDataSeries(BarsPeriodType.Minute, 60);   // BarsArray[2]
                AddDataSeries(BarsPeriodType.Minute, 240);  // BarsArray[3]
                AddDataSeries(BarsPeriodType.Minute, 1);    // BarsArray[4]: orders and the time exit
                // The add at the 1h hand-over is a second entry of the same trade.
                if (AddOnHandover && AddContracts > 0 && EntriesPerDirection < 2) EntriesPerDirection = 2;
                if (RocStart != DornellRocStart.Off)
                    AddDataSeries(BarsPeriodType.Minute, RocMinutes);   // BarsArray[5]: ROC candles
            }
            else if (State == State.DataLoaded)
            {
                valid = true;
                if (MACDFast >= MACDSlow)
                { Print(Name + ": MACD fast period must be shorter than slow. Strategy inactive."); valid = false; }
                if (MaxNATR > 0 && MaxNATR < MinNATR)
                { Print(Name + ": NATR filter 1 maximum must not be lower than its minimum. Strategy inactive."); valid = false; }
                if (MaxNATR2 > 0 && MaxNATR2 < MinNATR2)
                { Print(Name + ": NATR filter 2 maximum must not be lower than its minimum. Strategy inactive."); valid = false; }
                // Indicators keep only their last 256 values.
                if ((ATRFilter2Windows - 1) * ATRFilter2Interval > 250)
                { Print(Name + ": NATR filter 2 must not look back more than 250 bars. Strategy inactive."); valid = false; }
                if (VolumeStart && !VolMedianOn && VolAbsMin <= 0)
                { Print(Name + ": volume start is on but the median and absolute filters are both off. Strategy inactive."); valid = false; }
                if (VolMaxPct > 0 && VolMaxPct < VolMinPct)
                { Print(Name + ": volume start: the maximum % must not be lower than the minimum %. Strategy inactive."); valid = false; }
                if (RocStart != DornellRocStart.Off && RocCandlesTo < RocCandlesFrom)
                { Print(Name + ": ROC start: 'over candles to' must not be lower than 'from'. Strategy inactive."); valid = false; }
                if (SlopeExitBars > 250)
                { Print(Name + ": the MACD slope exit must not look back more than 250 chart bars. Strategy inactive."); valid = false; }

                areaAtr = ATR(AreaATRPeriod);
                natr1Atr = ATR(ATRFilterPeriod);
                natr2Atr = ATR(ATRFilter2Period);
                volDays = new Queue<List<double>>();
                volToday = new List<double>();
                volDate = DateTime.MinValue;
                volMedian = double.NaN;
                rocAtr = ATR(RocNATRPeriod);
                rocCrossTime = DateTime.MinValue;
                rocCandleCount = 0;
                rocStartedId = -1;
                restartCount = restartAge = 0;
                restartId = -1;
                restartWave = false;
                restartPeak = restartTrough = restartArea = restartPrevHist = 0;
                atr = ATR(ResearchATRPeriod);
                atrAverage = SMA(atr, 100);
                tfSma = new SMA[] { SMA(BarsArray[0], SMAChartPeriod), SMA(BarsArray[1], SMA15mPeriod),
                    SMA(BarsArray[2], SMA1hPeriod), SMA(BarsArray[3], SMA4hPeriod) };
                areaMain = NewArea("Area", MACDFast, MACDSlow, MACDSmooth, AreaStart, AreaHalfLife);
                areaH1 = NewArea("1h", 20, 144, 20, 0, 0);
                areaH4 = NewArea("Area576", 80, 576, 80, 0, 0);
                levelMacd = new[] { areaMain, areaH1, areaH4 };
                stopAtr = new[] { null, ATR(BarsArray[2], HandoverStopATRPeriod), ATR(BarsArray[3], HandoverStopATRPeriod) };
                tradeNumber = 0;
                below1h = above1h = below4h = above4h = 0;
                activeSignal = activeEntry = null;
                activeMacd = null;
                tradeDir = 0;
                entryPending = false;
                partialOrders = new Order[2];
                int partial1 = PartialContracts(Partial1Percent);
                partialQuantity = new[] { partial1, Math.Min(PartialContracts(Partial2Percent), Contracts - partial1) };
                if ((Partial1Percent > 0 && partialQuantity[0] == 0) || (Partial2Percent > 0 && partialQuantity[1] == 0))
                    Print(Name + ": a partial sale is less than one contract and is skipped. Use more contracts.");
                ResetTrade();
                upShade = MakeShade(Colors.ForestGreen);
                downShade = MakeShade(Colors.Firebrick);

                if (valid && EnableExport) ExportOpen();
            }
            else if (State == State.Terminated)
            {
                ExportClose();
                RunTradeChart();
            }
        }

        private Brush MakeShade(Color c)
        {
            var brush = new SolidColorBrush(Color.FromArgb((byte)Math.Round(255.0 * ShadingOpacity / 100.0), c.R, c.G, c.B));
            brush.Freeze();
            return brush;
        }

        protected override void OnBarUpdate()
        {
            if (!valid) return;
            if (BarsInProgress == MinuteSeries) { ExportPathRow(); ManagePosition(); return; }
            if (BarsInProgress == 1) { CountSMASides(); return; }
            if (BarsInProgress == RocSeries) { CheckRocStart(); return; }
            if (BarsInProgress != 0) return;
            PlotTimeframeSMAs();
            UpdateVolume();
            UpdateArea(areaMain);
            UpdateArea(areaH1);
            if (Htf4hOn) UpdateArea(areaH4);
            UpdateMomentum(areaMain);
            CheckMacdExits();
            TrailHandoverStop();
            CheckPullbackEntry();
            ProcessAreaEntry(areaMain, EnableAreaEntries);

            if (areaMain.State != 0 && ShowShading && ShadingOpacity > 0)
                BackBrush = areaMain.State > 0 ? upShade : downShade;
            if (ShowInfo && ChartControl != null && (State == State.Realtime || CurrentBar >= Count - 2)) DrawInfo();
        }

        // ---- Momentum ---------------------------------------------------------------

        // One MACD: its area since the histogram last crossed zero, and its momentum.
        private class MacdArea
        {
            public MACD Macd;
            public string Name;                 // e.g. "MACD 5/36/5"
            public string Entry;                // its entry name: Area (main MACD)
            public int Warmup;                  // chart bars before the first value
            public double Start;                // area at which momentum starts, % of ATR
            public double HalfLife;             // fade, bars (0 = off)
            public double Area;                 // area since the cross, % of ATR
            public double HistMax;              // the largest histogram bar since the cross
            public double Hist;                 // the last bar's histogram, % of ATR (signed)
            public int CrossAge;                // chart bars since the cross (0 = the cross bar)

            public int State;                   // momentum: +1 up, -1 down, 0 none
            public bool Over;                   // the momentum of the current cross has already ended
            public int Id;                      // number of the momentum
            public int EnteredId = -1;          // one area entry per momentum
            public int Bar = -1;                // chart bar on which the momentum started
            // The stretch since the last zero cross, for the "no entry" label at its end.
            public int StretchDir;              // +1 above zero, -1 below, 0 none yet
            public bool StretchDone;            // an entry was taken or labelled as rejected
            public string StretchSkip;          // why the entry was skipped ("in trade"), or null
            public double StretchArea;          // the largest area in the stretch's direction

            // Adds a bar's histogram to the area, or subtracts it when the histogram shrank
            // (deduct). The area is in the direction of the cross: positive after both up and
            // down crosses.
            public void Update(double hist, bool deduct)
            {
                double size = Math.Abs(hist);
                if (!(Hist * hist > 0))     // crossed: starts again
                {
                    Area = HistMax = size;
                    CrossAge = 0;
                    Over = false;
                }
                else
                {
                    CrossAge++;
                    if (HalfLife > 0) size *= Math.Pow(0.5, CrossAge / HalfLife);
                    bool shrank = Math.Abs(hist) < Math.Abs(Hist);
                    Area += deduct && shrank ? -size : size;
                    HistMax = Math.Max(HistMax, Math.Abs(hist));
                }
                Hist = hist;
            }
        }

        private MacdArea NewArea(string entry, int fast, int slow, int smooth, double start, double halfLife)
        {
            return new MacdArea { Macd = MACD(BarsArray[0], fast, slow, smooth), Entry = entry, Warmup = slow + smooth,
                Start = start, HalfLife = halfLife, Name = string.Format("MACD {0}/{1}/{2}", fast, slow, smooth) };
        }

        private void UpdateArea(MacdArea m)
        {
            double unit = areaAtr[0] / 100;     // 1 % of ATR, in points
            if (CurrentBar < m.Warmup || !(unit > 0) || double.IsInfinity(unit)) return;
            double hist = m.Macd.Diff[0] / unit;
            m.Update(hist, AreaDeduct);
            if (m.CrossAge == 0)    // a new stretch starts: label the one that just ended
            {
                if (m == areaMain) { rocCrossTime = Times[0][0]; rocCandleCount = 0; restartCount = 0; restartWave = false; }
                if (m.StretchDir != 0) LabelStretch(m);
                m.StretchDir = hist > 0 ? 1 : -1;
                m.StretchDone = false;
                m.StretchSkip = null;
                m.StretchArea = 0;
            }
            // Only the area reached within the start window counts for the "no entry" label.
            if (InStartWindow(m.CrossAge + 1))
                m.StretchArea = Math.Max(m.StretchArea, m.Area);
        }

        // Start window: bar number counted from the cross (1 = the cross bar) within
        // AreaStartMaxBars, or always when that is 0.
        private bool InStartWindow(int barNumber) { return AreaStartMaxBars <= 0 || barNumber <= AreaStartMaxBars; }

        // At the end of a stretch without an entry or a rejection label: why there was no entry.
        private void LabelStretch(MacdArea m)
        {
            bool enabled = m == areaMain && EnableAreaEntries;
            if (m.StretchDone || !enabled || !DirectionOn(m.StretchDir)) return;
            DrawRejected(m.Entry, m.StretchDir, m.StretchSkip ?? (m == areaMain && VolumeStart ? "no volume start" : string.Format("area {0:0}/{1:0}", m.StretchArea, m.Start))
                + (m.StretchSkip == null && AreaStartMaxBars > 0 ? " in " + AreaStartMaxBars + " bars" : ""), 1);
        }

        // Momentum ends on the cross to the other side, or when the histogram shrinks to EndHist %
        // of its largest bar since the cross (then not again until the next cross). It starts
        // once the area since the cross reaches the MACD's start area.
        private void UpdateMomentum(MacdArea m)
        {
            bool main = m == areaMain;
            double h = Math.Abs(m.Hist);
            // A restarted momentum ends at EndHist % of its own peak.
            if (main && restartWave) restartPeak = Math.Max(restartPeak, h);
            double peak = main && restartWave ? restartPeak : m.HistMax;
            if (m.State != 0 && m.State * m.Hist < 0) EndMomentum(m, "MACD cross");
            if (m.State != 0 && h <= peak * EndHist / 100)
            {
                EndMomentum(m, "smaller histogram");
                m.Over = true;
                if (main) { restartTrough = h; restartArea = 0; restartAge = 0; }
            }
            if (m.State == 0 && !m.Over && InStartWindow(m.CrossAge + 1)
                && (main && VolumeStart ? VolumeOk()
                    : m.Area >= m.Start && !(main && RocStart == DornellRocStart.InsteadOfArea)))
            {
                m.State = m.Hist > 0 ? 1 : -1;
                m.Id++;
                m.Bar = CurrentBar;
            }
            else if (main && m.State == 0 && m.Over && RestartMode != DornellRestart.Off && restartCount < 1 && m.Hist != 0)
            {
                // Fresh area: growth above the lowest histogram since the end (a new low starts it again).
                if (h < restartTrough) { restartTrough = h; restartArea = 0; restartAge = 0; }
                else
                {
                    restartAge++;
                    double add = (h - restartTrough) * (AreaHalfLife > 0 ? Math.Pow(0.5, restartAge / AreaHalfLife) : 1);
                    restartArea += AreaDeduct && h < Math.Abs(restartPrevHist) ? -add : add;
                }
                bool go = RestartMode == DornellRestart.HistogramNewHigh
                    ? h >= m.HistMax * RestartHistPct / 100 && h > Math.Abs(restartPrevHist)
                    : restartArea >= RestartArea;
                if (go)
                {
                    m.State = m.Hist > 0 ? 1 : -1;
                    m.Id++;
                    m.Bar = CurrentBar;
                    m.Over = false;
                    restartCount++;
                    restartWave = true;
                    restartPeak = h;
                    restartId = m.Id;
                }
            }
            if (main) restartPrevHist = m.Hist;
        }

        // ---- ROC start ------------------------------------------------------------------

        // On each ROC candle close after the main MACD's cross bar, up to RocMaxCandles candles:
        // ROC / NATR per candle in the histogram's direction >= RocMin, over any length from
        // RocCandlesFrom to RocCandlesTo candles, starts the momentum, and the entry is
        // decided at once. Until it is entered (or rejected), later candles of that momentum try
        // again while the strategy is busy, as the chart bars do.
        private void CheckRocStart()
        {
            MacdArea m = areaMain;
            if (rocCrossTime == DateTime.MinValue || Times[RocSeries][0] <= rocCrossTime) return;
            rocCandleCount++;
            if (m.State == 0 && !m.Over && m.Hist != 0 && rocCandleCount <= RocMaxCandles && InStartWindow(m.CrossAge + 1)
                && CurrentBars[RocSeries] >= RocCandlesFrom && CurrentBars[0] >= RocNATRPeriod && RocPasses(m.Hist > 0 ? 1 : -1))
            {
                m.State = m.Hist > 0 ? 1 : -1;
                m.Id++;
                m.Bar = CurrentBars[0];
                rocStartedId = m.Id;
            }
            if (m.State != 0 && m.Id == rocStartedId) ProcessAreaEntry(m, EnableAreaEntries);
        }

        // Any length k from RocCandlesFrom to RocCandlesTo (as far as there are candles):
        // ROC(k) / NATR / k in the direction >= RocMin.
        private bool RocPasses(int direction)
        {
            double c = Closes[RocSeries][0];
            double natr = Closes[0][0] > 0 ? rocAtr[0] / Closes[0][0] * 100 : 0;
            if (!(natr > 0)) return false;
            int last = Math.Min(RocCandlesTo, CurrentBars[RocSeries]);
            for (int k = RocCandlesFrom; k <= last; k++)
            {
                double before = Closes[RocSeries][k];
                if (before > 0 && direction * (c - before) / before * 100 / natr / k >= RocMin) return true;
            }
            return false;
        }

        // ---- Volume start ---------------------------------------------------------------

        // Volume passes: the median filter OR the absolute filter (each can be off).
        private bool VolumeOk()
        {
            double v = ShortVolume();
            bool median = VolMedianOn && volMedian > 0 && v >= volMedian * (1 + VolMinPct / 100)
                && (VolMaxPct <= 0 || v <= volMedian * (1 + VolMaxPct / 100));
            bool absolute = VolAbsMin > 0 && v >= VolAbsMin;
            return median || absolute;
        }

        // The short volume SMA: the average volume of the last VolShortBars chart bars.
        private double ShortVolume()
        {
            int n = Math.Min(VolShortBars, CurrentBars[0] + 1);
            double sum = 0;
            for (int i = 0; i < n; i++) sum += Volumes[0][i];
            return sum / n;
        }

        // Each chart bar: on a new chart date the finished day joins the history and the median of
        // the entry-hours bar volumes of the last VolMedianDays days is fixed for the new day; then
        // a bar inside the entry hours adds its volume to today's list.
        private void UpdateVolume()
        {
            DateTime d = Times[0][0].Date;
            if (d != volDate)
            {
                if (volToday.Count > 0)
                {
                    volDays.Enqueue(volToday);
                    while (volDays.Count > VolMedianDays) volDays.Dequeue();
                    volToday = new List<double>();
                }
                volDate = d;
                volMedian = volDays.Count >= VolMedianDays ? MedianOf(volDays) : double.NaN;
            }
            if (InEntryHours(Times[0][0])) volToday.Add(Volume[0]);
        }

        private static double MedianOf(IEnumerable<List<double>> days)
        {
            var all = new List<double>();
            foreach (List<double> day in days) all.AddRange(day);
            if (all.Count == 0) return double.NaN;
            all.Sort();
            int n = all.Count;
            return n % 2 == 1 ? all[n / 2] : (all[n / 2 - 1] + all[n / 2]) / 2;
        }

        // The chart labels (like the shading) are for the main MACD only.
        private void EndMomentum(MacdArea m, string reason)
        {
            if (m == areaMain && ShowLabels && ChartControl != null)
            {
                int bars = CurrentBar - m.Bar;
                string text = string.Format("{0} {1} bars, {2:+0.00;-0.00;0.00} pts\n{3}",
                    m.State > 0 ? "UP" : "DOWN", bars, m.State * (Close[0] - Close[bars]), reason);
                Draw.Text(this, "DM_Label_" + m.Id, false, text, 0, m.State > 0 ? High[0] : Low[0], m.State * 25,
                    m.State > 0 ? Brushes.ForestGreen : Brushes.Firebrick, new SimpleFont("Arial", 9),
                    System.Windows.TextAlignment.Center, Brushes.Transparent, Brushes.White, 75);
            }
            m.State = 0;
        }

        // Plots: SMAs of the chart, 15m, 1h and 4h series, from completed bars only.
        // A higher-timeframe bar that closes at the same time as a chart bar is processed
        // after it, so its new value appears from the next chart bar.
        private void PlotTimeframeSMAs()
        {
            bool[] show = { ShowSMAChart, ShowSMA15m, ShowSMA1h, ShowSMA4h };
            int[] periods = { SMAChartPeriod, SMA15mPeriod, SMA1hPeriod, SMA4hPeriod };
            for (int i = 0; i < 4; i++)
                if (show[i] && CurrentBars[i] >= periods[i] - 1)
                    Values[i][0] = tfSma[i][0];
        }

        // ---- Entries ----------------------------------------------------------------

        // Area entry of one MACD: once per momentum, on the first chart-bar close from its start
        // on which the strategy is flat.
        private void ProcessAreaEntry(MacdArea m, bool enabled)
        {
            if (!enabled || m.State == 0) return;
            bool ownStretch = m.State == m.StretchDir;
            if (m.Id == m.EnteredId) { if (ownStretch) m.StretchDone = true; return; }
            if (!DirectionOn(m.State)) return;
            if (Busy)
            {
                if (ownStretch) m.StretchSkip = "in trade";
                return;
            }
            m.EnteredId = m.Id;
            if (ownStretch) m.StretchDone = true;
            string reason = TimeRejection()
                ?? (AreaEntryMinArea > 0 && m.Area < AreaEntryMinArea ? string.Format("area {0:0}<{1:0}", m.Area, AreaEntryMinArea) : null)
                ?? SMARejection(m.State) ?? NATRRejection();
            if (reason != null) { DrawRejected(m.Entry, m.State, reason, 0); return; }
            SubmitEntry(m.State, m, m == areaMain && m.Id == rocStartedId ? "Roc" : m == areaMain && m.Id == restartId ? "Restart" : m.Entry);
        }

        // Entry hours: the chart bar's close time (chart time zone) must be in [EntryFrom, EntryTo),
        // which may span midnight. Returns why an entry is rejected, or null.
        private string TimeRejection()
        {
            DateTime t = Times[BarsInProgress][0];     // the chart bar, or the ROC candle of a ROC start
            if (NoEntryFrom != NoEntryTo)
            {
                DateTime ny = TimeZoneInfo.ConvertTime(DateTime.SpecifyKind(t, DateTimeKind.Unspecified),
                    NinjaTrader.Core.Globals.GeneralOptions.TimeZoneInfo, NewYorkZone);
                int n = ny.Hour * 100 + ny.Minute;
                bool blocked = NoEntryFrom < NoEntryTo ? n >= NoEntryFrom && n < NoEntryTo : n >= NoEntryFrom || n < NoEntryTo;
                if (blocked) return "no-entry window";
            }
            return InEntryHours(t) ? null : "time";
        }

        // The chart bar's close time (chart time zone) is in [EntryFrom, EntryTo); always when equal.
        private bool InEntryHours(DateTime time)
        {
            if (EntryFrom == EntryTo) return true;
            int t = time.Hour * 100 + time.Minute;
            return EntryFrom < EntryTo ? t >= EntryFrom && t < EntryTo : t >= EntryFrom || t < EntryTo;
        }

        // Longs and shorts can each be switched off; those entries are skipped without a label.
        private bool DirectionOn(int direction) { return direction > 0 ? EnableLongs : EnableShorts; }

        // SMA filter: the 15m SMA must be above (long) / below (short) the 1h and/or 4h SMA.
        // Returns why an entry is rejected, or null when it passes. Values are from completed
        // bars already processed: a higher-timeframe bar closing at the same time as the bar
        // of the entry decision comes after it, so there the previous bar's value is used.
        private string SMARejection(int direction)
        {
            string r = SMACheck(direction, AreaSMA1h, false);
            if (r == null && AreaSMA1h && SMA15mSlopeBars > 0 && !SMA15mRising(direction)) r = "15m SMA slope";
            if ((r == "1h SMA" || r == "15m SMA slope")
                && ((AreaSMA1hRising && SMA1hRising(direction)) || (AreaSMA4hRising && SMA4hRising(direction)))) r = null;
            return r ?? SMACheck(direction, false, AreaSMA4h) ?? SMADurationCheck(direction);
        }

        // The last completed 4h SMA is higher (long) / lower (short) than SMA4hRisingBars 4h bars before.
        private bool SMA4hRising(int direction)
        {
            return CurrentBars[3] >= SMA4hPeriod - 1 + SMA4hRisingBars
                && direction * (tfSma[3][0] - tfSma[3][SMA4hRisingBars]) > 0;
        }

        // The last completed 1h SMA is higher (long) / lower (short) than SMA1hRisingBars 1h bars before.
        private bool SMA1hRising(int direction)
        {
            return CurrentBars[2] >= SMA1hPeriod - 1 + SMA1hRisingBars
                && direction * (tfSma[2][0] - tfSma[2][SMA1hRisingBars]) > 0;
        }

        // The last completed 15m SMA is higher (long) / lower (short) than SMA15mSlopeBars 15m bars before.
        private bool SMA15mRising(int direction)
        {
            return CurrentBars[1] >= SMA15mPeriod - 1 + SMA15mSlopeBars
                && direction * (tfSma[1][0] - tfSma[1][SMA15mSlopeBars]) > 0;
        }

        // At each 15m bar close: how many 15m bars in a row the 15m SMA has been below / above the
        // 1h and 4h SMA. A higher-timeframe bar closing at the same time is processed after this,
        // so its previous value is used (as in the SMA filter).
        private void CountSMASides()
        {
            if (CurrentBars[1] < SMA15mPeriod - 1) return;
            double s15 = tfSma[1][0];
            if (CurrentBars[2] >= SMA1hPeriod - 1)
            {
                double s = tfSma[2][0];
                below1h = s15 < s ? below1h + 1 : 0;
                above1h = s15 > s ? above1h + 1 : 0;
            }
            if (CurrentBars[3] >= SMA4hPeriod - 1)
            {
                double s = tfSma[3][0];
                below4h = s15 < s ? below4h + 1 : 0;
                above4h = s15 > s ? above4h + 1 : 0;
            }
        }

        // SMA duration filter: the 15m SMA must not have been on the wrong side of the 1h / 4h SMA
        // for more than SMA1hMaxBars / SMA4hMaxBars 15m bars in a row (0 = off).
        private string SMADurationCheck(int direction)
        {
            int against1h = direction > 0 ? below1h : above1h, against4h = direction > 0 ? below4h : above4h;
            string side = direction > 0 ? "<" : ">";
            if (SMA1hMaxBars > 0 && against1h > SMA1hMaxBars) return string.Format("15m{0}1h SMA {1} bars", side, against1h);
            if (SMA4hMaxBars > 0 && against4h > SMA4hMaxBars) return string.Format("15m{0}4h SMA {1} bars", side, against4h);
            return null;
        }

        private string SMACheck(int direction, bool use1h, bool use4h)
        {
            if (!use1h && !use4h) return null;
            if (CurrentBars[1] < SMA15mPeriod - 1 || (use1h && CurrentBars[2] < SMA1hPeriod - 1)
                || (use4h && CurrentBars[3] < SMA4hPeriod - 1)) return "SMA needs more bars";
            double s15 = tfSma[1][0];
            if (use1h && direction * (s15 - tfSma[2][0]) <= 0) return "1h SMA";
            if (use4h && direction * (s15 - tfSma[3][0]) <= 0) return "4h SMA";
            return null;
        }

        // In a trade, or an entry or exit order working.
        private bool Busy
        {
            get { return Position.MarketPosition != MarketPosition.Flat || entryPending || exitPending; }
        }

        // NATR filters 1 and 2; both must pass. Returns why an entry is rejected, or null.
        private string NATRRejection()
        {
            return NATRCheck(natr1Atr, ATRFilterPeriod, MinNATR, MaxNATR, 1, 1)
                ?? NATRCheck(natr2Atr, ATRFilter2Period, MinNATR2, MaxNATR2, ATRFilter2Windows, ATRFilter2Interval);
        }

        // NATR = ATR / close x 100 (% of price), barsAgo chart bars back; NaN when not computable.
        private double NATR(ATR indicator, int barsAgo)
        {
            double c = Closes[0][barsAgo];
            return c > 0 ? indicator[barsAgo] / c * 100 : double.NaN;
        }

        // Checks the NATR at the last closed chart bar and then every "interval" bars further
        // back, "windows" times in all; every value must be within the limits. A limit of 0 is
        // off. With a limit set, there is no entry until there are enough bars.
        private string NATRCheck(ATR indicator, int period, double min, double max, int windows, int interval)
        {
            if (min <= 0 && max <= 0) return null;
            if (CurrentBars[0] < period + (windows - 1) * interval) return string.Format("NATR({0}) needs more bars", period);
            for (int i = 0; i < windows; i++)
            {
                double value = NATR(indicator, i * interval);
                if (double.IsNaN(value) || value < min || (max > 0 && value > max))
                    return string.Format("NATR({0}) {1:0.000}%", period, value)
                        + (i > 0 ? string.Format(", {0} bars back", i * interval) : "");
            }
            return null;
        }

        private void DrawRejected(string entry, int direction, string reason, int barsAgo)
        {
            if (!ShowRejected || ChartControl == null) return;
            if (BarsInProgress != 0)    // a ROC candle: drawn at its time
            {
                int b = BarsInProgress;
                Draw.Text(this, "DM_Rejected_" + entry + direction + "_" + Times[b][0].Ticks, false,
                    entry + (direction > 0 ? " long x " : " short x ") + reason, Times[b][0],
                    direction > 0 ? Lows[b][0] : Highs[b][0], direction > 0 ? -15 : 15, Brushes.Gray,
                    new SimpleFont("Arial", 9), System.Windows.TextAlignment.Center,
                    Brushes.Transparent, Brushes.Transparent, 0);
                return;
            }
            Draw.Text(this, "DM_Rejected_" + entry + direction + "_" + (CurrentBar - barsAgo), false,
                entry + (direction > 0 ? " long x " : " short x ") + reason, barsAgo,
                direction > 0 ? Low[barsAgo] : High[barsAgo], direction > 0 ? -15 : 15, Brushes.Gray,
                new SimpleFont("Arial", 9), System.Windows.TextAlignment.Center,
                Brushes.Transparent, Brushes.Transparent, 0);
        }

        // The order goes to the 1m series and fills at the next 1m bar open. Each trade gets a
        // unique name.
        private void SubmitEntry(int direction, MacdArea m, string entryType)
        {
            if (CurrentBars[MinuteSeries] < 0) return;
            ResetTrade();
            tradeNumber++;
            activeEntry = entryType;
            activeMacd = m;
            tradeDir = direction;
            activeSignal = entryType + (direction > 0 ? "Long_" : "Short_") + tradeNumber;
            RecordEntryContext(direction);
            Order entry;
            // Close[0]: the close of the chart bar that triggered the entry.
            if (EntryPullbackATR > 0 && CurrentBars[0] >= ResearchATRPeriod && atr[0] > 0)
            {
                double price = Instrument.MasterInstrument.RoundToTickSize(Close[0] - direction * EntryPullbackATR * atr[0]);
                entry = direction > 0 ? EnterLongLimit(MinuteSeries, true, Contracts, price, activeSignal)
                                      : EnterShortLimit(MinuteSeries, true, Contracts, price, activeSignal);
                entryDeadline = CurrentBars[0] + EntryPullbackBars;
            }
            else
                entry = direction > 0 ? EnterLong(MinuteSeries, Contracts, activeSignal)
                                      : EnterShort(MinuteSeries, Contracts, activeSignal);
            entryOrder = entry;
            entryPending = entry != null;
        }

        // Pullback entry: an entry limit order not filled within EntryPullbackBars chart bars is
        // cancelled (at that bar's close), and the trade is skipped.
        private void CheckPullbackEntry()
        {
            if (!entryPending || entryOrder == null || entryOrder.OrderType != OrderType.Limit
                || Order.IsTerminalState(entryOrder.OrderState) || entryOrder.Filled > 0 || CurrentBar < entryDeadline) return;
            CancelOrder(entryOrder);
            DrawRejected(activeEntry, tradeDir, "no pullback", 0);
        }

        // ---- Exits ------------------------------------------------------------------

        // MACD exits, at each chart-bar close. The exit itself is done on the 1m bar that closes
        // with this chart bar (processed after it), and fills at the next 1m open.
        // Level 0 (the trade's MACD) uses the histogram and slope exits of 07; a higher level its
        // own histogram exit in 07b. When the current level's exit is due, the next enabled level
        // passes the hand-over condition and (HandoverSMAStacked) the SMAs are stacked, the trade
        // is handed over to that level instead.
        private void CheckMacdExits()
        {
            if (activeMacd == null || Position.MarketPosition == MarketPosition.Flat
                || exitPending || exitDue != null || entryTime == DateTime.MinValue) return;
            if (exitLevel < 0) exitLevel = 0;
            string due = exitLevel == 0
                ? MacdExitDue(activeMacd, EnableHistExit ? HistExitPct : 0, EnableSlopeExit, SlopeExitValue, SlopeExitBars,
                    areaAtr, 1, ref tradeSawSide, "")
                : MacdExitDue(levelMacd[exitLevel], LevelHistPct(exitLevel), false, 0, 1, areaAtr, 1, ref levelSawSide, LevelName[exitLevel]);
            if (due == null) return;
            int next = NextLevel(exitLevel);
            if (next > 0 && (!HandoverSMAStacked || SMAsStacked()) && HandoverOk(next))
            {
                exitLevel = next;
                levelSawSide = tradeDir * levelMacd[next].Hist > 0;
                trailRef = Close[0];
                string stopText = SetHandoverStop(next, Close[0], false) ? string.Format(", stop {0}", currentStop) : "";
                if (next == 1 && AddOnHandover && AddContracts > 0 && !addDone) { SubmitAdd(); stopText += string.Format(", add {0}", AddContracts); }
                if (ShowLabels && ChartControl != null)
                    Draw.Text(this, "DM_Hold_" + CurrentBar, false, due + ": hold on " + LevelName[next] + stopText, 0,
                        tradeDir > 0 ? High[0] : Low[0], tradeDir * 15, Brushes.SteelBlue, new SimpleFont("Arial", 9),
                        System.Windows.TextAlignment.Center, Brushes.Transparent, Brushes.Transparent, 0);
                return;
            }
            exitDue = due;
        }

        // The exit of one MACD that is due, or null. Histogram: at most histPct % of its largest
        // bar since the zero cross, or crossed zero against the trade after it was on the trade's
        // side. Slope: (MACD line now - n bars of the level ago) / n, in % of the level's ATR,
        // below slopeValue (n = slopeBars bars of the level = slopeBars x barsPerLevel chart bars).
        private string MacdExitDue(MacdArea m, double histPct, bool slopeOn, double slopeValue, int slopeBars,
            ATR unitAtr, int barsPerLevel, ref bool sawSide, string suffix)
        {
            if (histPct > 0)
            {
                double h = tradeDir * m.Hist;
                if (h > 0)
                {
                    sawSide = true;
                    if (h <= m.HistMax * histPct / 100) return "HistExit" + suffix;
                }
                else if (sawSide) return "HistExit" + suffix;
            }
            if (slopeOn)
            {
                int levelBars = Math.Max(1, slopeBars), n = levelBars * barsPerLevel;
                double unit = unitAtr[0] / 100;     // 1 % of the level's ATR, in points
                if (CurrentBar >= m.Warmup + n && unit > 0 && !double.IsInfinity(unit)
                    && tradeDir * (m.Macd.Default[0] - m.Macd.Default[n]) / levelBars / unit < slopeValue)
                    return "SlopeExit" + suffix;
            }
            return null;
        }

        // The next higher level that is switched on, or -1.
        private int NextLevel(int level)
        {
            for (int l = level + 1; l < levelMacd.Length; l++)
                if (LevelOn(l)) return l;
            return -1;
        }

        // The level passes the hand-over condition (in the trade's direction; "one bar of the
        // level ago" = LevelBars chart bars ago).
        private bool HandoverOk(int level)
        {
            MacdArea m = levelMacd[level];
            int n = LevelBars[level];
            if (CurrentBar < m.Warmup + n) return false;
            switch (HandoverCondition)
            {
                case DornellHandover.HistogramAbovePeak:
                    return tradeDir * m.Hist > 0 && tradeDir * m.Hist > m.HistMax * HandoverPeakPct / 100;
                case DornellHandover.MacdLineRising:
                    return tradeDir * (m.Macd.Default[0] - m.Macd.Default[n]) > 0;
                default:
                    return tradeDir * (m.Macd.Diff[0] - m.Macd.Diff[n]) > 0;
            }
        }


        // The SMAs are stacked in the trade's direction: long 15m SMA > 1h SMA > 4h SMA (completed bars).
        private bool SMAsStacked()
        {
            if (CurrentBars[1] < SMA15mPeriod || CurrentBars[2] < SMA1hPeriod || CurrentBars[3] < SMA4hPeriod) return false;
            return tradeDir * (tfSma[1][0] - tfSma[2][0]) > 0 && tradeDir * (tfSma[2][0] - tfSma[3][0]) > 0;
        }

        private bool LevelOn(int l) { return l == 1 ? Htf1hOn : l == 2 && Htf4hOn; }
        // Hand-over stop of a level: from price, k x the level's ATR against the trade. Returns
        // whether the stop was moved. forwardOnly (trailing): only in the trade's favour;
        // otherwise HandoverStopNeverWiden decides whether it may move against the trade.
        private bool SetHandoverStop(int level, double price, bool forwardOnly)
        {
            double k = LevelStopATR(level);
            if (k <= 0 || stopAtr[level] == null || CurrentBars[level == 1 ? 2 : 3] < 1) return false;
            double distance = k * stopAtr[level][0];
            if (!(distance > 0) || double.IsInfinity(distance)) return false;
            double stop = Instrument.MasterInstrument.RoundToTickSize(price - tradeDir * distance);
            if (!double.IsNaN(currentStop))
            {
                double move = tradeDir * (stop - currentStop);      // > 0 = tighter
                if (move == 0 || (move < 0 && (forwardOnly || HandoverStopNeverWiden))) return false;
            }
            currentStop = stop;
            SubmitStop(MainLeft());
            UpdateAddStop();
            return true;
        }

        // ---- Add at the 1h hand-over ---------------------------------------------------

        private int MainLeft() { return mainFilled - mainExited; }
        private int AddLeft() { return addFilled - addExited; }
        private string AddStopName { get { return "AddStop_" + tradeNumber; } }

        // AddContracts more at market (next 1m open), once per trade, when the trade is handed over to 1h.
        private void SubmitAdd()
        {
            addDone = true;
            addSignal = "Add" + (tradeDir > 0 ? "Long_" : "Short_") + tradeNumber;
            addOrder = tradeDir > 0 ? EnterLong(MinuteSeries, AddContracts, addSignal)
                                    : EnterShort(MinuteSeries, AddContracts, addSignal);
        }

        // The add's stop: at the trade's entry price, or the trade's stop when that is tighter.
        private void UpdateAddStop()
        {
            if (AddLeft() <= 0 || exitPending) return;
            double stop = entryPrice;
            if (!double.IsNaN(currentStop) && tradeDir * (currentStop - stop) > 0) stop = currentStop;
            if (!double.IsNaN(addStop) && tradeDir * (stop - addStop) <= 0 && addStopOrder != null) return;
            addStop = stop;
            Order order = tradeDir > 0 ? ExitLongStopMarket(MinuteSeries, true, AddLeft(), addStop, AddStopName, addSignal)
                                       : ExitShortStopMarket(MinuteSeries, true, AddLeft(), addStop, AddStopName, addSignal);
            if (order != null) addStopOrder = order;
        }

        private void CancelAdd()
        {
            if (addOrder != null && !Order.IsTerminalState(addOrder.OrderState)) CancelOrder(addOrder);
            if (addStopOrder != null && !Order.IsTerminalState(addStopOrder.OrderState)) CancelOrder(addStopOrder);
        }

        // Trailing hand-over stop, at each chart-bar close after a hand-over.
        private void TrailHandoverStop()
        {
            if (!HandoverStopTrailing || exitLevel <= 0 || activeMacd == null
                || Position.MarketPosition == MarketPosition.Flat || exitPending || exitDue != null || double.IsNaN(trailRef)) return;
            if (tradeDir * (Close[0] - trailRef) <= 0) return;
            trailRef = Close[0];
            SetHandoverStop(exitLevel, trailRef, true);
        }

        private double LevelStopATR(int l) { return l == 1 ? Htf1hStopATR : Htf4hStopATR; }
        private double LevelHistPct(int l) { return l == 1 ? Htf1hHistExitPct : Htf4hHistExitPct; }

        // Exits on each 1m bar close; the market exit fills at the next 1m open.
        private void ManagePosition()
        {
            if (Position.MarketPosition == MarketPosition.Flat || exitPending
                || entryTime == DateTime.MinValue || string.IsNullOrEmpty(activeSignal)) return;
            int b = MinuteSeries;
            bestPrice = tradeDir > 0 ? Math.Max(bestPrice, Highs[b][0]) : Math.Min(bestPrice, Lows[b][0]);
            if (exitDue != null) ExitNow(exitDue);
            else if (TimeExitMinutes > 0 && (Times[b][0] - entryTime).TotalMinutes >= TimeExitMinutes
                && (TimeExitMinNATR <= 0 || tradeDir * (bestPrice - entryPrice) < TimeTarget()))
                ExitNow("TimeExit");
        }

        // The move the time exit asks for, in points: TimeExitMinNATR % of the entry price.
        private double TimeTarget()
        {
            return entryPrice * TimeExitMinNATR / 100;
        }

        // A percentage of the trade's contracts, rounded to whole contracts (a half rounds down).
        private int PartialContracts(double percent) { return (int)Math.Ceiling(Contracts * percent / 100 - 0.5); }

        private string PartialName(int i) { return "Partial" + (i + 1) + "_" + tradeNumber; }

        // Partial sales: limit orders on the 1m series, live until filled or cancelled.
        private void SubmitPartials()
        {
            double[] points = { entryPrice * Partial1NATR / 100, entryPrice * Partial2NATR / 100 };
            for (int i = 0; i < 2; i++)
            {
                if (partialQuantity[i] <= 0 || (partialOrders[i] != null && !Order.IsTerminalState(partialOrders[i].OrderState))) continue;
                double price = Instrument.MasterInstrument.RoundToTickSize(entryPrice + tradeDir * points[i]);
                Order order = tradeDir > 0
                    ? ExitLongLimit(MinuteSeries, true, partialQuantity[i], price, PartialName(i), activeSignal)
                    : ExitShortLimit(MinuteSeries, true, partialQuantity[i], price, PartialName(i), activeSignal);
                if (order != null) partialOrders[i] = order;
            }
        }

        private void CancelPartials()
        {
            foreach (Order order in partialOrders)
                if (order != null && !Order.IsTerminalState(order.OrderState)) CancelOrder(order);
        }

        private string StopName { get { return "Stop_" + tradeNumber; } }

        // Stop loss: a stop market order on the 1m series. Submitting it again under the same
        // name changes it (here: its quantity after a partial sale).
        private void SubmitStop(int quantity)
        {
            if (quantity <= 0 || double.IsNaN(currentStop) || string.IsNullOrEmpty(activeSignal)) return;
            Order order = tradeDir > 0 ? ExitLongStopMarket(MinuteSeries, true, quantity, currentStop, StopName, activeSignal)
                                       : ExitShortStopMarket(MinuteSeries, true, quantity, currentStop, StopName, activeSignal);
            if (order != null) stopOrder = order;
        }

        private void CancelStop()
        {
            if (stopOrder != null && !Order.IsTerminalState(stopOrder.OrderState)) CancelOrder(stopOrder);
        }

        // Market exit of what is left; the partial sales and the stop are cancelled first so
        // they cannot fill as well.
        private void ExitNow(string name)
        {
            exitPending = true;
            CancelPartials();
            CancelStop();
            CancelAdd();
            bool isLong = Position.MarketPosition == MarketPosition.Long;
            if (MainLeft() > 0)
            {
                if (isLong) ExitLong(MinuteSeries, MainLeft(), name, activeSignal);
                else ExitShort(MinuteSeries, MainLeft(), name, activeSignal);
            }
            if (AddLeft() > 0)
            {
                if (isLong) ExitLong(MinuteSeries, AddLeft(), name, addSignal);
                else ExitShort(MinuteSeries, AddLeft(), name, addSignal);
            }
        }

        private void ResetTrade()
        {
            exitPending = tradeSawSide = levelSawSide = false;
            exitDue = null;
            exitLevel = -1;
            trailRef = double.NaN;
            if (partialOrders != null) partialOrders[0] = partialOrders[1] = null;   // cancelled before, when flat
            stopOrder = null;
            currentStop = double.NaN;
            addSignal = null;
            addOrder = addStopOrder = null;
            addDone = false;
            addFilled = addExited = mainFilled = mainExited = 0;
            addStop = double.NaN;
            entryTime = DateTime.MinValue;
            entryPrice = bestPrice = double.NaN;
            exportBars = 0;
            exportEntryQty = exportEntryValue = exportExitQty = exportExitValue = 0;
            exportMfe = exportMae = 0;
            exportEntryAtr = double.NaN;
            exportExitTime = DateTime.MinValue;
            exportExitName = null;
            ctxArea = ctxCrossAge = ctxSmaDistAtr = ctxAtrRatio = ctxSlope = ctxNatr1 = ctxNatr2 = double.NaN;
            ctxStack = false;
            ctxAgainst1h = ctxAgainst4h = -1;
            ctx15v1h = ctx15v4h = ctxClose1h = ctxClose4h = ctxSlope1h = ctxSlope4h = ctxRange1d = double.NaN;
            ctxVolume = ctxVolShort = ctxVolRatio = double.NaN;
        }

        // The first entry fill starts the trade clock.
        protected override void OnExecutionUpdate(Execution execution, string executionId, double price,
            int quantity, MarketPosition marketPosition, string orderId, DateTime time)
        {
            if (execution == null || execution.Order == null) return;
            OrderAction action = execution.Order.OrderAction;
            if (execution.Order.Name == activeSignal)
            {
                exportEntryQty += quantity;
                exportEntryValue += price * quantity;
                mainFilled += quantity;
                if (entryTime == DateTime.MinValue)
                {
                    entryTime = time;
                    entryPrice = bestPrice = price;
                    exportEntryAtr = CurrentBars[0] >= ResearchATRPeriod ? atr[0] : double.NaN;
                    if (StopNATR > 0)
                        currentStop = Instrument.MasterInstrument.RoundToTickSize(entryPrice - tradeDir * entryPrice * StopNATR / 100);
                }
                // The stop is placed on the first fill; a later partial fill resizes it.
                SubmitStop(execution.Order.Filled);
                if (execution.Order.Filled >= execution.Order.Quantity) SubmitPartials();
            }
            else if (addSignal != null && execution.Order.Name == addSignal)
            {
                // The add: part of the same trade in the export, with its own stop.
                exportEntryQty += quantity;
                exportEntryValue += price * quantity;
                addFilled += quantity;
                addStop = double.NaN;
                UpdateAddStop();
            }
            else if (entryTime != DateTime.MinValue && (action == OrderAction.Sell || action == OrderAction.BuyToCover))
            {
                bool fromAdd = addSignal != null && execution.Order.FromEntrySignal == addSignal;
                if (fromAdd) addExited += quantity; else mainExited += quantity;
                // Any closing fill of the open trade (partial sale, market exit, session close).
                exportExitQty += quantity;
                exportExitValue += price * quantity;
                exportExitTime = time;
                exportExitName = execution.Order.Name;
                // After a partial sale the stop covers only the contracts that are left.
                int left = MainLeft();
                if ((exportExitName == PartialName(0) || exportExitName == PartialName(1))
                    && left > 0 && !exitPending && stopOrder != null) SubmitStop(left);
                // The first entry's stop closed it but the add is still open: close the add too.
                if (!fromAdd && exportExitName == StopName && left <= 0 && AddLeft() > 0 && !exitPending) ExitNow("Stop loss");
            }
        }

        protected override void OnOrderUpdate(Order order, double limitPrice, double stopPrice, int quantity,
            int filled, double averageFillPrice, OrderState orderState, DateTime time, ErrorCode error, string comment)
        {
            if (order == null) return;
            if (order.Name == activeSignal
                && (orderState == OrderState.Filled || orderState == OrderState.Cancelled || orderState == OrderState.Rejected))
                entryPending = false;
            for (int i = 0; i < 2; i++)
                if (order.Name == PartialName(i)) partialOrders[i] = Order.IsTerminalState(orderState) ? null : order;
            if (order.Name == StopName) stopOrder = Order.IsTerminalState(orderState) ? null : order;
            if (order.Name == AddStopName) addStopOrder = Order.IsTerminalState(orderState) ? null : order;
            if (addSignal != null && order.Name == addSignal && Order.IsTerminalState(orderState)) addOrder = null;
            // A market exit that was not filled may be tried again.
            if ((order.Name == "TimeExit" || order.Name.StartsWith("HistExit") || order.Name.StartsWith("SlopeExit")) && (orderState == OrderState.Cancelled || orderState == OrderState.Rejected))
                exitPending = false;
        }

        // Whatever closed the position (stop, market exit, session close), start clean.
        protected override void OnPositionUpdate(Position position, double averagePrice, int quantity, MarketPosition marketPosition)
        {
            if (marketPosition == MarketPosition.Flat) { CancelPartials(); CancelStop(); CancelAdd(); ExportTrade(); ResetTrade(); }
        }

        // ---- Research export -------------------------------------------------------

        // Conditions at the entry decision, from completed chart bars only.
        private void RecordEntryContext(int direction)
        {
            ctxArea = activeMacd.Area;
            ctxCrossAge = activeMacd.CrossAge;
            double a = CurrentBars[0] >= ResearchATRPeriod ? atr[0] : double.NaN;
            ctxSmaDistAtr = a > 0 && CurrentBars[0] >= SMAChartPeriod - 1 ? (Closes[0][0] - tfSma[0][0]) / a : double.NaN;
            ctxAtrRatio = a > 0 && CurrentBars[0] >= ResearchATRPeriod + 100 && atrAverage[0] > 0 ? a / atrAverage[0] : double.NaN;
            ctxStack = SMACheck(direction, true, true) == null;
            ctxAgainst1h = direction > 0 ? below1h : above1h;
            ctxAgainst4h = direction > 0 ? below4h : above4h;
            ctxSlope = CurrentBars[0] >= SMAChartPeriod - 1 + SlopeBars
                ? (tfSma[0][0] - tfSma[0][SlopeBars]) / SlopeBars : double.NaN;
            ctxNatr1 = CurrentBars[0] >= ATRFilterPeriod ? NATR(natr1Atr, 0) : double.NaN;
            ctxNatr2 = CurrentBars[0] >= ATRFilter2Period ? NATR(natr2Atr, 0) : double.NaN;
            ctxVolume = Volumes[0][0];
            ctxVolShort = ShortVolume();
            ctxVolRatio = volMedian > 0 ? ctxVolShort / volMedian : double.NaN;
            bool ok15 = CurrentBars[1] >= SMA15mPeriod - 1;
            bool ok1h = CurrentBars[2] >= SMA1hPeriod, ok4h = CurrentBars[3] >= SMA4hPeriod;
            double c = Closes[0][0];
            ctx15v1h = a > 0 && ok15 && ok1h ? direction * (tfSma[1][0] - tfSma[2][0]) / a : double.NaN;
            ctx15v4h = a > 0 && ok15 && ok4h ? direction * (tfSma[1][0] - tfSma[3][0]) / a : double.NaN;
            ctxClose1h = a > 0 && ok1h ? direction * (c - tfSma[2][0]) / a : double.NaN;
            ctxClose4h = a > 0 && ok4h ? direction * (c - tfSma[3][0]) / a : double.NaN;
            ctxSlope1h = a > 0 && ok1h ? direction * (tfSma[2][0] - tfSma[2][1]) / a : double.NaN;
            ctxSlope4h = a > 0 && ok4h ? direction * (tfSma[3][0] - tfSma[3][1]) / a : double.NaN;
            // Where the close sits in the range of the last 96 chart bars (1 day on 15m): 1 = at the
            // high for a long (at the low for a short), 0 = the other end.
            if (CurrentBars[0] >= 96)
            {
                double hi = Highs[0][0], lo = Lows[0][0];
                for (int i = 1; i < 96; i++) { hi = Math.Max(hi, Highs[0][i]); lo = Math.Min(lo, Lows[0][i]); }
                double pos = hi > lo ? (c - lo) / (hi - lo) : 0.5;
                ctxRange1d = direction > 0 ? pos : 1 - pos;
            }
        }

        private void ExportOpen()
        {
            ExportSafe(() =>
            {
                string root = string.IsNullOrWhiteSpace(ExportFolder)
                    ? Path.Combine(NinjaTrader.Core.Globals.UserDataDir, "Research") : ExportFolder;
                string folder = Path.Combine(root, DateTime.Now.ToString("yyyyMMdd_HHmmss", CultureInfo.InvariantCulture)
                    + "_DornellMomentum_" + Guid.NewGuid().ToString("N").Substring(0, 6));
                Directory.CreateDirectory(folder);
                exportRunFolder = folder;
                exportTradeCount = 0;
                exportTrades = ExportFile(folder, "Trades",
                    "trade_id,signal,entry_type,direction,entry_time,entry_price,exit_time,exit_price,exit_reason,points,currency,mfe_points,mae_points,minutes,bars,contracts,atr_entry,area_atr_pct,bars_since_cross,sma_dist_atr,sma_stack,atr_ratio,sma_slope_pts,atr_f1_natr,atr_f2_natr,sma_against_1h_bars,sma_against_4h_bars,sma15_1h_atr,sma15_4h_atr,close_1h_atr,close_4h_atr,slope_1h_atr,slope_4h_atr,range_1d_pos,volume,vol_short,vol_median_ratio");
                exportPaths = ExportFile(folder, "TradePaths",
                    "trade_id,time,bar,open,high,low,close,close_points,bar_best_points,bar_worst_points,mfe_points,mae_points");
                using (StreamWriter parameters = ExportFile(folder, "Parameters", "parameter,value"))
                {
                    foreach (PropertyInfo prop in GetType().GetProperties())
                        if (Attribute.IsDefined(prop, typeof(NinjaScriptPropertyAttribute)))
                            ExportRow(parameters, prop.Name, prop.GetValue(this, null));
                    ExportRow(parameters, "CodeVersion", CodeVersion);
                    ExportRow(parameters, "Instrument", Instrument.FullName);
                    ExportRow(parameters, "ChartBars", BarsPeriod.ToString());
                    ExportRow(parameters, "PointValue", Instrument.MasterInstrument.PointValue);
                    ExportRow(parameters, "TickSize", TickSize);
                }
                Print(Name + ": research export to " + folder);
            });
        }

        private static StreamWriter ExportFile(string folder, string name, string header)
        {
            var writer = new StreamWriter(Path.Combine(folder, name + ".csv"), false, new UTF8Encoding(false), 65536);
            writer.WriteLine(header);
            return writer;
        }

        // One row per 1m bar close while in a trade. Bar 1 is the bar the entry filled on
        // (at its open). The bar on which the position is closed has no row; its exit fill
        // is the last point of the trade in Trades.csv.
        private void ExportPathRow()
        {
            if (exportPaths == null || Position.MarketPosition == MarketPosition.Flat
                || entryTime == DateTime.MinValue || exportEntryQty <= 0) return;
            ExportSafe(() =>
            {
                double entry = exportEntryValue / exportEntryQty;
                int b = MinuteSeries, dir = tradeDir;
                double best = dir > 0 ? Highs[b][0] - entry : entry - Lows[b][0];
                double worst = dir > 0 ? Lows[b][0] - entry : entry - Highs[b][0];
                exportBars++;
                exportMfe = Math.Max(exportMfe, best);
                exportMae = Math.Min(exportMae, worst);
                ExportRow(exportPaths, tradeNumber, Times[b][0], exportBars, Opens[b][0], Highs[b][0], Lows[b][0], Closes[b][0],
                    dir * (Closes[b][0] - entry), best, worst, exportMfe, exportMae);
            });
        }

        private void ExportTrade()
        {
            if (exportTrades == null || entryTime == DateTime.MinValue || exportEntryQty <= 0 || exportExitQty <= 0) return;
            ExportSafe(() =>
            {
                double entry = exportEntryValue / exportEntryQty, exit = exportExitValue / exportExitQty;
                double points = tradeDir * (exit - entry);
                ExportRow(exportTrades, tradeNumber, activeSignal, activeEntry, tradeDir,
                    entryTime, entry, exportExitTime, exit,
                    exportExitName == PartialName(0) ? "Partial sale 1" : exportExitName == PartialName(1) ? "Partial sale 2" : exportExitName == StopName || exportExitName == AddStopName ? "Stop loss" : exportExitName, points,
                    points * exportEntryQty * Instrument.MasterInstrument.PointValue,
                    Math.Max(exportMfe, points), Math.Min(exportMae, points),
                    (exportExitTime - entryTime).TotalMinutes, exportBars, (int)exportEntryQty, exportEntryAtr,
                    ctxArea, ctxCrossAge, ctxSmaDistAtr, ctxStack, ctxAtrRatio, ctxSlope, ctxNatr1, ctxNatr2, ctxAgainst1h, ctxAgainst4h,
                    ctx15v1h, ctx15v4h, ctxClose1h, ctxClose4h, ctxSlope1h, ctxSlope4h, ctxRange1d,
                    ctxVolume, ctxVolShort, ctxVolRatio);
                exportTradeCount++;
            });
        }

        private static void ExportRow(StreamWriter writer, params object[] values)
        {
            var line = new StringBuilder();
            for (int i = 0; i < values.Length; i++)
            {
                if (i > 0) line.Append(',');
                line.Append(ExportCell(values[i]));
            }
            writer.WriteLine(line.ToString());
        }

        private static string ExportCell(object value)
        {
            if (value == null) return "";
            if (value is double)
            {
                double d = (double)value;
                return double.IsNaN(d) || double.IsInfinity(d) ? "" : d.ToString("0.######", CultureInfo.InvariantCulture);
            }
            if (value is DateTime) return ((DateTime)value).ToString("yyyy-MM-dd HH:mm:ss", CultureInfo.InvariantCulture);
            string text = Convert.ToString(value, CultureInfo.InvariantCulture);
            return text.IndexOfAny(new[] { ',', '"', '\n', '\r' }) >= 0 ? "\"" + text.Replace("\"", "\"\"") + "\"" : text;
        }

        // An export error never stops the strategy; the export just ends.
        private void ExportSafe(Action action)
        {
            try { action(); }
            catch (Exception ex) { Print(Name + ": research export stopped: " + ex.Message); ExportClose(); }
        }

        // Starts the Python chart script on this run's export (once, after the files are
        // closed). It runs in the background; its messages go to the Output window.
        private void RunTradeChart()
        {
            string folder = exportRunFolder;
            exportRunFolder = null;
            if (!RunPythonChart || folder == null || exportTradeCount == 0) return;
            try
            {
                if (!File.Exists(PythonExe) || !File.Exists(PythonScript))
                {
                    Print(Name + ": trade-path chart skipped, Python or the script was not found: " + PythonExe + " / " + PythonScript);
                    return;
                }
                var info = new System.Diagnostics.ProcessStartInfo(PythonExe,
                    "\"" + PythonScript + "\" \"" + folder + "\" --open " + (PythonArgs ?? string.Empty))
                {
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true
                };
                var process = new System.Diagnostics.Process { StartInfo = info };
                string name = Name;
                process.OutputDataReceived += (sender, e) => { if (!string.IsNullOrEmpty(e.Data)) Print(name + " chart: " + e.Data); };
                process.ErrorDataReceived += (sender, e) => { if (!string.IsNullOrEmpty(e.Data)) Print(name + " chart: " + e.Data); };
                process.Start();
                process.BeginOutputReadLine();
                process.BeginErrorReadLine();
                Print(Name + ": making trade-path chart for " + folder);
            }
            catch (Exception ex) { Print(Name + ": trade-path chart failed: " + ex.Message); }
        }

        private void ExportClose()
        {
            foreach (StreamWriter writer in new[] { exportPaths, exportTrades })
                if (writer != null) { try { writer.Dispose(); } catch { } }
            exportPaths = exportTrades = null;
        }

        // ---- Chart info ------------------------------------------------------------

        private void DrawInfo()
        {
            string text = "DornellMomentumStrategy v2 (area in % of ATR " + AreaATRPeriod + ")"
                + AreaInfo(areaMain)
                + NATRFilterInfo(1, natr1Atr, ATRFilterPeriod, MinNATR, MaxNATR, 1, 1)
                + NATRFilterInfo(2, natr2Atr, ATRFilter2Period, MinNATR2, MaxNATR2, ATRFilter2Windows, ATRFilter2Interval);
            if (Position.MarketPosition != MarketPosition.Flat)
                text += string.Format("\nPosition ({0}): {1} {2} @ {3:0.00}, best {4:+0.00;-0.00;0.00} pts", activeEntry,
                    Position.MarketPosition, Position.Quantity, entryPrice, tradeDir * (bestPrice - entryPrice))
                    + (TimeExitMinutes > 0 ? string.Format(", time exit {0:HH:mm} unless +{1:0.00} pts", entryTime.AddMinutes(TimeExitMinutes), TimeTarget()) : "");
            Draw.TextFixed(this, "DM_Info", text, TextPosition.BottomLeft, Brushes.Black,
                new SimpleFont("Arial", 11), Brushes.Gray, Brushes.White, 85);
        }

        private string AreaInfo(MacdArea m)
        {
            return string.Format("\n{0}: momentum {1}, area since the {2} cross {3:0.0} (starts at {4:0.0})",
                m.Name, m.State > 0 ? "UP" : m.State < 0 ? "DOWN" : "none", m.Hist < 0 ? "down" : "up", m.Area, m.Start);
        }

        private string NATRFilterInfo(int number, ATR indicator, int period, double min, double max, int windows, int interval)
        {
            string rejection = NATRCheck(indicator, period, min, max, windows, interval);
            return string.Format("\nNATR filter {0}, ATR({1}): {2:0.000}%{3}", number, period, NATR(indicator, 0),
                min <= 0 && max <= 0 ? " (off)" : rejection != null ? " (no entries: " + rejection + ")" : "");
        }

        #region Properties
        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "Main MACD: fast length", GroupName = "01 - MACD", Order = 0)]
        public int MACDFast { get; set; }

        [NinjaScriptProperty]
        [Range(2, 500)]
        [Display(Name = "Main MACD: slow length", GroupName = "01 - MACD", Order = 1)]
        public int MACDSlow { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "Main MACD: signal length", GroupName = "01 - MACD", Order = 2)]
        public int MACDSmooth { get; set; }

        [NinjaScriptProperty]
        [Range(1, 10000)]
        [Display(Name = "Area ATR length (chart bars)", Description = "The area and all MACD histograms (also of the 1h and 4h hand-over) are measured in % of this ATR.", GroupName = "02 - Momentum start", Order = 0)]
        public int AreaATRPeriod { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 10000.0)]
        [Display(Name = "Main MACD: start when the area reaches (% of ATR; 0 = at the zero cross)", Description = "0: the momentum starts on the bar the histogram crosses zero. Use the minimum entry area in 04 - Entries to require a strong first bar.", GroupName = "02 - Momentum start", Order = 1)]
        public double AreaStart { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 1000.0)]
        [Display(Name = "Main MACD: fade, bars until a bar counts half (0 = off)", GroupName = "02 - Momentum start", Order = 2)]
        public double AreaHalfLife { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Main MACD: deduct bars where the histogram shrinks", GroupName = "02 - Momentum start", Order = 7)]
        public bool AreaDeduct { get; set; }

        [NinjaScriptProperty]
        [Range(0, 1000)]
        [Display(Name = "Main MACD: start area must be reached within (chart bars from the cross; 1 = the cross bar; 0 = no limit)", Description = "Not reached within that many bars: no momentum for that stretch (no area entry, no shading).", GroupName = "02 - Momentum start", Order = 9)]
        public int AreaStartMaxBars { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Histogram shrinks to % of its largest bar (0 = off)", GroupName = "03 - Momentum end", Order = 0)]
        public double EndHist { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Restart after 'smaller histogram' (main MACD)", Description = "Off; HistogramNewHigh: the momentum starts again (once per cross, no new cross needed) when the histogram is rising and at least the % below of its largest bar since the cross; FreshArea: when the growth of the histogram above its lowest bar since the end reaches the area below (same fade and deduct as the area). Entry name 'Restart'.", GroupName = "03 - Momentum end", Order = 1)]
        public DornellRestart RestartMode { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "Restart, histogram new high: at least % of its largest bar since the cross", Description = "100 = a new high of the histogram since the cross.", GroupName = "03 - Momentum end", Order = 2)]
        public double RestartHistPct { get; set; }

        [NinjaScriptProperty]
        [Range(1, 10000)]
        [Display(Name = "Restart, fresh area: at least (% of ATR)", Description = "The area counted from the lowest histogram bar since the end, e.g. 40 as the normal start.", GroupName = "03 - Momentum end", Order = 3)]
        public double RestartArea { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "Contracts", GroupName = "04 - Entries", Order = 0)]
        public int Contracts { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Take long trades", GroupName = "04 - Entries", Order = 1)]
        public bool EnableLongs { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Take short trades", GroupName = "04 - Entries", Order = 2)]
        public bool EnableShorts { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Area entry: main MACD", GroupName = "04 - Entries", Order = 3)]
        public bool EnableAreaEntries { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 10.0)]
        [Display(Name = "Pullback entry: limit order x ATR(14) from the trigger close (0 = at market)", Description = "Long: a limit order this many ATR below the close of the bar that triggered the entry; short: above. All entries.", GroupName = "04 - Entries", Order = 10)]
        public double EntryPullbackATR { get; set; }

        [NinjaScriptProperty]
        [Range(1, 100)]
        [Display(Name = "Pullback entry: valid for (chart bars)", Description = "Not filled within this many chart bars after the trigger: cancelled, no trade.", GroupName = "04 - Entries", Order = 11)]
        public int EntryPullbackBars { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 10000.0)]
        [Display(Name = "Area entries: minimum area on the entry bar (% of ATR; 0 = off)", Description = "When the area on the bar the entry is decided is below this, that momentum is skipped. E.g. start 15, minimum 24: only momentum that passes the start with a strong bar is traded.", GroupName = "04 - Entries", Order = 15)]
        public double AreaEntryMinArea { get; set; }

        [NinjaScriptProperty]
        [Range(0, 2359)]
        [Display(Name = "Entry hours: entries allowed from (HHMM, chart time)", Description = "All entries, decided on the chart bar closing at or after this time. Same value in from and to = any time. May span midnight, e.g. 2200 to 0100. Open trades are not affected.", GroupName = "04 - Entries", Order = 16)]
        public int EntryFrom { get; set; }

        [NinjaScriptProperty]
        [Range(0, 2359)]
        [Display(Name = "Entry hours: until (HHMM, not including)", Description = "E.g. 1300 to 2100: entries filled from 13:01 to 21:00.", GroupName = "04 - Entries", Order = 17)]
        public int EntryTo { get; set; }

        [NinjaScriptProperty]
        [Range(0, 2359)]
        [Display(Name = "No-entry window: from (HHMM, New York time)", Description = "No entry decided on a chart bar closing at or after this New York time, e.g. 1000 for the 10:00 ET data releases. Same value in from and until = off. Open trades and pullback orders already working are not affected.", GroupName = "04 - Entries", Order = 18)]
        public int NoEntryFrom { get; set; }

        [NinjaScriptProperty]
        [Range(0, 2359)]
        [Display(Name = "No-entry window: until (HHMM, New York time, not including)", Description = "E.g. 1000 to 1030: no entries decided on the bars closing at 10:00 and 10:15 ET.", GroupName = "04 - Entries", Order = 19)]
        public int NoEntryTo { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "NATR filter 1: ATR length (chart bars)", GroupName = "05 - NATR filters", Order = 0)]
        public int ATRFilterPeriod { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "NATR filter 1: minimum (% of price; 0 = off)", Description = "NATR = ATR / close x 100. At 7000: 0.1 = 7 points of ATR.", GroupName = "05 - NATR filters", Order = 1)]
        public double MinNATR { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "NATR filter 1: maximum (% of price; 0 = off)", GroupName = "05 - NATR filters", Order = 2)]
        public double MaxNATR { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "NATR filter 2: ATR length (chart bars)", GroupName = "05 - NATR filters", Order = 3)]
        public int ATRFilter2Period { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "NATR filter 2: minimum (% of price; 0 = off)", GroupName = "05 - NATR filters", Order = 4)]
        public double MinNATR2 { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "NATR filter 2: maximum (% of price; 0 = off)", GroupName = "05 - NATR filters", Order = 5)]
        public double MaxNATR2 { get; set; }

        [NinjaScriptProperty]
        [Range(1, 250)]
        [Display(Name = "NATR filter 2: number of windows (1 = last closed bar only)", GroupName = "05 - NATR filters", Order = 6)]
        public int ATRFilter2Windows { get; set; }

        [NinjaScriptProperty]
        [Range(1, 250)]
        [Display(Name = "NATR filter 2: interval between windows (chart bars)", GroupName = "05 - NATR filters", Order = 7)]
        public int ATRFilter2Interval { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Volume start: on (replaces the main MACD area)", Description = "On: the main MACD's momentum starts on the first chart bar after the zero cross on which the volume passes (median filter OR absolute filter), whatever the area; without volume no momentum and no entry. Off: the area start in 02 as before.", GroupName = "05b - Volume start", Order = 0)]
        public bool VolumeStart { get; set; }

        [NinjaScriptProperty]
        [Range(1, 96)]
        [Display(Name = "Short volume SMA: length (chart bars)", Description = "Both filters use the average volume of this many chart bars up to the bar being checked.", GroupName = "05b - Volume start", Order = 1)]
        public int VolShortBars { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Median filter: on", Description = "Passes when the short volume SMA is between the minimum % and the maximum % above the median volume of the entry-hours bars of the previous days.", GroupName = "05b - Volume start", Order = 2)]
        public bool VolMedianOn { get; set; }

        [NinjaScriptProperty]
        [Range(1, 250)]
        [Display(Name = "Median filter: number of days for the median", Description = "The median of the volumes of all chart bars inside the entry hours (04) of this many previous days with such bars. No volume start until there is that much history.", GroupName = "05b - Volume start", Order = 3)]
        public int VolMedianDays { get; set; }

        [NinjaScriptProperty]
        [Range(-100, 10000)]
        [Display(Name = "Median filter: short SMA at least % above the median", Description = "20 = at least 20 % above the median; 0 = at least the median; -20 = at least 80 % of it.", GroupName = "05b - Volume start", Order = 4)]
        public double VolMinPct { get; set; }

        [NinjaScriptProperty]
        [Range(0, 10000)]
        [Display(Name = "Median filter: short SMA at most % above the median (0 = off)", Description = "E.g. 50: not more than 50 % above the median, to skip volume spikes. Must not be below the minimum %.", GroupName = "05b - Volume start", Order = 5)]
        public double VolMaxPct { get; set; }

        [NinjaScriptProperty]
        [Range(0, double.MaxValue)]
        [Display(Name = "Absolute filter: short SMA at least (contracts; 0 = off)", Description = "Passes on its own (OR with the median filter) when the short volume SMA is at least this many contracts.", GroupName = "05b - Volume start", Order = 6)]
        public double VolAbsMin { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "ROC start", Description = "Off; OrArea: the main MACD's momentum also starts when the ROC passes (whichever comes first); InsteadOfArea: only the ROC starts it (the area start is off).", GroupName = "05c - ROC start", Order = 0)]
        public DornellRocStart RocStart { get; set; }

        [NinjaScriptProperty]
        [Range(1, 60)]
        [Display(Name = "ROC candles: length (minutes)", Description = "The candles the ROC is measured on and checked at, e.g. 3.", GroupName = "05c - ROC start", Order = 1)]
        public int RocMinutes { get; set; }

        [NinjaScriptProperty]
        [Range(1, 200)]
        [Display(Name = "ROC: over candles from", Description = "Each length k from 'from' to 'to' is checked: ROC(k) = (close - close k candles ago) / close k candles ago x 100. Any one passing is enough.", GroupName = "05c - ROC start", Order = 2)]
        public int RocCandlesFrom { get; set; }

        [NinjaScriptProperty]
        [Range(1, 200)]
        [Display(Name = "ROC: over candles to", Description = "E.g. from 5 to 10: ROC over 5, 6, 7, 8, 9 and 10 candles. Same as 'from' = one length only.", GroupName = "05c - ROC start", Order = 3)]
        public int RocCandlesTo { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "ROC: NATR length (chart bars)", Description = "The ROC is divided by NATR = ATR of this many chart bars / close x 100, from the last closed chart bar.", GroupName = "05c - ROC start", Order = 4)]
        public int RocNATRPeriod { get; set; }

        [NinjaScriptProperty]
        [Range(0, double.MaxValue)]
        [Display(Name = "ROC / NATR per candle: at least (x)", Description = "ROC(k) / NATR / k, in the histogram's direction: the average move per candle in ATRs of the chart bars. 0.67 over 3 candles = 2 ATR in all (about 20 points at an ATR of 10).", GroupName = "05c - ROC start", Order = 5)]
        public double RocMin { get; set; }

        [NinjaScriptProperty]
        [Range(1, 10000)]
        [Display(Name = "ROC: at most y candles after the MACD cross", Description = "Counted from the close of the chart bar on which the histogram crossed zero. 50 three-minute candles = 10 bars of 15m.", GroupName = "05c - ROC start", Order = 6)]
        public int RocMaxCandles { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Entries: 15m SMA above (long) / below (short) the 1h SMA", GroupName = "06 - SMA filter", Order = 0)]
        public bool AreaSMA1h { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "...or the 1h SMA rising (long) / falling (short)", Description = "With the 1h SMA filter on: also allow the entry when the last completed 1h SMA is higher (long) / lower (short) than the number of 1h bars before set below.", GroupName = "06 - SMA filter", Order = 2)]
        public bool AreaSMA1hRising { get; set; }

        [NinjaScriptProperty]
        [Range(0, 250)]
        [Display(Name = "...with the 15m SMA rising (long) / falling (short) over (15m bars; 0 = off)", Description = "With the 1h SMA filter on: the 15m-above-1h condition also needs the last completed 15m SMA higher (long) / lower (short) than this many 15m bars before. The '1h SMA rising' alternative can still allow the entry.", GroupName = "06 - SMA filter", Order = 1)]
        public int SMA15mSlopeBars { get; set; }

        [NinjaScriptProperty]
        [Range(1, 250)]
        [Display(Name = "...1h SMA rising (long) / falling (short) over (1h bars)", Description = "For the '1h SMA rising' alternative: compare the last completed 1h SMA with this many 1h bars before. 1 = the previous 1h bar (as before).", GroupName = "06 - SMA filter", Order = 3)]
        public int SMA1hRisingBars { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "...or the 4h SMA rising (long) / falling (short)", Description = "With the 1h SMA filter on: also allow the entry when the last completed 4h SMA is higher (long) / lower (short) than the number of 4h bars before set below. Works next to the '1h SMA rising' alternative: either one is enough.", GroupName = "06 - SMA filter", Order = 4)]
        public bool AreaSMA4hRising { get; set; }

        [NinjaScriptProperty]
        [Range(1, 250)]
        [Display(Name = "...4h SMA rising (long) / falling (short) over (4h bars)", Description = "For the '4h SMA rising' alternative: compare the last completed 4h SMA with this many 4h bars before. 1 = the previous 4h bar.", GroupName = "06 - SMA filter", Order = 5)]
        public int SMA4hRisingBars { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Entries: 15m SMA above (long) / below (short) the 4h SMA", GroupName = "06 - SMA filter", Order = 6)]
        public bool AreaSMA4h { get; set; }

        [NinjaScriptProperty]
        [Range(0, 10000)]
        [Display(Name = "Duration: no long (short) if the 15m SMA has been below (above) the 1h SMA for more than (15m bars; 0 = off)", Description = "No long when the 15m SMA has been below the 1h SMA for more than this many 15m bars in a row; short the mirror.", GroupName = "06 - SMA filter", Order = 7)]
        public int SMA1hMaxBars { get; set; }

        [NinjaScriptProperty]
        [Range(0, 10000)]
        [Display(Name = "Duration: no long (short) if the 15m SMA has been below (above) the 4h SMA for more than (15m bars; 0 = off)", Description = "No long when the 15m SMA has been below the 4h SMA for more than this many 15m bars in a row; short the mirror.", GroupName = "06 - SMA filter", Order = 8)]
        public int SMA4hMaxBars { get; set; }

        [NinjaScriptProperty]
        [Range(0, 10000)]
        [Display(Name = "Time exit: after (minutes from entry; 0 = off)", GroupName = "07 - Exits", Order = 0)]
        public int TimeExitMinutes { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Time exit: unless the best move reached (% of entry price, NATR; 0 = always exit)", Description = "At 7000: 0.1 = 7 points, 0.2 = 14 points.", GroupName = "07 - Exits", Order = 1)]
        public double TimeExitMinNATR { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Histogram exit: at % of its largest bar (0 = off)", Description = "Exit when the histogram of the trade's MACD shrinks to this % of its largest bar since the real zero cross, or crosses zero against the trade. Checked at chart-bar closes.", GroupName = "07 - Exits", Order = 3)]
        public double HistExitPct { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Histogram exit: on", Description = "Turns the histogram exit on or off.", GroupName = "07 - Exits", Order = 2)]
        public bool EnableHistExit { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "MACD slope exit: on", Description = "Exit when the slope of the trade's MACD line (not the histogram), in the trade's direction, falls below the value below. Checked at chart-bar closes; filled at the next 1m open.", GroupName = "07 - Exits", Order = 4)]
        public bool EnableSlopeExit { get; set; }

        [NinjaScriptProperty]
        [Range(-1000.0, 1000.0)]
        [Display(Name = "MACD slope exit: when the slope is below (% of ATR per bar)", Description = "Slope = (MACD line now - MACD line n bars ago) / n, in % of the area ATR, positive in the trade's direction. 0 = exit when the MACD line stops rising (long) or falling (short); a positive value exits earlier, a negative value later.", GroupName = "07 - Exits", Order = 5)]
        public double SlopeExitValue { get; set; }

        [NinjaScriptProperty]
        [Range(1, 100)]
        [Display(Name = "MACD slope exit: slope over (chart bars)", Description = "1 = compare with the previous bar; more bars smooth the slope.", GroupName = "07 - Exits", Order = 6)]
        public int SlopeExitBars { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Partial sale 1: sell (% of the contracts; 0 = off)", GroupName = "07 - Exits", Order = 7)]
        public double Partial1Percent { get; set; }

        [NinjaScriptProperty]
        [Range(0.001, 10.0)]
        [Display(Name = "Partial sale 1: at (NATR in profit, % of the entry price)", Description = "0.17 = 12 points at 7050.", GroupName = "07 - Exits", Order = 8)]
        public double Partial1NATR { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Partial sale 2: sell (% of the contracts; 0 = off)", GroupName = "07 - Exits", Order = 9)]
        public double Partial2Percent { get; set; }

        [NinjaScriptProperty]
        [Range(0.001, 10.0)]
        [Display(Name = "Partial sale 2: at (NATR in profit, % of the entry price)", Description = "0.34 = 24 points at 7050.", GroupName = "07 - Exits", Order = 10)]
        public double Partial2NATR { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 10.0)]
        [Display(Name = "Stop loss: at (NATR against, % of the entry price; 0 = off)", Description = "A stop order this % of the entry price against the trade, e.g. 0.3 = 21 points at 7050. Placed when the entry fills; after a partial sale it covers the contracts left.", GroupName = "07 - Exits", Order = 11)]
        public double StopNATR { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Hand over when the next timeframe's", Description = "HistogramRising: its histogram is higher than one bar of that timeframe ago. HistogramAbovePeak: its histogram is on the trade's side and above the % below of its largest bar since the zero cross. MacdLineRising: its MACD line is higher than one bar of that timeframe ago. All in the trade's direction.", GroupName = "07b - Exits: hand over to higher timeframes", Order = 0)]
        public DornellHandover HandoverCondition { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Hand over only when the SMAs are stacked", Description = "Long: 15m SMA above 1h SMA above 4h SMA (short: below / below), from completed bars, at the moment of the hand-over. Uses the SMA lengths of 08.", GroupName = "07b - Exits: hand over to higher timeframes", Order = 2)]
        public bool HandoverSMAStacked { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "HistogramAbovePeak: above (% of its peak)", Description = "Only for HistogramAbovePeak. Keep it above that timeframe's histogram exit %, or the trade may exit on the next bar.", GroupName = "07b - Exits: hand over to higher timeframes", Order = 1)]
        public double HandoverPeakPct { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "1h: hand over to it", Description = "When the current exit level's exit is due and the 1h histogram (MACD 20/144/20 on the chart bars) passes the hand-over condition (and the SMA stack, if on), keep the trade; from then on only the 1h histogram exit counts.", GroupName = "07b - Exits: hand over to higher timeframes", Order = 3)]
        public bool Htf1hOn { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "1h histogram exit: at % of its largest bar (0 = off)", Description = "Like the histogram exit in 07, for the 1h MACD.", GroupName = "07b - Exits: hand over to higher timeframes", Order = 4)]
        public double Htf1hHistExitPct { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "4h: hand over to it", Description = "When the current exit level's exit is due and the 4h histogram (MACD 80/576/80 on the chart bars) passes the hand-over condition (and the SMA stack, if on), keep the trade; from then on only the 4h histogram exit counts.", GroupName = "07b - Exits: hand over to higher timeframes", Order = 6)]
        public bool Htf4hOn { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "4h histogram exit: at % of its largest bar (0 = off)", Description = "Like the histogram exit in 07, for the 4h MACD.", GroupName = "07b - Exits: hand over to higher timeframes", Order = 7)]
        public double Htf4hHistExitPct { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "1h stop: at the hand-over, k x 1h ATR from the price (0 = keep the stop)", Description = "When the trade is handed over to 1h, the stop moves to the chart-bar close minus (long) / plus (short) this many ATRs of the real 1h series (length: hand-over stop ATR length). It may be wider than the stop before, unless 'never widen' is on.", GroupName = "07b - Exits: hand over to higher timeframes", Order = 5)]
        public double Htf1hStopATR { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "4h stop: at the hand-over, k x 4h ATR from the price (0 = keep the stop)", Description = "When the trade is handed over to 4h, the stop moves to the chart-bar close minus (long) / plus (short) this many ATRs of the real 4h series (length: hand-over stop ATR length). It may be wider than the stop before, unless 'never widen' is on.", GroupName = "07b - Exits: hand over to higher timeframes", Order = 8)]
        public double Htf4hStopATR { get; set; }

        [NinjaScriptProperty]
        [Range(1, 200)]
        [Display(Name = "Hand-over stop: ATR length (bars of that timeframe)", GroupName = "07b - Exits: hand over to higher timeframes", Order = 9)]
        public int HandoverStopATRPeriod { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Hand-over stop: trailing", Description = "After a hand-over, the stop follows the best chart-bar close since the hand-over at the same k x ATR distance; it only moves in the trade's favour.", GroupName = "07b - Exits: hand over to higher timeframes", Order = 10)]
        public bool HandoverStopTrailing { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Hand-over stop: never widen", Description = "On: a hand-over only moves the stop when the new one is tighter than the current one. Off: the higher timeframe gets its full ATR room, also when that is wider.", GroupName = "07b - Exits: hand over to higher timeframes", Order = 11)]
        public bool HandoverStopNeverWiden { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Add contracts at the hand-over to 1h", Description = "When the trade is handed over to 1h, buy (long) / sell (short) the number of contracts below at market, once per trade. They exit with the rest of the trade; their stop is at the trade's entry price, or the trade's stop when that is tighter (it follows the trailing hand-over stop).", GroupName = "07b - Exits: hand over to higher timeframes", Order = 12)]
        public bool AddOnHandover { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "Add contracts: how many", GroupName = "07b - Exits: hand over to higher timeframes", Order = 13)]
        public int AddContracts { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "Chart SMA: length", GroupName = "08 - Moving averages", Order = 0)]
        public int SMAChartPeriod { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Chart SMA: show", GroupName = "08 - Moving averages", Order = 1)]
        public bool ShowSMAChart { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "15m SMA: length", GroupName = "08 - Moving averages", Order = 2)]
        public int SMA15mPeriod { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "15m SMA: show", GroupName = "08 - Moving averages", Order = 3)]
        public bool ShowSMA15m { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "1h SMA: length", GroupName = "08 - Moving averages", Order = 4)]
        public int SMA1hPeriod { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "1h SMA: show", GroupName = "08 - Moving averages", Order = 5)]
        public bool ShowSMA1h { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "4h SMA: length", GroupName = "08 - Moving averages", Order = 6)]
        public int SMA4hPeriod { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "4h SMA: show", GroupName = "08 - Moving averages", Order = 7)]
        public bool ShowSMA4h { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show momentum shading", GroupName = "09 - Chart display", Order = 0)]
        public bool ShowShading { get; set; }

        [NinjaScriptProperty]
        [Range(0, 100)]
        [Display(Name = "Shading opacity (%)", GroupName = "09 - Chart display", Order = 1)]
        public int ShadingOpacity { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show momentum labels", GroupName = "09 - Chart display", Order = 2)]
        public bool ShowLabels { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show rejected entries", GroupName = "09 - Chart display", Order = 3)]
        public bool ShowRejected { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show info box", GroupName = "09 - Chart display", Order = 4)]
        public bool ShowInfo { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Export trades and trade paths (CSV)", GroupName = "10 - Research export", Order = 0)]
        public bool EnableExport { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Export folder (empty = Documents\\NinjaTrader 8\\Research)", GroupName = "10 - Research export", Order = 1)]
        public string ExportFolder { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Make trade-path chart when done (runs Python)", GroupName = "10 - Research export", Order = 2)]
        public bool RunPythonChart { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Python (python.exe)", GroupName = "10 - Research export", Order = 3)]
        public string PythonExe { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Chart script (Dornell_Trade_Paths.py)", GroupName = "10 - Research export", Order = 4)]
        public string PythonScript { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Chart options (e.g. --max-minutes 180 --type Area)", GroupName = "10 - Research export", Order = 5)]
        public string PythonArgs { get; set; }

        [NinjaScriptProperty]
        [Range(1, 200)]
        [Display(Name = "Chart SMA slope at entry: over (chart bars)", GroupName = "10 - Research export", Order = 6)]
        public int SlopeBars { get; set; }

        // Used only by the optimizer fitness "Dornell: best within limits"
        // (OptimizationFitnesses/DornellLimits.cs); they do not change trading.
        [NinjaScriptProperty]
        [Display(Name = "Rank by", GroupName = "11 - Optimizer limits", Order = 0)]
        public DornellOptimizeTarget OptTarget { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 1.0)]
        [Display(Name = "Minimum R squared (0 to 1; 0 = off)", GroupName = "11 - Optimizer limits", Order = 1)]
        public double OptMinR2 { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Maximum probability (%; lower = less likely chance; 100 = off)", GroupName = "11 - Optimizer limits", Order = 2)]
        public double OptMaxProbability { get; set; }

        [NinjaScriptProperty]
        [Range(0, 100000)]
        [Display(Name = "Minimum number of trades (0 = off)", GroupName = "11 - Optimizer limits", Order = 3)]
        public int OptMinTrades { get; set; }
        #endregion
    }
}
