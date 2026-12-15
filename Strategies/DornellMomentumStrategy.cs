#region Using declarations
using System;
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
    // Momentum (known at each chart-bar close) is measured separately, with the same rules, for
    // three MACDs of the chart bars: the main MACD (lengths in the settings; shown as background
    // shading), 10/72/10 and 20/144/20. Each MACD has its own start area and fade.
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
    //   Optional (AreaFromTurn): the area is measured from the last low instead of zero. Long side:
    //   the zero line is the lowest histogram bar of the latest stretch below zero, so the area
    //   starts when the histogram turns up, even below zero, and keeps counting through the zero
    //   cross. A new low, or a new stretch below zero, moves the line and resets the area to 0.
    //   Short side the mirror (the highest bar of the latest stretch above zero). Momentum then
    //   ends when that side's line resets, when the other side's momentum starts, or by EndHist as
    //   usual: measured on the real histogram once it is on the momentum's side of zero (largest
    //   bar since the real zero cross).
    //   The indicator DornellPPOMACD shows the main MACD's signal with AreaInATR on and its other
    //   end rules off (EndStopATR 0, EndStopNATR 0, EndBelow 0); keep the rules identical.
    //
    // Entries (one position at a time; the order goes to the 1m series and fills at the next 1m
    // bar open):
    //   Area entry (one per MACD, each can be switched on): once per momentum, in its direction,
    //     on the first chart-bar close from its start on which the strategy is flat. If several
    //     are due on the same bar, the faster MACD's is taken. A start area of 0 starts the momentum
    //     on the zero-cross bar itself. Start window (AreaStartMaxBars, 0 = off): the start area
    //     must be reached within that many chart bars of the cross (1 = on the cross bar; with
    //     AreaFromTurn: of the low/high), otherwise that stretch has no momentum (label
    //     "area x/start in n bars"). Minimum entry area (AreaEntryMinArea,
    //     0 = off): when the area on that bar is below it, that momentum is skipped (label
    //     "area x<min"), so only momentum that passes the start with a strong bar is traded.
    //   ROC entry (main MACD, on or off; an alternative or an addition to the area entries):
    //     after each zero cross of the main MACD histogram, at each chart-bar close from the bar
    //     after the cross up to RocWindowBars bars after it: enter in the cross's direction when
    //     price moved at least RocMinPct % of price in that direction over the last RocBars bars
    //     ((close - close RocBars bars ago) / close RocBars bars ago x 100). Once per cross; while
    //     in a trade it keeps checking until the window ends.
    //   3m MACD timing (all entries, on or off): an entry that passed its filters is not sent at
    //     once. At each 3m bar close it waits for a turn of the histogram of the MACD of 3-minute
    //     bars (main MACD lengths). Long: the histogram crosses above 0, or it is above 0, has
    //     fallen for at least Macd3mDipBars bars in a row and now rises. Short the mirror. Then it
    //     enters (at market, or with the pullback entry from that 3m close). Not within
    //     Macd3mValidBars chart bars: no trade (label "no 3m").
    //     No other entry is taken while it waits.
    //   Pullback entry (all entries; EntryPullbackATR 0 = at market): instead of a market order, a
    //     limit order EntryPullbackATR x ATR(14) of the chart bars below (long) / above (short) the
    //     close of the bar that triggered the entry, valid for EntryPullbackBars chart bars. Not
    //     filled by then: cancelled, no trade (label "no pullback").
    //   Long and short trades can each be switched off.
    //   Entry hours (all entries; EntryFrom = EntryTo = always): entries only when decided on a chart
    //     bar closing from EntryFrom up to (not including) EntryTo, chart time, HHMM; may span
    //     midnight (e.g. 2200 to 0100). Open trades are not affected.
    //   SMA filter (all entries): long only when the 15m SMA is above the 1h SMA and/or the 4h SMA,
    //     short only when it is below.
    //   SMA duration filter (all entries; 1h and 4h each 0 = off): no long when the 15m SMA has been
    //     below the 1h (4h) SMA for more than SMA1hMaxBars (SMA4hMaxBars) 15m bars in a row; no
    //     short when it has been above for that long. A short dip to the wrong side is allowed.
    //   NATR filters 1 and 2: no entry when NATR = ATR / close x 100 (% of price) of the chart
    //     bars, each filter with its own ATR length, is below its minimum or above its maximum
    //     (0 = off). Filter 2 can look back: it checks ATRFilter2Windows windows, the first at the
    //     last closed chart bar and each next one ATRFilter2Interval bars further back (4 windows,
    //     interval 2 = 0, 2, 4 and 6 bars back). Every window must pass.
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
    //   histogram exit  (HistExitPct, 0 = off) at a chart-bar close, when the histogram of the
    //                   trade's MACD, on the trade's side of zero, is at most HistExitPct % of its
    //                   largest bar since the real zero cross, or has crossed zero against the
    //                   trade (only after it has been on the trade's side during the trade, so a
    //                   trade entered below zero with AreaFromTurn is not exited before the cross);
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
    public class DornellMomentumStrategy : Strategy
    {
        private const int MinuteSeries = 4;         // BarsArray[4]: orders and the time exit
        private const int ResearchATRPeriod = 14;   // ATR of the research export (atr_entry etc.)

        private ATR areaAtr;                // ATR the area is measured in
        private ATR natr1Atr, natr2Atr;     // ATRs of the two NATR filters, each with its own length
        private ATR atr;                    // research export only
        private SMA atrAverage;             // 100-bar average of that ATR, research export only
        private SMA[] tfSma;                // chart bars, 15m, 1h, 4h
        private const int Series3m = 5;     // BarsArray[5]: 3-minute bars, for the 3m MACD timing
        // 3m MACD timing: the entry waiting for the 3m signal (waitDir 0 = none).
        private int waitDir;
        private MacdArea waitMacd;
        private string waitType;
        private DateTime waitUntil;
        private MACD macd3m;
        private MacdArea areaMain, areaMid, areaSlow;   // main MACD, 10/72/10 and 20/144/20
        private bool valid;
        private Brush upShade, downShade;

        // The trade (reset when the position goes flat).
        private int tradeNumber;
        private string activeSignal;        // unique entry name per trade
        private string activeEntry;         // entry type: Area, Area72 or Area144
        private MacdArea activeMacd;        // the MACD of the trade's entry
        private int tradeDir;               // +1 long, -1 short
        private bool entryPending, exitPending;
        private Order entryOrder;           // the working entry order (limit order of a pullback entry)
        private int entryDeadline;          // chart bar at whose close an unfilled pullback entry is cancelled
        private bool histExitDue;           // the histogram exit is due (done on the next 1m bar)
        private bool tradeSawSide;          // the trade's MACD histogram has been on the trade's side
        private bool rocDone;               // the ROC entry of the current main MACD cross is decided
        private string rocSkip;             // why it was not taken yet ("in trade"), or null
        // 15m bars in a row the 15m SMA has been below / above the 1h and 4h SMA (SMA duration filter).
        private int below1h, above1h, below4h, above4h;
        private double rocBest;             // the largest ROC in the cross's direction in the window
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
        private int ctx3mRise = -1;                     // 3m histogram: bars in a row rising in the trade's direction
        private bool ctx3mSide;                         // 3m histogram on the trade's side of zero
        // Higher-timeframe structure at entry, in ATR and signed so + = in the trade's favour.
        private double ctx15v1h, ctx15v4h, ctxClose1h, ctxClose4h, ctxSlope1h, ctxSlope4h, ctxRange1d;
        // Written to Parameters.csv so the dashboard shows when trading logic changed between
        // runs. Change it whenever entries, exits or the momentum signal change.
        private const string CodeVersion = "2026-12-15 v2 1h rising";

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
                AreaMidStart = AreaSlowStart = 65;
                AreaMidHalfLife = AreaSlowHalfLife = 4;
                AreaDeduct = true;
                AreaFromTurn = false;
                AreaStartMaxBars = 0;
                EndHist = 10;

                Contracts = 1;
                EnableLongs = EnableShorts = true;
                EnableAreaEntries = true;
                EnableMidEntries = EnableSlowEntries = false;
                EnableRocEntry = false;
                RocBars = 3; RocMinPct = 0.1; RocWindowBars = 3;
                EntryPullbackATR = 0; EntryPullbackBars = 2;

                ATRFilterPeriod = 10; MinNATR = MaxNATR = 0;
                ATRFilter2Period = 4; MinNATR2 = MaxNATR2 = 0;
                ATRFilter2Windows = 1; ATRFilter2Interval = 1;
                AreaSMA1h = AreaSMA4h = AreaSMA1hRising = false;
                SMA1hMaxBars = SMA4hMaxBars = 0;
                EnableMacd3mTiming = false; Macd3mDipBars = 2; Macd3mValidBars = 2;
                AreaEntryMinArea = 0; EntryFrom = EntryTo = 0;
                TimeExitMinutes = 90;
                TimeExitMinNATR = 0.1;
                HistExitPct = 0;
                Partial1Percent = Partial2Percent = 0;
                Partial1NATR = 0.17; Partial2NATR = 0.34;
                StopNATR = 0;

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
                AddDataSeries(BarsPeriodType.Minute, 3);    // BarsArray[5]: the 3m MACD timing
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

                areaAtr = ATR(AreaATRPeriod);
                natr1Atr = ATR(ATRFilterPeriod);
                natr2Atr = ATR(ATRFilter2Period);
                atr = ATR(ResearchATRPeriod);
                atrAverage = SMA(atr, 100);
                macd3m = MACD(BarsArray[Series3m], MACDFast, MACDSlow, MACDSmooth);
                tfSma = new SMA[] { SMA(BarsArray[0], SMAChartPeriod), SMA(BarsArray[1], SMA15mPeriod),
                    SMA(BarsArray[2], SMA1hPeriod), SMA(BarsArray[3], SMA4hPeriod) };
                areaMain = NewArea("Area", MACDFast, MACDSlow, MACDSmooth, AreaStart, AreaHalfLife);
                areaMid = NewArea("Area72", 10, 72, 10, AreaMidStart, AreaMidHalfLife);
                areaSlow = NewArea("Area144", 20, 144, 20, AreaSlowStart, AreaSlowHalfLife);
                tradeNumber = 0;
                below1h = above1h = below4h = above4h = 0;
                rocDone = false; rocSkip = null;
                waitDir = 0; waitMacd = null; waitType = null;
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
            if (BarsInProgress == Series3m) { CheckMacd3mTiming(); return; }
            if (BarsInProgress != 0) return;
            PlotTimeframeSMAs();
            UpdateArea(areaMain);
            UpdateArea(areaMid);
            UpdateArea(areaSlow);
            UpdateMomentum(areaMain);
            UpdateMomentum(areaMid);
            UpdateMomentum(areaSlow);
            CheckHistExit();
            CheckPullbackEntry();
            ProcessAreaEntry(areaMain, EnableAreaEntries);
            ProcessAreaEntry(areaMid, EnableMidEntries);
            ProcessAreaEntry(areaSlow, EnableSlowEntries);
            ProcessRocEntry();

            if (areaMain.State != 0 && ShowShading && ShadingOpacity > 0)
                BackBrush = areaMain.State > 0 ? upShade : downShade;
            if (ShowInfo && ChartControl != null && (State == State.Realtime || CurrentBar >= Count - 2)) DrawInfo();
        }

        // ---- Momentum ---------------------------------------------------------------

        // One MACD: its area since the histogram last crossed zero, and its momentum.
        private class MacdArea
        {
            public MACD Macd;
            public string Name;                 // e.g. "MACD 10/72/10"
            public string Entry;                // its area entry: Area, Area72 or Area144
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
            public TurnSide Up = new TurnSide(1), Down = new TurnSide(-1);   // AreaFromTurn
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

        // Area measured from the last low (up side) or high (down side) instead of zero (AreaFromTurn).
        // Up side: the line is the lowest histogram bar of the latest stretch below zero; down side: the
        // highest bar of the latest stretch above zero. A new stretch, or a new low/high, moves the line
        // and resets the area to 0; the zero cross itself does not. Each bar adds its height above the
        // line, with fade and deduct as in the normal area.
        private class TurnSide
        {
            public readonly int Dir;            // +1 up, -1 down
            public bool HasLine;                // the histogram has been on the far side of zero at least once
            public double Line;                 // the line, in the side's direction (0 or below)
            public double Area, AreaMax;        // area above the line since it was set; its largest value
            public double Prev;                 // the last bar's height above the line
            public int Age = -1;                // bars since the line was set (-1 = the bar it was set on)
            public bool Over;                   // this side's momentum has ended until the line resets
            public bool JustReset, NewStretch;  // on this bar: the line was reset; because of a zero cross

            public TurnSide(int dir) { Dir = dir; }

            public void Update(double hist, double prevHist, double halfLife, bool deduct)
            {
                double h = Dir * hist, p = Dir * prevHist;
                NewStretch = h < 0 && !(p < 0);
                JustReset = h < 0 && (NewStretch || !HasLine || h < Line);
                if (JustReset)
                {
                    Line = h;
                    HasLine = true;
                    Area = AreaMax = Prev = 0;
                    Age = -1;
                    Over = false;
                    return;
                }
                if (!HasLine) return;
                double height = h - Line;
                Age++;
                double size = height * (halfLife > 0 ? Math.Pow(0.5, Age / halfLife) : 1);
                Area += deduct && height < Prev ? -size : size;
                AreaMax = Math.Max(AreaMax, Area);
                    Prev = height;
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
            double hist = m.Macd.Diff[0] / unit, prev = m.Hist;
            m.Update(hist, AreaDeduct);
            if (AreaFromTurn)
            {
                m.Up.Update(hist, prev, m.HalfLife, AreaDeduct);
                m.Down.Update(hist, prev, m.HalfLife, AreaDeduct);
            }
            if (m.CrossAge == 0)    // a new stretch starts: label the one that just ended
            {
                if (m.StretchDir != 0) LabelStretch(m);
                m.StretchDir = hist > 0 ? 1 : -1;
                m.StretchDone = false;
                m.StretchSkip = null;
                m.StretchArea = 0;
            }
            // Only the area reached within the start window counts for the "no entry" label.
            TurnSide own = m.StretchDir > 0 ? m.Up : m.Down;
            if (InStartWindow(AreaFromTurn ? own.Age + 2 : m.CrossAge + 1))
                m.StretchArea = Math.Max(m.StretchArea, AreaFromTurn ? own.Area : m.Area);
        }

        // Start window: bar number counted from the cross (1 = the cross bar; with AreaFromTurn from
        // the low/high) within AreaStartMaxBars, or always when that is 0.
        private bool InStartWindow(int barNumber) { return AreaStartMaxBars <= 0 || barNumber <= AreaStartMaxBars; }

        // At the end of a stretch without an entry or a rejection label: why there was no entry.
        private void LabelStretch(MacdArea m)
        {
            bool enabled = m == areaMain ? EnableAreaEntries : m == areaMid ? EnableMidEntries : EnableSlowEntries;
            if (m.StretchDone || !enabled || !DirectionOn(m.StretchDir)) return;
            DrawRejected(m.Entry, m.StretchDir, m.StretchSkip ?? string.Format("area {0:0}/{1:0}", m.StretchArea, m.Start)
                + (m.StretchSkip == null && AreaStartMaxBars > 0 ? " in " + AreaStartMaxBars + " bars" : ""), 1);
        }

        // Momentum ends on the cross to the other side, or when the histogram shrinks to EndHist %
        // of its largest bar since the cross (then not again until the next cross). It starts
        // once the area since the cross reaches the MACD's start area.
        private void UpdateMomentum(MacdArea m)
        {
            if (AreaFromTurn) { UpdateTurnMomentum(m); return; }
            if (m.State != 0 && m.State * m.Hist < 0) EndMomentum(m, "MACD cross");
            if (m.State != 0 && Math.Abs(m.Hist) <= m.HistMax * EndHist / 100)
            {
                EndMomentum(m, "smaller histogram");
                m.Over = true;
            }
            if (m.State == 0 && !m.Over && m.Area >= m.Start && InStartWindow(m.CrossAge + 1))
            {
                m.State = m.Hist > 0 ? 1 : -1;
                m.Id++;
                m.Bar = CurrentBar;
            }
        }

        // AreaFromTurn: momentum of a side ends when its line resets (a zero cross against it, or a
        // new low/high), or by EndHist on the real histogram: once it is on the momentum's side of
        // zero, when it shrinks to EndHist % of its largest bar since the real zero cross (then
        // not again until the line resets). A side starts when its area reaches the start
        // area; that ends the other side's momentum (which then does not restart until its line
        // resets). If both sides could start, the larger area wins.
        private void UpdateTurnMomentum(MacdArea m)
        {
            if (m.State != 0)
            {
                TurnSide s = m.State > 0 ? m.Up : m.Down;
                if (s.JustReset) EndMomentum(m, s.NewStretch ? "MACD cross" : m.State > 0 ? "new low" : "new high");
                else if (m.State * m.Hist > 0 && Math.Abs(m.Hist) <= m.HistMax * EndHist / 100) { EndMomentum(m, "smaller histogram"); s.Over = true; }
            }
            TurnSide next = null;
            foreach (TurnSide s in new[] { m.Up, m.Down })
                if (s.Dir != m.State && !s.Over && s.HasLine && s.Area >= m.Start && InStartWindow(s.Age + 2) && (next == null || s.Area > next.Area)) next = s;
            if (next == null) return;
            if (m.State != 0)
            {
                (m.State > 0 ? m.Up : m.Down).Over = true;
                EndMomentum(m, "opposite momentum");
            }
            m.State = next.Dir;
            m.Id++;
            m.Bar = CurrentBar;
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
            double area = AreaFromTurn ? (m.State > 0 ? m.Up : m.Down).Area : m.Area;
            string reason = TimeRejection()
                ?? (AreaEntryMinArea > 0 && area < AreaEntryMinArea ? string.Format("area {0:0}<{1:0}", area, AreaEntryMinArea) : null)
                ?? SMARejection(m.State) ?? NATRRejection();
            if (reason != null) { DrawRejected(m.Entry, m.State, reason, 0); return; }
            StartEntry(m.State, m, m.Entry);
        }

        // Entry hours: the chart bar's close time (chart time zone) must be in [EntryFrom, EntryTo),
        // which may span midnight. Returns why an entry is rejected, or null.
        private string TimeRejection()
        {
            if (EntryFrom == EntryTo) return null;
            int t = Times[0][0].Hour * 100 + Times[0][0].Minute;
            bool allowed = EntryFrom < EntryTo ? t >= EntryFrom && t < EntryTo : t >= EntryFrom || t < EntryTo;
            return allowed ? null : "time";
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
            if (r == "1h SMA" && AreaSMA1hRising && SMA1hRising(direction)) r = null;
            return r ?? SMACheck(direction, false, AreaSMA4h) ?? SMADurationCheck(direction);
        }

        // The last completed 1h SMA is higher (long) / lower (short) than the one before it.
        private bool SMA1hRising(int direction)
        {
            return CurrentBars[2] >= SMA1hPeriod && direction * (tfSma[2][0] - tfSma[2][1]) > 0;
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

        // Bars in a row the 3m MACD histogram has risen (long) / fallen (short), up to 100; -1 when
        // there are not enough 3m bars.
        private int Macd3mRise(int direction)
        {
            int b = CurrentBars[Series3m], warmup = MACDSlow + MACDSmooth;
            if (b < warmup + 1) return -1;
            int n = 0;
            while (n < 100 && b - n - 1 >= warmup && direction * (macd3m.Diff[n] - macd3m.Diff[n + 1]) > 0) n++;
            return n;
        }

        // 3m MACD turn at the last closed 3m bar. Long: the histogram crosses above 0, or it stays
        // above 0, fell for at least Macd3mDipBars bars in a row and now rises. Short the mirror.
        private bool Macd3mTurn(int d)
        {
            int b = CurrentBars[Series3m], warmup = MACDSlow + MACDSmooth;
            if (b < warmup + 1) return false;
            double h0 = d * macd3m.Diff[0], h1 = d * macd3m.Diff[1];
            if (h0 <= h1 || h0 <= 0) return false;      // must rise, and end above 0
            if (h1 <= 0) return true;                   // the cross
            int dip = 0;                                // falls in a row above 0 before this bar
            while (dip < Macd3mDipBars && b - dip - 2 >= warmup
                   && d * macd3m.Diff[dip + 1] > 0 && d * macd3m.Diff[dip + 1] < d * macd3m.Diff[dip + 2]) dip++;
            return dip >= Macd3mDipBars;
        }

        // In a trade, an entry order working, or an entry waiting for the 3m signal.
        private bool Busy
        {
            get { return Position.MarketPosition != MarketPosition.Flat || entryPending || exitPending || waitDir != 0; }
        }

        // An entry that passed its filters: sent now, or with 3m MACD timing on, kept waiting for
        // the 3m signal for at most Macd3mValidBars chart bars.
        private void StartEntry(int direction, MacdArea m, string entryType)
        {
            if (!EnableMacd3mTiming) { SubmitEntry(direction, m, entryType); return; }
            waitDir = direction;
            waitMacd = m;
            waitType = entryType;
            int minutes = BarsPeriod.BarsPeriodType == BarsPeriodType.Minute ? BarsPeriod.Value : 15;
            waitUntil = Time[0].AddMinutes(Macd3mValidBars * minutes);
        }

        // At each 3m bar close: enter once the 3m histogram is on the entry's side of zero and has
        // turned (Macd3mTurn); give up after waitUntil.
        private void CheckMacd3mTiming()
        {
            if (waitDir == 0) return;
            if (Position.MarketPosition != MarketPosition.Flat || entryPending || exitPending) { waitDir = 0; return; }
            int d = waitDir;
            // A 3m bar after waitUntil (e.g. the next session) never enters.
            if (Time[0] <= waitUntil && Macd3mTurn(d))
            {
                waitDir = 0;
                SubmitEntry(d, waitMacd, waitType);
                return;
            }
            if (Time[0] >= waitUntil)
            {
                waitDir = 0;
                if (ShowRejected && ChartControl != null)
                    Draw.Text(this, "DM_No3m_" + waitType + d + "_" + CurrentBars[0], false, waitType + (d > 0 ? " long x no 3m" : " short x no 3m"),
                        Times[0][0], d > 0 ? Lows[0][0] : Highs[0][0], d > 0 ? -15 : 15, Brushes.Gray,
                        new SimpleFont("Arial", 9), System.Windows.TextAlignment.Center, Brushes.Transparent, Brushes.Transparent, 0);
            }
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
            Draw.Text(this, "DM_Rejected_" + entry + direction + "_" + (CurrentBar - barsAgo), false,
                entry + (direction > 0 ? " long x " : " short x ") + reason, barsAgo,
                direction > 0 ? Low[barsAgo] : High[barsAgo], direction > 0 ? -15 : 15, Brushes.Gray,
                new SimpleFont("Arial", 9), System.Windows.TextAlignment.Center,
                Brushes.Transparent, Brushes.Transparent, 0);
        }

        // The order goes to the 1m series and fills at the next 1m bar open. Each trade gets a
        // unique name.
        // ROC entry on the main MACD: from the bar after a zero cross up to RocWindowBars bars after
        // it, enter in the cross's direction once price moved at least RocMinPct % over the last
        // RocBars bars. Once per cross. A label tells why there was no entry.
        private void ProcessRocEntry()
        {
            MacdArea m = areaMain;
            if (m.CrossAge == 0) { rocDone = false; rocSkip = null; rocBest = double.NegativeInfinity; }
            if (!EnableRocEntry || rocDone || m.CrossAge < 1 || m.CrossAge > RocWindowBars || CurrentBar < RocBars) return;
            int d = m.Hist > 0 ? 1 : -1;
            if (!DirectionOn(d)) { rocDone = true; return; }
            double then = Close[RocBars];
            double roc = then > 0 ? d * (Close[0] - then) / then * 100 : double.NaN;
            if (!double.IsNaN(roc)) rocBest = Math.Max(rocBest, roc);
            if (roc >= RocMinPct)
            {
                if (!Busy)
                {
                    rocDone = true;
                    string reason = TimeRejection() ?? SMARejection(d) ?? NATRRejection();
                    if (reason != null) DrawRejected("Roc", d, reason, 0);
                    else StartEntry(d, m, "Roc");
                    return;
                }
                rocSkip = "in trade";
            }
            if (m.CrossAge == RocWindowBars)
            {
                rocDone = true;
                DrawRejected("Roc", d, rocSkip ?? string.Format("ROC {0:0.00}/{1:0.00}%", rocBest, RocMinPct), 0);
            }
        }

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
            // Close[0]: the chart close, or with 3m MACD timing the 3m close of the signal.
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

        // Histogram exit, at each chart-bar close. The exit itself is done on the 1m bar that
        // closes with this chart bar (processed after it), and fills at the next 1m open.
        private void CheckHistExit()
        {
            if (HistExitPct <= 0 || activeMacd == null || Position.MarketPosition == MarketPosition.Flat
                || exitPending || entryTime == DateTime.MinValue) return;
            double h = tradeDir * activeMacd.Hist;
            if (h > 0)
            {
                tradeSawSide = true;
                if (h <= activeMacd.HistMax * HistExitPct / 100) histExitDue = true;
            }
            else if (tradeSawSide) histExitDue = true;
        }

        // Exits on each 1m bar close; the market exit fills at the next 1m open.
        private void ManagePosition()
        {
            if (Position.MarketPosition == MarketPosition.Flat || exitPending
                || entryTime == DateTime.MinValue || string.IsNullOrEmpty(activeSignal)) return;
            int b = MinuteSeries;
            bestPrice = tradeDir > 0 ? Math.Max(bestPrice, Highs[b][0]) : Math.Min(bestPrice, Lows[b][0]);
            if (histExitDue) ExitNow("HistExit");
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
            if (Position.MarketPosition == MarketPosition.Long) ExitLong(MinuteSeries, Position.Quantity, name, activeSignal);
            else ExitShort(MinuteSeries, Position.Quantity, name, activeSignal);
        }

        private void ResetTrade()
        {
            exitPending = histExitDue = tradeSawSide = false;
            if (partialOrders != null) partialOrders[0] = partialOrders[1] = null;   // cancelled before, when flat
            stopOrder = null;
            currentStop = double.NaN;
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
            ctx3mRise = -1;
            ctx3mSide = false;
            ctx15v1h = ctx15v4h = ctxClose1h = ctxClose4h = ctxSlope1h = ctxSlope4h = ctxRange1d = double.NaN;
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
            else if (entryTime != DateTime.MinValue && (action == OrderAction.Sell || action == OrderAction.BuyToCover))
            {
                // Any closing fill of the open trade (partial sale, market exit, session close).
                exportExitQty += quantity;
                exportExitValue += price * quantity;
                exportExitTime = time;
                exportExitName = execution.Order.Name;
                // After a partial sale the stop covers only the contracts that are left.
                int left = (int)(exportEntryQty - exportExitQty);
                if ((exportExitName == PartialName(0) || exportExitName == PartialName(1))
                    && left > 0 && !exitPending && stopOrder != null) SubmitStop(left);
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
            // A market exit that was not filled may be tried again.
            if ((order.Name == "TimeExit" || order.Name == "HistExit") && (orderState == OrderState.Cancelled || orderState == OrderState.Rejected))
                exitPending = false;
        }

        // Whatever closed the position (stop, market exit, session close), start clean.
        protected override void OnPositionUpdate(Position position, double averagePrice, int quantity, MarketPosition marketPosition)
        {
            if (marketPosition == MarketPosition.Flat) { CancelPartials(); CancelStop(); ExportTrade(); ResetTrade(); }
        }

        // ---- Research export -------------------------------------------------------

        // Conditions at the entry decision, from completed chart bars only.
        private void RecordEntryContext(int direction)
        {
            TurnSide side = direction > 0 ? activeMacd.Up : activeMacd.Down;
            ctxArea = AreaFromTurn ? side.Area : activeMacd.Area;
            ctxCrossAge = AreaFromTurn ? side.Age : activeMacd.CrossAge;   // AreaFromTurn: bars since the low/high
            double a = CurrentBars[0] >= ResearchATRPeriod ? atr[0] : double.NaN;
            ctxSmaDistAtr = a > 0 && CurrentBars[0] >= SMAChartPeriod - 1 ? (Closes[0][0] - tfSma[0][0]) / a : double.NaN;
            ctxAtrRatio = a > 0 && CurrentBars[0] >= ResearchATRPeriod + 100 && atrAverage[0] > 0 ? a / atrAverage[0] : double.NaN;
            ctxStack = SMACheck(direction, true, true) == null;
            ctxAgainst1h = direction > 0 ? below1h : above1h;
            ctxAgainst4h = direction > 0 ? below4h : above4h;
            ctx3mRise = Macd3mRise(direction);
            ctx3mSide = ctx3mRise >= 0 && direction * macd3m.Diff[0] > 0;
            ctxSlope = CurrentBars[0] >= SMAChartPeriod - 1 + SlopeBars
                ? (tfSma[0][0] - tfSma[0][SlopeBars]) / SlopeBars : double.NaN;
            ctxNatr1 = CurrentBars[0] >= ATRFilterPeriod ? NATR(natr1Atr, 0) : double.NaN;
            ctxNatr2 = CurrentBars[0] >= ATRFilter2Period ? NATR(natr2Atr, 0) : double.NaN;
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
                    "trade_id,signal,entry_type,direction,entry_time,entry_price,exit_time,exit_price,exit_reason,points,currency,mfe_points,mae_points,minutes,bars,contracts,atr_entry,area_atr_pct,bars_since_cross,sma_dist_atr,sma_stack,atr_ratio,sma_slope_pts,atr_f1_natr,atr_f2_natr,sma_against_1h_bars,sma_against_4h_bars,macd3m_on_side,macd3m_rise_bars,sma15_1h_atr,sma15_4h_atr,close_1h_atr,close_4h_atr,slope_1h_atr,slope_4h_atr,range_1d_pos");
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
                    exportExitName == PartialName(0) ? "Partial sale 1" : exportExitName == PartialName(1) ? "Partial sale 2" : exportExitName == StopName ? "Stop loss" : exportExitName, points,
                    points * exportEntryQty * Instrument.MasterInstrument.PointValue,
                    Math.Max(exportMfe, points), Math.Min(exportMae, points),
                    (exportExitTime - entryTime).TotalMinutes, exportBars, (int)exportEntryQty, exportEntryAtr,
                    ctxArea, ctxCrossAge, ctxSmaDistAtr, ctxStack, ctxAtrRatio, ctxSlope, ctxNatr1, ctxNatr2, ctxAgainst1h, ctxAgainst4h, ctx3mSide, ctx3mRise,
                    ctx15v1h, ctx15v4h, ctxClose1h, ctxClose4h, ctxSlope1h, ctxSlope4h, ctxRange1d);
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
                + AreaInfo(areaMain) + AreaInfo(areaMid) + AreaInfo(areaSlow)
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
            if (AreaFromTurn)
                return string.Format("\n{0}: momentum {1}, area up {2:0.0} (from low {3:0.0}), down {4:0.0} (from high {5:0.0}), starts at {6:0.0}",
                    m.Name, m.State > 0 ? "UP" : m.State < 0 ? "DOWN" : "none", m.Up.Area, m.Up.Line, m.Down.Area, -m.Down.Line, m.Start);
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
        [Display(Name = "All MACDs: ATR length of the area (chart bars)", Description = "The area is measured in % of this ATR.", GroupName = "02 - Momentum start", Order = 0)]
        public int AreaATRPeriod { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 10000.0)]
        [Display(Name = "Main MACD: start when the area reaches (% of ATR; 0 = at the zero cross)", Description = "0: the momentum starts on the bar the histogram crosses zero (with AreaFromTurn: once its side has a line). Use the minimum entry area in 04 - Entries to require a strong first bar.", GroupName = "02 - Momentum start", Order = 1)]
        public double AreaStart { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 1000.0)]
        [Display(Name = "Main MACD: fade, bars until a bar counts half (0 = off)", GroupName = "02 - Momentum start", Order = 2)]
        public double AreaHalfLife { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 10000.0)]
        [Display(Name = "MACD 10/72/10: start when the area reaches (% of ATR; 0 = at the zero cross)", Description = "0: the momentum starts on the bar the histogram crosses zero (with AreaFromTurn: once its side has a line). Use the minimum entry area in 04 - Entries to require a strong first bar.", GroupName = "02 - Momentum start", Order = 3)]
        public double AreaMidStart { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 1000.0)]
        [Display(Name = "MACD 10/72/10: fade, bars until a bar counts half (0 = off)", GroupName = "02 - Momentum start", Order = 4)]
        public double AreaMidHalfLife { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 10000.0)]
        [Display(Name = "MACD 20/144/20: start when the area reaches (% of ATR; 0 = at the zero cross)", Description = "0: the momentum starts on the bar the histogram crosses zero (with AreaFromTurn: once its side has a line). Use the minimum entry area in 04 - Entries to require a strong first bar.", GroupName = "02 - Momentum start", Order = 5)]
        public double AreaSlowStart { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 1000.0)]
        [Display(Name = "MACD 20/144/20: fade, bars until a bar counts half (0 = off)", GroupName = "02 - Momentum start", Order = 6)]
        public double AreaSlowHalfLife { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "All MACDs: deduct bars where the histogram shrinks", GroupName = "02 - Momentum start", Order = 7)]
        public bool AreaDeduct { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "All MACDs: measure the area from the last low/high instead of zero", Description = "Long: the zero line is the lowest histogram bar below zero, so the area starts when the histogram turns up and keeps counting through the cross. A new low resets it. Short: the mirror. EndHist still uses the real histogram above (long) / below (short) zero.", GroupName = "02 - Momentum start", Order = 8)]
        public bool AreaFromTurn { get; set; }

        [NinjaScriptProperty]
        [Range(0, 1000)]
        [Display(Name = "All MACDs: start area must be reached within (chart bars from the cross; 1 = the cross bar; 0 = no limit)", Description = "Not reached within that many bars: no momentum for that stretch (no area entry, no shading). With AreaFromTurn counted from the low/high.", GroupName = "02 - Momentum start", Order = 9)]
        public int AreaStartMaxBars { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Histogram shrinks to % of its largest bar (0 = off)", GroupName = "03 - Momentum end", Order = 0)]
        public double EndHist { get; set; }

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
        [Display(Name = "Area entry: MACD 10/72/10", GroupName = "04 - Entries", Order = 4)]
        public bool EnableMidEntries { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Area entry: MACD 20/144/20", GroupName = "04 - Entries", Order = 5)]
        public bool EnableSlowEntries { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "ROC entry: main MACD cross", Description = "After a zero cross of the main MACD histogram, enter when price moved at least the ROC below over the ROC bars, checked from the bar after the cross for the window bars.", GroupName = "04 - Entries", Order = 6)]
        public bool EnableRocEntry { get; set; }

        [NinjaScriptProperty]
        [Range(1, 200)]
        [Display(Name = "ROC entry: rate of change over (chart bars)", GroupName = "04 - Entries", Order = 7)]
        public int RocBars { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "ROC entry: at least (% of price, in the cross's direction)", Description = "At 7000: 0.1 = 7 points.", GroupName = "04 - Entries", Order = 8)]
        public double RocMinPct { get; set; }

        [NinjaScriptProperty]
        [Range(1, 200)]
        [Display(Name = "ROC entry: keep checking for (chart bars after the cross)", GroupName = "04 - Entries", Order = 9)]
        public int RocWindowBars { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 10.0)]
        [Display(Name = "Pullback entry: limit order x ATR(14) from the trigger close (0 = at market)", Description = "Long: a limit order this many ATR below the close of the bar that triggered the entry; short: above. All entries.", GroupName = "04 - Entries", Order = 10)]
        public double EntryPullbackATR { get; set; }

        [NinjaScriptProperty]
        [Range(1, 100)]
        [Display(Name = "Pullback entry: valid for (chart bars)", Description = "Not filled within this many chart bars after the trigger: cancelled, no trade.", GroupName = "04 - Entries", Order = 11)]
        public int EntryPullbackBars { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "3m MACD timing: wait until the 3m histogram crosses 0, or turns after a dip on the trade's side of 0", Description = "MACD of 3-minute bars with the main MACD lengths, checked at each 3m bar close after the entry triggered. Long: crosses above 0, or above 0 it fell for n bars in a row and now rises. Short the mirror. All entries.", GroupName = "04 - Entries", Order = 12)]
        public bool EnableMacd3mTiming { get; set; }

        [NinjaScriptProperty]
        [Range(1, 100)]
        [Display(Name = "3m MACD timing: dip of at least (3m bars falling in a row, long / rising, short)", GroupName = "04 - Entries", Order = 13)]
        public int Macd3mDipBars { get; set; }

        [NinjaScriptProperty]
        [Range(1, 100)]
        [Display(Name = "3m MACD timing: valid for (chart bars; then no trade)", GroupName = "04 - Entries", Order = 14)]
        public int Macd3mValidBars { get; set; }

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
        [Display(Name = "Entries: 15m SMA above (long) / below (short) the 1h SMA", GroupName = "06 - SMA filter", Order = 0)]
        public bool AreaSMA1h { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "...or the 1h SMA rising (long) / falling (short)", Description = "With the 1h SMA filter on: also allow the entry when the last completed 1h SMA is higher (long) / lower (short) than the one before.", GroupName = "06 - SMA filter", Order = 1)]
        public bool AreaSMA1hRising { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Entries: 15m SMA above (long) / below (short) the 4h SMA", GroupName = "06 - SMA filter", Order = 2)]
        public bool AreaSMA4h { get; set; }

        [NinjaScriptProperty]
        [Range(0, 10000)]
        [Display(Name = "Duration: no long (short) if the 15m SMA has been below (above) the 1h SMA for more than (15m bars; 0 = off)", Description = "No long when the 15m SMA has been below the 1h SMA for more than this many 15m bars in a row; short the mirror.", GroupName = "06 - SMA filter", Order = 3)]
        public int SMA1hMaxBars { get; set; }

        [NinjaScriptProperty]
        [Range(0, 10000)]
        [Display(Name = "Duration: no long (short) if the 15m SMA has been below (above) the 4h SMA for more than (15m bars; 0 = off)", Description = "No long when the 15m SMA has been below the 4h SMA for more than this many 15m bars in a row; short the mirror.", GroupName = "06 - SMA filter", Order = 4)]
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
        [Display(Name = "Histogram exit: at % of its largest bar (0 = off)", Description = "Exit when the histogram of the trade's MACD shrinks to this % of its largest bar since the real zero cross, or crosses zero against the trade. Checked at chart-bar closes.", GroupName = "07 - Exits", Order = 2)]
        public double HistExitPct { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Partial sale 1: sell (% of the contracts; 0 = off)", GroupName = "07 - Exits", Order = 3)]
        public double Partial1Percent { get; set; }

        [NinjaScriptProperty]
        [Range(0.001, 10.0)]
        [Display(Name = "Partial sale 1: at (NATR in profit, % of the entry price)", Description = "0.17 = 12 points at 7050.", GroupName = "07 - Exits", Order = 4)]
        public double Partial1NATR { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Partial sale 2: sell (% of the contracts; 0 = off)", GroupName = "07 - Exits", Order = 5)]
        public double Partial2Percent { get; set; }

        [NinjaScriptProperty]
        [Range(0.001, 10.0)]
        [Display(Name = "Partial sale 2: at (NATR in profit, % of the entry price)", Description = "0.34 = 24 points at 7050.", GroupName = "07 - Exits", Order = 6)]
        public double Partial2NATR { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 10.0)]
        [Display(Name = "Stop loss: at (NATR against, % of the entry price; 0 = off)", Description = "A stop order this % of the entry price against the trade, e.g. 0.3 = 21 points at 7050. Placed when the entry fills; after a partial sale it covers the contracts left.", GroupName = "07 - Exits", Order = 7)]
        public double StopNATR { get; set; }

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
