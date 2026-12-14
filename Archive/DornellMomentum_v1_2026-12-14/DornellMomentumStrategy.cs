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
    // Stop loss: fixed points, x ATR at entry, or exit when the momentum ends (no stop order).
    public enum DornellStopType { Points, ATR, MomentumEnd, NATR }

    // What the optimizer fitness "Dornell: best within limits" ranks by.
    public enum DornellOptimizeTarget { NetProfit, ProfitFactor }

    // Unit of an ATR filter: points; Relative = ATR / ATR over RelativeATRPeriod bars (1 = normal);
    // NATR = ATR / close x 100, in % of price.
    public enum DornellATRUnit { Points, Relative, NATR }

    // DornellMomentumStrategy: trades momentum measured with MACDs of the chart bars.
    //
    // Momentum (known at each bar close) is measured separately, with the same rules, for three
    // MACDs: the main MACD (lengths in the settings; shown as background shading), 10/72/10 and
    // 20/144/20. Each MACD has its own start area (AreaStart) and fade (AreaHalfLife):
    //   area     = sum of MACD histogram / Close x 10000 over the chart bars since the
    //              histogram last crossed zero, in basis points (0.01%) of price
    //   Optional (AreaInATR): histogram / ATR x 100 instead, so the area is in % of the ATR over
    //   AreaATRPeriod chart bars and adjusts to volatility. All area settings are then in % of ATR.
    //   Fade: n bars after the cross a bar counts 0.5^(n / AreaHalfLife), so early bars
    //   count most (0 = off, all bars count fully).
    //   Deduct (AreaDeduct): a bar whose histogram is smaller than the bar before is
    //   subtracted instead of added.
    //   Momentum starts once the area since the cross reaches AreaStart: up after a cross
    //   above zero, down after a cross below. Each cross can start momentum once.
    //   Momentum ends on whichever comes first (the first three: 0 = off):
    //     a bar closes more than EndStopATR x ATR behind the best price since the start
    //       (the ATR is fixed at its value at the start); with EndStopNATR above 0 instead
    //       more than EndStopNATR % of the close at the start (the NATR stop);
    //     the area shrinks from above to below EndBelow;
    //     the histogram is at most EndHist % of its largest bar since the cross;
    //     the histogram crosses to the other side of zero, whatever the area.
    //   The end of momentum closes an open trade only when StopType is MomentumEnd.
    //   The indicator DornellPPOMACD shows the main MACD's signal; keep the rules identical.
    //
    // Entries (filled at the next 1m bar open; one position at a time):
    //   Area entry (one per MACD, each can be switched on): once per momentum start, in its
    //     direction, on the first chart-bar close at least AreaEntryDelayBars bars after the
    //     start, when flat. If several are due on the same bar, the faster MACD's is taken.
    //   Cross entry: long when the 15m MACD histogram crosses above zero, short when it
    //     crosses below, checked when each 15m bar closes.
    //   SMA filter (set separately for each entry, against the 1h SMA, the 4h SMA or both):
    //     long only when the 15m SMA is above, short only when it is below. A filtered area
    //     entry is skipped, not delayed.
    //   MACD area filter (set separately for each entry): the area of other MACDs must be in the
    //     entry's direction and at least that MACD's start area at that moment. A filtered
    //     area entry is skipped, not delayed.
    //   ATR filters 1 and 2 (all entries): no entry when the chart ATR is below the filter's
    //     minimum or above its maximum (0 = off), in the filter's unit: points, relative (ATR /
    //     ATR over RelativeATRPeriod bars, 1 = normal) or NATR (ATR / close x 100, % of price). Each filter has its own ATR length;
    //     both must pass. A filtered area entry is skipped, not delayed.
    //   Bollinger width filter (all entries): no entry when the Bollinger(BBPeriod, BBStdDev)
    //     upper minus lower band, averaged over the last BBWidthBars chart bars, in points, is
    //     below MinBBWidth or above MaxBBWidth (0 = off).
    //   Bollinger shrink filter (all entries): no entry when the Bollinger width (upper minus
    //     lower band, same bands) is more than MaxBBShrinkPct % smaller than BBShrinkBars bars ago
    //     (0 = off).
    //   With ATR1OrBB on and both ATR filter 1 and the Bollinger width filter on, an entry needs
    //   only one of the two to pass; ATR filter 2 must still pass.
    //   Efficiency ratio filter (all entries): no entry when the efficiency ratio over ERBars
    //     chart bars, either direction, is above MaxER (0 = off): the net close-to-close move
    //     divided by the sum of all close-to-close moves, 0 = no net move, 1 = a straight line.
    //     Filter 2 can look back: it checks its ATR in ATRFilter2Windows windows, the first at
    //     the last closed chart bar and each next one ATRFilter2Interval bars further back
    //     (4 windows, interval 2 = 0, 2, 4 and 6 bars back). Every window must pass.
    // Exits (the same for all entries, managed on 1m bar closes; each can be switched off):
    //   stop loss     StopType Points: StopPoints from the entry price;
    //                 ATR: StopATR x the chart ATR (over StopATRPeriod bars) at entry from the
    //                 entry price;
    //                 NATR: StopNATR % of the entry price from the entry price (points that
    //                 scale with the price level: 0.2 = 14 points at 7000, 9 points at 4500);
    //                 MomentumEnd: no stop order; exit at market when momentum in the trade's
    //                 direction ends, or the MACD crosses against the trade, at a chart-bar
    //                 close (the MACD of the trade's entry; the main MACD for a cross entry).
    //                 Optional (HoldOnMidArea, HoldOnSlowArea): the trade is then held while the
    //                 momentum of a slower MACD (10/72/10, then 20/144/20) is still active in its
    //                 direction; it exits once that momentum has ended too (ATR stop, EndBelow,
    //                 EndHist or a cross). Checked at each chart-bar close. It stays active after T1 and T2;
    //   target 1      once the best price reaches +Target1Points, the stop moves to
    //                 Target1Points - Target1StopBelow from entry;
    //   target 2      once the best price reaches +Target2Points, the stop trails
    //                 TrailATR x chart ATR behind the best price (it never moves back);
    //   partial sales 1 and 2   sell Partial1Percent / Partial2Percent of the contracts with a
    //                 limit order Partial1Points / Partial2Points in profit (0 % = off), rounded
    //                 to whole contracts (a half rounds down). The stop covers what is left;
    //   time exit     if the best move since entry has not reached +TimeExitMinPoints
    //                 after TimeExitMinutes, exit at market (checked in every phase);
    //   session close.
    // The stop is a real stop order on the 1m series, moved at T1 and while trailing, so
    // backtests check it every minute. A stop that would already be through the market
    // is replaced by a market exit.
    //
    // Research export (optional, off by default): writes a folder per run with
    //   Trades.csv      one row per closed trade (entry, exit, points, MFE/MAE, exit reason);
    //   TradePaths.csv  one row per 1m bar while in a trade (open P&L, excursions, stop);
    //   Parameters.csv  the settings used.
    //   Trades.csv also has the market conditions when the entry was decided, among them
    //   sma_slope_pts: (chart SMA now - chart SMA SlopeBars bars ago) / SlopeBars, points per bar;
    //   bb_width_pts: the Bollinger width of the Bollinger width filter, in points;
    //   bb_width_change_pct: Bollinger width now vs BBShrinkBars bars ago, in %;
    //   efficiency_ratio: the efficiency ratio of the filter, signed: +1 price went straight up,
    //   -1 straight down, 0 no net move.
    // Dropbox/Trading/NinjaTrader/Testscripts/Dornell_Trade_Paths.py plots the paths; with
    // "Make trade-path chart when done" on, the strategy runs it on its own export when the
    // backtest ends (State.Terminated) and the PNG opens in the default image viewer.
    public class DornellMomentumStrategy : Strategy
    {
        private ATR atr;
        private ATR atrStop;                // ATR of the stop loss (StopType ATR), with its own length
        private ATR atrLong;                // long ATR for the relative unit of the ATR filters
        private ATR atrFilter, atrFilter2;  // ATRs of the two entry filters, each with its own length
        private SMA[] tfSma;                // chart bars, 15m, 1h, 4h
        private ATR areaAtr;                // ATR the area is measured in (AreaInATR)
        private MacdArea areaMain, areaMid, areaSlow;   // main MACD, 10/72/10 and 20/144/20
        private MACD macd15;                // MACD of the 15m bars, for the cross entry
        private double macdHist = double.NaN;
        private bool valid;

        // Trade management (reset when the position goes flat).
        private const int MinuteSeries = 4;
        private int tradeNumber;
        private string activeSignal;        // unique entry name per trade, so stops never carry over
        private string stopName;            // the trade's stop order name ("Stop_<trade number>")
        private Order stopOrder;            // working stop order, null when none
        private Order[] partialOrders;      // working limit orders of the two partial sales, null when none
        private int[] partialQuantity;      // contracts of each partial sale, 0 = none
        private bool entryPending, exitPending, t1Hit, t2Hit;
        private bool momentumEnded;         // the trade's momentum has ended (StopType MomentumEnd)
        private bool momentumExitDue;       // ... and no slower MACD holds the trade: exit
        private string activeEntry;         // entry type of the trade: Area, Area72, Area144 or Cross
        private MacdArea activeMacd;        // the MACD of the trade's entry
        private int tradeDir;               // +1 long, -1 short
        private DateTime entryTime = DateTime.MinValue;
        private double entryPrice = double.NaN, bestPrice = double.NaN, currentStop = double.NaN;
        private Brush upShade, downShade;

        // Research export (null when off). Path rows are written on each 1m close in a trade.
        private StreamWriter exportPaths, exportTrades;
        private int exportBars;
        private double exportEntryQty, exportEntryValue, exportExitQty, exportExitValue;
        private double exportMfe, exportMae;
        private double exportEntryAtr = double.NaN;   // chart-bar ATR when the entry filled (for ATR-scaled MAE/MFE)
        // Market conditions when the entry was decided (known at that moment; exported per trade).
        private SMA atrAverage;                         // 100-bar average of the chart ATR
        private Bollinger bollinger;                    // of the chart bars, for the Bollinger width filter
        private double ctxArea, ctxCrossAge, ctxSmaDistAtr, ctxAtrRatio, ctxSlope, ctxBBWidth, ctxER, ctxF1Points, ctxF1Rel, ctxF1Natr, ctxBBChange;
        private bool ctxStack;
        private DateTime exportExitTime;
        private string exportExitName;
        private string exportRunFolder;     // this run's export folder (for the Python chart)
        // Written to Parameters.csv so the dashboard shows when trading logic changed between
        // runs. Change it whenever entries, exits or the momentum signal change.
        private const string CodeVersion = "2026-12-14 long/short switches";
        private int exportTradeCount;

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Name = "DornellMomentumStrategy";
                Description = "Trades momentum from the area between the MACD and its signal line.";
                Calculate = Calculate.OnBarClose;
                EntriesPerDirection = 1;
                EntryHandling = EntryHandling.AllEntries;
                IsExitOnSessionCloseStrategy = true;
                ExitOnSessionCloseSeconds = 30;
                BarsRequiredToTrade = 0;
                MaximumBarsLookBack = MaximumBarsLookBack.Infinite;

                EnableAreaEntries = true;
                AreaEntryDelayBars = 0;
                EnableCrossEntries = false;
                EnableLongs = EnableShorts = true;
                EnableMidEntries = EnableSlowEntries = false;
                MainNeedsMid = MainNeedsSlow = MidNeedsMain = MidNeedsSlow = false;
                SlowNeedsMain = SlowNeedsMid = CrossNeedsMid = CrossNeedsSlow = false;
                AreaMidStart = AreaSlowStart = 12;
                AreaMidHalfLife = AreaSlowHalfLife = 4;
                AreaSMA1h = AreaSMA4h = CrossSMA1h = CrossSMA4h = false;
                ATRFilterPeriod = 14;
                MinATR = 0;
                MaxATR = 0;
                ATRFilter2Period = 50;
                ATRFilter2Windows = 1;
                ATRFilter2Interval = 1;
                MinATR2 = 0;
                MaxATR2 = 0;
                Contracts = 1;
                MACDFast = 5; MACDSlow = 36; MACDSmooth = 5;
                AreaInATR = false;
                AreaATRPeriod = 460;        // one trading week of 15m bars
                AreaStart = 12;
                AreaHalfLife = 4;
                AreaDeduct = true;
                EndStopATR = 1.5;
                EndStopNATR = 0;
                EndBelow = 0;
                EndHist = 0;
                ATRPeriod = 14;

                ShowShading = true;
                ShadingOpacity = 15;
                ShowLabels = true;
                ShowInfo = true;
                ShowRejected = true;

                ShowSMAChart = ShowSMA15m = ShowSMA1h = ShowSMA4h = true;
                SMAChartPeriod = SMA15mPeriod = SMA1hPeriod = SMA4hPeriod = 20;

                EnableStopLoss = true; StopType = DornellStopType.Points; StopPoints = 15; StopATR = 2; StopATRPeriod = 14; StopNATR = 0.2;
                HoldOnMidArea = HoldOnSlowArea = false;
                EnableTarget1 = true; Target1Points = 12; Target1StopBelow = 4;
                EnableTarget2 = true; Target2Points = 24; TrailATR = 16;
                Partial1Percent = 0; Partial1Points = 12;
                Partial2Percent = 0; Partial2Points = 24;
                EnableTimeExit = true; TimeExitMinutes = 60; TimeExitMinPoints = 8;
                EnableExport = false;
                ExportFolder = string.Empty;
                RunPythonChart = true;
                SlopeBars = 5;
                BBPeriod = 20;
                BBStdDev = 2;
                BBWidthBars = 5;
                ERBars = 10;
                MaxER = 0;
                ATRFilterUnit = ATRFilter2Unit = DornellATRUnit.Points;
                RelativeATRPeriod = 920;
                OptTarget = DornellOptimizeTarget.NetProfit;
                OptMinR2 = 0.8;
                OptMaxProbability = 5;
                OptMinTrades = 50;
                MinBBWidth = MaxBBWidth = 0;
                ATR1OrBB = false;
                BBShrinkBars = 5;
                MaxBBShrinkPct = 0;
                PythonExe = @"C:\Users\mrwal\AppData\Local\Python\bin\python.exe";
                PythonScript = @"C:\Users\mrwal\Dropbox\Trading\NinjaTrader\Testscripts\Dornell_Trade_Paths.py";
                PythonArgs = "--max-minutes 180";

                // Multi-timeframe SMAs; they do not affect the momentum signal (the 15m/1h/4h
                // values are used by the optional SMA filter of the entries).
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
                AddDataSeries(BarsPeriodType.Minute, 1);    // BarsArray[4]: orders and exits
            }
            else if (State == State.DataLoaded)
            {
                valid = true;
                if (MACDFast >= MACDSlow)
                { Print(Name + ": MACD fast period must be shorter than slow. Strategy inactive."); valid = false; }
                if (MaxATR > 0 && MaxATR < MinATR)
                { Print(Name + ": ATR filter 1 maximum must not be lower than its minimum. Strategy inactive."); valid = false; }
                if (MaxBBWidth > 0 && MaxBBWidth < MinBBWidth)
                { Print(Name + ": Bollinger width maximum must not be lower than its minimum. Strategy inactive."); valid = false; }
                if (MaxATR2 > 0 && MaxATR2 < MinATR2)
                { Print(Name + ": ATR filter 2 maximum must not be lower than its minimum. Strategy inactive."); valid = false; }
                // Indicators keep only their last 256 values.
                if ((ATRFilter2Windows - 1) * ATRFilter2Interval > 250)
                { Print(Name + ": ATR filter 2 must not look back more than 250 bars. Strategy inactive."); valid = false; }
                if (EnableTarget1 && EnableTarget2 && Target2Points <= Target1Points)
                { Print(Name + ": target 2 must be further than target 1. Strategy inactive."); valid = false; }

                atr = ATR(ATRPeriod);
                atrFilter = ATR(ATRFilterPeriod);
                atrFilter2 = ATR(ATRFilter2Period);
                atrLong = ATR(RelativeATRPeriod);
                atrStop = ATR(StopATRPeriod);
                atrAverage = SMA(atr, 100);
                bollinger = Bollinger(BarsArray[0], BBStdDev, BBPeriod);
                tfSma = new SMA[] { SMA(BarsArray[0], SMAChartPeriod), SMA(BarsArray[1], SMA15mPeriod),
                    SMA(BarsArray[2], SMA1hPeriod), SMA(BarsArray[3], SMA4hPeriod) };
                macd15 = MACD(BarsArray[1], MACDFast, MACDSlow, MACDSmooth);
                areaAtr = ATR(AreaATRPeriod);
                areaMain = NewArea("Area", MACDFast, MACDSlow, MACDSmooth, AreaStart, AreaHalfLife);
                areaMid = NewArea("Area72", 10, 72, 10, AreaMidStart, AreaMidHalfLife);
                areaSlow = NewArea("Area144", 20, 144, 20, AreaSlowStart, AreaSlowHalfLife);
                macdHist = double.NaN;
                tradeNumber = 0;
                activeSignal = stopName = null;
                stopOrder = null;
                partialOrders = new Order[2];
                int partial1 = PartialContracts(Partial1Percent);
                partialQuantity = new[] { partial1, Math.Min(PartialContracts(Partial2Percent), Contracts - partial1) };
                if ((Partial1Percent > 0 && partialQuantity[0] == 0) || (Partial2Percent > 0 && partialQuantity[1] == 0))
                    Print(Name + ": a partial sale is less than one contract and is skipped. Use more contracts.");
                entryPending = false;
                activeEntry = null;
                activeMacd = null;
                tradeDir = 0;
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
            // The 15m bar is processed after the chart bar closing at the same time, so the
            // momentum it sees is already up to date.
            if (BarsInProgress == 1) { ProcessCrossEntry(); return; }
            if (BarsInProgress == MinuteSeries) { ExportPathRow(); ManagePosition(); return; }
            if (BarsInProgress != 0) return;
            PlotTimeframeSMAs();
            UpdateArea(areaMain);
            UpdateArea(areaMid);
            UpdateArea(areaSlow);
            if (CurrentBar < ATRPeriod || !(atr[0] > 0) || double.IsInfinity(atr[0])) return;
            UpdateMomentum(areaMain);
            UpdateMomentum(areaMid);
            UpdateMomentum(areaSlow);
            // The exit itself is done on the 1m bar that closes with this bar (ManagePosition).
            if (UseMomentumEnd && Position.MarketPosition != MarketPosition.Flat && activeMacd != null)
            {
                if (activeMacd.EndedDirection == tradeDir || (activeMacd.CrossAge == 0 && activeMacd.Hist * tradeDir < 0))
                    momentumEnded = true;
                else if (activeMacd.State == tradeDir) momentumEnded = false;   // started again while held
                if (momentumEnded && !HeldBySlowerMacd()) momentumExitDue = true;
            }
            ProcessAreaEntry(areaMain, EnableAreaEntries, MainNeedsMid ? areaMid : null, MainNeedsSlow ? areaSlow : null);
            ProcessAreaEntry(areaMid, EnableMidEntries, MidNeedsMain ? areaMain : null, MidNeedsSlow ? areaSlow : null);
            ProcessAreaEntry(areaSlow, EnableSlowEntries, SlowNeedsMain ? areaMain : null, SlowNeedsMid ? areaMid : null);

            if (areaMain.State != 0 && ShowShading && ShadingOpacity > 0)
                BackBrush = areaMain.State > 0 ? upShade : downShade;
            if (ShowInfo && ChartControl != null && (State == State.Realtime || CurrentBar >= Count - 2)) DrawInfo();
        }

        // One MACD: its area since the histogram last crossed zero, and its momentum.
        private class MacdArea
        {
            public MACD Macd;
            public string Name;                 // e.g. "MACD 10/72/10"
            public string Entry;                // its area entry: Area, Area72 or Area144
            public int Warmup;                  // chart bars before the first value
            public double Start;                // area at which momentum starts, bps of price (or % of ATR)
            public double HalfLife;             // fade, bars (0 = off)
            public double Area, AreaMax;        // area since the cross, bps of price (or % of ATR); its largest value
            public double HistMax;              // the largest histogram bar since the cross
            public double Hist;                  // the last bar's histogram, same unit (signed)
            public int CrossAge;                // chart bars since the cross (0 = the cross bar)

            public int State;                   // momentum: +1 up, -1 down, 0 none
            public int EndedDirection;          // direction of the momentum that ended on this bar, 0 none
            public bool Over;                   // the momentum of the current cross has already ended
            public int Id;                      // number of the momentum
            public int EnteredId = -1;          // one area entry per momentum
            public int Bar = -1;                // chart bar on which the momentum started
            public double Best, StartAtr, StartPrice;   // best price since the start; ATR and close at the start

            // Adds a bar's histogram, in the unit of the area, to the area, or subtracts
            // it when the histogram shrank. The area is in the direction of the cross:
            // positive after both up and down crosses.
            public void Update(double hist, bool deduct)
            {
                double size = Math.Abs(hist);
                bool crossed = !(Hist * hist > 0);
                if (crossed)   // starts again
                {
                    Area = AreaMax = HistMax = size;
                    CrossAge = 0;
                    Over = false;
                }
                else
                {
                    CrossAge++;
                    if (HalfLife > 0) size *= Math.Pow(0.5, CrossAge / HalfLife);
                    bool shrank = Math.Abs(hist) < Math.Abs(Hist);
                    Area += deduct && shrank ? -size : size;
                    AreaMax = Math.Max(AreaMax, Area);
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

        private string AreaUnit { get { return AreaInATR ? "% of ATR" : "bps"; } }

        private void UpdateArea(MacdArea m)
        {
            double unit = AreaInATR ? areaAtr[0] / 100 : Close[0] / 10000;     // 1 % of ATR or 1 bps of price, in points
            if (CurrentBar >= m.Warmup && unit > 0)
                m.Update(m.Macd.Diff[0] / unit, AreaDeduct);
        }

        private bool UseMomentumEnd { get { return EnableStopLoss && StopType == DornellStopType.MomentumEnd; } }

        // After the trade's momentum has ended: whether a MACD slower than the trade's own still
        // has momentum in the trade's direction, which keeps the trade open.
        private bool HeldBySlowerMacd()
        {
            if (HoldOnMidArea && activeMacd == areaMain && areaMid.State == tradeDir) return true;
            return HoldOnSlowArea && activeMacd != areaSlow && areaSlow.State == tradeDir;
        }

        // A close beyond this price ends the momentum.
        private double MomentumStop(MacdArea m)
        {
            return m.Best - m.State * (EndStopNATR > 0 ? m.StartPrice * EndStopNATR / 100 : EndStopATR * m.StartAtr);
        }

        private bool EndStopOn { get { return EndStopATR > 0 || EndStopNATR > 0; } }

        // Momentum starts once the area since the cross reaches the MACD's start area. It ends
        // when a bar closes beyond the ATR stop, the area shrinks below EndBelow or the histogram
        // shrinks enough (then not again until the next cross), and always at a cross to the
        // other side.
        private void UpdateMomentum(MacdArea m)
        {
            m.EndedDirection = 0;
            if (m.State != 0 && m.State * m.Hist < 0) EndMomentum(m, "MACD cross");
            if (m.State != 0)
            {
                m.Best = m.State > 0 ? Math.Max(m.Best, High[0]) : Math.Min(m.Best, Low[0]);
                if (EndStopOn && m.State * (Close[0] - MomentumStop(m)) < 0)
                {
                    EndMomentum(m, EndStopNATR > 0 ? "NATR stop" : "ATR stop");
                    m.Over = true;
                }
            }
            if (m.State != 0 && EndBelow > 0 && m.AreaMax >= EndBelow && m.Area < EndBelow)
            {
                EndMomentum(m, "smaller area");
                m.Over = true;
            }
            if (m.State != 0 && Math.Abs(m.Hist) <= m.HistMax * EndHist / 100)
            {
                EndMomentum(m, "smaller histogram");
                m.Over = true;
            }
            if (m.State == 0 && !m.Over && m.Area >= m.Start)
            {
                m.State = m.Hist > 0 ? 1 : -1;
                m.Id++;
                m.Bar = CurrentBar;
                m.Best = m.State > 0 ? High[0] : Low[0];
                m.StartAtr = atr[0];
                m.StartPrice = Close[0];
            }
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
            m.EndedDirection = m.State;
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

        // 15m MACD histogram zero cross, evaluated when the 15m bar closes. The order is
        // submitted to the 1m series and fills at the next 1m bar open, so
        // exits are managed from the first minute.
        private void ProcessCrossEntry()
        {
            if (CurrentBars[0] < 0 || CurrentBars[1] < MACDSlow + MACDSmooth) return;
            double prev = macd15.Diff[1], cur = macd15.Diff[0];
            macdHist = cur;
            if (!EnableCrossEntries) return;
            int direction = prev <= 0 && cur > 0 ? 1 : prev >= 0 && cur < 0 ? -1 : 0;
            if (direction == 0 || !DirectionOn(direction)) return;

            string reason = null;
            if (Position.MarketPosition != MarketPosition.Flat || entryPending) reason = "in position";
            else reason = SMARejection(direction, CrossSMA1h, CrossSMA4h)
                ?? AreaRejection(direction, CrossNeedsMid ? areaMid : null, CrossNeedsSlow ? areaSlow : null) ?? ATRRejection() ?? BBShrinkRejection() ?? ERRejection();
            if (reason != null)
            {
                DrawRejected("Cross", direction, reason);
                return;
            }

            SubmitEntry(direction, "Cross", areaMain);
        }

        // Area entry of one MACD: once per momentum start, on the first chart-bar close at least
        // AreaEntryDelayBars bars after it (0 = the bar on which it starts), when flat.
        // needed1 and needed2: the other MACDs whose area is required too (null = not required).
        private void ProcessAreaEntry(MacdArea m, bool enabled, MacdArea needed1, MacdArea needed2)
        {
            if (!enabled || m.State == 0 || m.Id == m.EnteredId || !DirectionOn(m.State)) return;
            if (CurrentBar - m.Bar < AreaEntryDelayBars) return;
            if (Position.MarketPosition != MarketPosition.Flat || entryPending || exitPending) return;
            m.EnteredId = m.Id;
            string reason = SMARejection(m.State, AreaSMA1h, AreaSMA4h) ?? AreaRejection(m.State, needed1, needed2) ?? ATRRejection() ?? BBShrinkRejection() ?? ERRejection();
            if (reason != null) { DrawRejected(m.Entry, m.State, reason); return; }
            SubmitEntry(m.State, m.Entry, m);
        }

        // Longs and shorts can each be switched off; those entries are skipped without a label.
        private bool DirectionOn(int direction) { return direction > 0 ? EnableLongs : EnableShorts; }

        // MACD area filter: each MACD given must have at least its start area in the entry's
        // direction. Returns why an entry is rejected, or null when it passes.
        private string AreaRejection(int direction, MacdArea needed1, MacdArea needed2)
        {
            return AreaCheck(needed1, direction) ?? AreaCheck(needed2, direction);
        }

        private string AreaCheck(MacdArea m, int direction)
        {
            if (m == null || (direction * m.Hist > 0 && m.Area >= m.Start)) return null;
            if (CurrentBars[0] < m.Warmup) return m.Name + " needs more bars";
            return string.Format("{0} {1} {2:0.0}", m.Name, m.Hist < 0 ? "down" : "up", m.Area);
        }

        // Volatility filters: ATR filter 1 and the Bollinger width filter (both must pass, or with
        // ATR1OrBB one of them when both are on), then ATR filter 2. Returns why an entry is
        // rejected, or null when it passes.
        private string ATRRejection()
        {
            string atr1 = ATRCheck(atrFilter, ATRFilterPeriod, MinATR, MaxATR, 1, 1, ATRFilterUnit);
            string bb = BBRejection();
            bool bothOn = (MinATR > 0 || MaxATR > 0) && (MinBBWidth > 0 || MaxBBWidth > 0);
            string first = ATR1OrBB && bothOn ? (atr1 != null && bb != null ? atr1 + " and " + bb : null) : atr1 ?? bb;
            return first ?? ATRCheck(atrFilter2, ATRFilter2Period, MinATR2, MaxATR2, ATRFilter2Windows, ATRFilter2Interval, ATRFilter2Unit);
        }

        // Efficiency ratio of the chart bars over ERBars bars, signed: (close now - close ERBars
        // bars ago) / sum of |close-to-close moves|. NaN until there are enough bars.
        private double EfficiencyRatio()
        {
            if (CurrentBars[0] < ERBars) return double.NaN;
            double path = 0;
            for (int i = 0; i < ERBars; i++) path += Math.Abs(Closes[0][i] - Closes[0][i + 1]);
            return path > 0 ? (Closes[0][0] - Closes[0][ERBars]) / path : 0;
        }

        // Efficiency ratio filter: at most MaxER in either direction (0 = off). Returns why an
        // entry is rejected, or null when it passes.
        private string ERRejection()
        {
            if (MaxER <= 0) return null;
            double er = EfficiencyRatio();
            if (double.IsNaN(er)) return "ER needs more bars";
            return Math.Abs(er) > MaxER ? string.Format("ER {0:0.00}", er) : null;
        }

        // Bollinger upper minus lower band of the chart bars, averaged over the last
        // BBWidthBars bars, in points (NaN until there are enough bars).
        private double BBWidth()
        {
            if (CurrentBars[0] < BBPeriod + BBWidthBars - 2) return double.NaN;
            double sum = 0;
            for (int i = 0; i < BBWidthBars; i++) sum += bollinger.Upper[i] - bollinger.Lower[i];
            return sum / BBWidthBars;
        }

        // Bollinger width (upper minus lower band) now compared with BBShrinkBars bars ago, in %
        // (negative = the bands narrowed). NaN until there are enough bars.
        private double BBWidthChangePct()
        {
            if (CurrentBars[0] < BBPeriod - 1 + BBShrinkBars) return double.NaN;
            double now = bollinger.Upper[0] - bollinger.Lower[0];
            double then = bollinger.Upper[BBShrinkBars] - bollinger.Lower[BBShrinkBars];
            return then > 0 ? (now - then) / then * 100 : double.NaN;
        }

        // Bollinger shrink filter: the width must not have shrunk by more than MaxBBShrinkPct %
        // over the last BBShrinkBars bars (0 = off). Returns why an entry is rejected, or null.
        private string BBShrinkRejection()
        {
            if (MaxBBShrinkPct <= 0) return null;
            double change = BBWidthChangePct();
            if (double.IsNaN(change)) return "BB change needs more bars";
            return change < -MaxBBShrinkPct ? string.Format("BB width {0:+0;-0}% in {1} bars", change, BBShrinkBars) : null;
        }

        // Bollinger width filter: within MinBBWidth and MaxBBWidth (0 = off). Returns why an
        // entry is rejected, or null when it passes.
        private string BBRejection()
        {
            if (MinBBWidth <= 0 && MaxBBWidth <= 0) return null;
            double w = BBWidth();
            if (double.IsNaN(w)) return "BB width needs more bars";
            if (w < MinBBWidth || (MaxBBWidth > 0 && w > MaxBBWidth)) return string.Format("BB width {0:0.00}", w);
            return null;
        }

        // An ATR value barsAgo chart bars back, in the given unit (NaN when it cannot be computed).
        private double ATRInUnit(ATR indicator, int barsAgo, DornellATRUnit unit)
        {
            double v = indicator[barsAgo];
            if (unit == DornellATRUnit.Relative) { double l = atrLong[barsAgo]; return l > 0 ? v / l : double.NaN; }
            if (unit == DornellATRUnit.NATR) { double c = Closes[0][barsAgo]; return c > 0 ? v / c * 100 : double.NaN; }
            return v;
        }

        private static string ATRText(double v, DornellATRUnit unit)
        {
            return unit == DornellATRUnit.Relative ? v.ToString("0.00") + "x" : unit == DornellATRUnit.NATR ? v.ToString("0.000") + "%" : v.ToString("0.00");
        }

        // Checks the ATR at the last closed chart bar and then every "interval" bars further
        // back, "windows" times in all; every value must be within the limits. A limit of 0 is
        // off. With a limit set, there is no entry until there are enough bars.
        private string ATRCheck(ATR indicator, int period, double min, double max, int windows, int interval, DornellATRUnit unit)
        {
            if (min <= 0 && max <= 0) return null;
            if (CurrentBars[0] < period + (windows - 1) * interval) return string.Format("ATR({0}) needs more bars", period);
            for (int i = 0; i < windows; i++)
            {
                double value = ATRInUnit(indicator, i * interval, unit);
                if (double.IsNaN(value) || value < min || (max > 0 && value > max))
                    return string.Format("ATR({0}) {1}", period, ATRText(value, unit))
                        + (i > 0 ? string.Format(", {0} bars back", i * interval) : "");
            }
            return null;
        }

        private void DrawRejected(string entry, int direction, string reason)
        {
            if (!ShowRejected || ChartControl == null) return;
            int b = BarsInProgress;
            Draw.Text(this, "DM_Rejected_" + entry + "_" + CurrentBars[b], false,
                entry + (direction > 0 ? " long x " : " short x ") + reason, Times[b][0],
                direction > 0 ? Lows[b][0] : Highs[b][0], direction > 0 ? -15 : 15, Brushes.Gray,
                new SimpleFont("Arial", 9), System.Windows.TextAlignment.Center,
                Brushes.Transparent, Brushes.Transparent, 0);
        }

        // Shared by all entries. Orders go to the 1m series and fill at the next 1m bar
        // open. Each trade gets a unique name, so its stop never carries over.
        private void SubmitEntry(int direction, string entryType, MacdArea m)
        {
            if (CurrentBars[MinuteSeries] < 0) return;
            ResetTrade();
            tradeNumber++;
            activeEntry = entryType;
            activeMacd = m;
            tradeDir = direction;
            activeSignal = entryType + (direction > 0 ? "Long_" : "Short_") + tradeNumber;
            stopName = "Stop_" + tradeNumber;
            RecordEntryContext(direction);
            // The initial stop is placed when the entry fills (OnExecutionUpdate).
            Order entry = direction > 0 ? EnterLong(MinuteSeries, Contracts, activeSignal)
                                        : EnterShort(MinuteSeries, Contracts, activeSignal);
            entryPending = entry != null;
        }

        // Research: conditions at the entry decision, from completed chart bars only.
        private void RecordEntryContext(int direction)
        {
            ctxArea = activeMacd.Area;
            ctxCrossAge = activeMacd.CrossAge;
            double a = CurrentBars[0] >= ATRPeriod ? atr[0] : double.NaN;
            ctxSmaDistAtr = a > 0 && CurrentBars[0] >= SMAChartPeriod - 1 ? (Closes[0][0] - tfSma[0][0]) / a : double.NaN;
            ctxAtrRatio = a > 0 && CurrentBars[0] >= ATRPeriod + 100 && atrAverage[0] > 0 ? a / atrAverage[0] : double.NaN;
            ctxStack = SMARejection(direction, true, true) == null;
            ctxSlope = CurrentBars[0] >= SMAChartPeriod - 1 + SlopeBars
                ? (tfSma[0][0] - tfSma[0][SlopeBars]) / SlopeBars : double.NaN;
            ctxBBWidth = BBWidth();
            ctxER = EfficiencyRatio();
            ctxBBChange = BBWidthChangePct();
            ctxF1Points = CurrentBars[0] >= ATRFilterPeriod ? atrFilter[0] : double.NaN;
            ctxF1Rel = CurrentBars[0] >= ATRFilterPeriod ? ATRInUnit(atrFilter, 0, DornellATRUnit.Relative) : double.NaN;
            ctxF1Natr = CurrentBars[0] >= ATRFilterPeriod ? ATRInUnit(atrFilter, 0, DornellATRUnit.NATR) : double.NaN;
        }

        // SMA filter: the 15m SMA must be above (long) / below (short) the 1h and/or 4h SMA.
        // Returns why an entry is rejected, or null when it passes. Values are from completed
        // bars already processed: a higher-timeframe bar closing at the same time as the bar
        // of the entry decision comes after it, so there the previous bar's value is used.
        private string SMARejection(int direction, bool use1h, bool use4h)
        {
            if (!use1h && !use4h) return null;
            if (CurrentBars[1] < SMA15mPeriod - 1 || (use1h && CurrentBars[2] < SMA1hPeriod - 1)
                || (use4h && CurrentBars[3] < SMA4hPeriod - 1)) return "SMA needs more bars";
            double s15 = tfSma[1][0];
            if (use1h && direction * (s15 - tfSma[2][0]) <= 0) return "1h SMA";
            if (use4h && direction * (s15 - tfSma[3][0]) <= 0) return "4h SMA";
            return null;
        }

        // All exits, evaluated on each 1m bar close; market exits fill at the next 1m open.
        private void ManagePosition()
        {
            if (Position.MarketPosition == MarketPosition.Flat || exitPending
                || entryTime == DateTime.MinValue || string.IsNullOrEmpty(activeSignal)) return;
            int dir = Position.MarketPosition == MarketPosition.Long ? 1 : -1;
            bestPrice = dir > 0 ? Math.Max(bestPrice, Highs[MinuteSeries][0]) : Math.Min(bestPrice, Lows[MinuteSeries][0]);
            double best = dir * (bestPrice - entryPrice);   // maximum favourable move, points
            DateTime now = Times[MinuteSeries][0];

            if (momentumExitDue) { ExitNow("MomentumEnd"); return; }

            // Time exit, in every phase: the trade has not moved far enough in the allowed time.
            if (EnableTimeExit && (now - entryTime).TotalMinutes >= TimeExitMinutes && best < TimeExitMinPoints)
            { ExitNow("TimeExit"); return; }

            // After target 2 the trailing stop manages the trade.
            if (t2Hit) { TrailStop(dir); return; }

            if (EnableTarget1 && !t1Hit && best >= Target1Points)
            {
                t1Hit = true;
                MarkEvent("T1", dir);
                MoveStop(entryPrice + dir * (Target1Points - Target1StopBelow), dir, "T1StopExit");
                if (exitPending) return;
            }
            if (EnableTarget2 && best >= Target2Points)
            {
                t2Hit = true;
                MarkEvent("T2", dir);
                TrailStop(dir);
            }
        }

        // Trailing stop TrailATR x chart ATR behind the best price since entry.
        private void TrailStop(int dir)
        {
            double a = atr[0];
            if (a > 0 && !double.IsInfinity(a))
                MoveStop(bestPrice - dir * TrailATR * a, dir, "TrailExit");
        }

        // Moves the stop only in the trade's favour. If the new stop would already be at or
        // through the market, exit at market instead of placing an invalid stop order.
        private void MoveStop(double price, int dir, string marketExitName)
        {
            double stop = Instrument.MasterInstrument.RoundToTickSize(
                dir > 0 ? Math.Floor(price / TickSize) * TickSize : Math.Ceiling(price / TickSize) * TickSize);
            if (!double.IsNaN(currentStop) && dir * (stop - currentStop) <= 0) return;
            double close = Closes[MinuteSeries][0];
            double reference = State == State.Realtime
                ? (dir > 0 ? Math.Min(close, GetCurrentBid()) : Math.Max(close, GetCurrentAsk())) : close;
            if (dir * (reference - stop) <= 0) { ExitNow(marketExitName); return; }
            SubmitStop(stop, Position.Quantity);
        }

        // The stop is a stop-market exit order on the 1m series, live until cancelled, so a
        // backtest checks it against every 1m bar (fill at the stop, or at the 1m open if
        // price gaps through it). Submitting it again under the same name moves it.
        // (SetStopLoss was checked only on the chart's own bars, e.g. every 15 minutes.)
        private void SubmitStop(double price, int quantity)
        {
            if (quantity <= 0 || string.IsNullOrEmpty(activeSignal)) return;
            Order order = tradeDir > 0 ? ExitLongStopMarket(MinuteSeries, true, quantity, price, stopName, activeSignal)
                                       : ExitShortStopMarket(MinuteSeries, true, quantity, price, stopName, activeSignal);
            if (order != null) stopOrder = order;
            currentStop = price;
        }

        private void CancelStop()
        {
            if (stopOrder != null && !Order.IsTerminalState(stopOrder.OrderState)) CancelOrder(stopOrder);
        }

        // A percentage of the trade's contracts, rounded to whole contracts (a half rounds down).
        private int PartialContracts(double percent) { return (int)Math.Ceiling(Contracts * percent / 100 - 0.5); }

        private string PartialName(int i) { return "Partial" + (i + 1) + "_" + tradeNumber; }

        // Partial sales: limit orders on the 1m series, live until filled or cancelled.
        private void SubmitPartials()
        {
            double[] points = { Partial1Points, Partial2Points };
            for (int i = 0; i < 2; i++)
            {
                if (partialQuantity[i] <= 0) continue;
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

        // Market exit; the working stop and partial sales are cancelled first so both cannot fill.
        private void ExitNow(string name)
        {
            exitPending = true;
            CancelStop();
            CancelPartials();
            if (Position.MarketPosition == MarketPosition.Long) ExitLong(MinuteSeries, Position.Quantity, name, activeSignal);
            else ExitShort(MinuteSeries, Position.Quantity, name, activeSignal);
        }

        private void MarkEvent(string text, int dir)
        {
            if (ChartControl == null) return;
            Draw.Text(this, "DM_" + text + "_" + tradeNumber, false, text, Times[MinuteSeries][0],
                dir > 0 ? Highs[MinuteSeries][0] : Lows[MinuteSeries][0], dir * 12, Brushes.RoyalBlue,
                new SimpleFont("Arial", 9), System.Windows.TextAlignment.Center,
                Brushes.Transparent, Brushes.Transparent, 0);
        }

        private void ResetTrade()
        {
            exitPending = t1Hit = t2Hit = momentumEnded = momentumExitDue = false;
            entryTime = DateTime.MinValue;
            entryPrice = bestPrice = currentStop = double.NaN;
            exportBars = 0;
            exportEntryQty = exportEntryValue = exportExitQty = exportExitValue = 0;
            exportMfe = exportMae = 0;
            exportEntryAtr = double.NaN;
            ctxArea = ctxCrossAge = ctxSmaDistAtr = ctxAtrRatio = ctxSlope = ctxBBWidth = ctxER = ctxF1Points = ctxF1Rel = ctxF1Natr = ctxBBChange = double.NaN;
            ctxStack = false;
            exportExitTime = DateTime.MinValue;
            exportExitName = null;
        }

        // The first entry fill starts the trade clock and sets the reference prices.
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
                    exportEntryAtr = atr != null && CurrentBars[0] >= ATRPeriod ? atr[0] : double.NaN;
                    if (EnableStopLoss && !UseMomentumEnd)
                    {
                        // Points until the ATR exists.
                        bool useAtr = StopType == DornellStopType.ATR && CurrentBars[0] >= StopATRPeriod && atrStop[0] > 0;
                        double distance = StopType == DornellStopType.NATR ? entryPrice * StopNATR / 100
                            : useAtr ? StopATR * atrStop[0] : StopPoints;
                        currentStop = Instrument.MasterInstrument.RoundToTickSize(entryPrice - tradeDir * distance);
                    }
                }
                // Place the stop on the first fill; a partial fill resizes it.
                if (!double.IsNaN(currentStop)) SubmitStop(currentStop, execution.Order.Filled);
                if (execution.Order.Filled >= execution.Order.Quantity) SubmitPartials();
            }
            else if (entryTime != DateTime.MinValue && (action == OrderAction.Sell || action == OrderAction.BuyToCover))
            {
                // Any closing fill of the open trade (stop, market exit, session close).
                exportExitQty += quantity;
                exportExitValue += price * quantity;
                exportExitTime = time;
                exportExitName = execution.Order.Name;
                // After a partial sale the stop covers only the contracts that are left.
                int left = (int)(exportEntryQty - exportExitQty);
                if ((exportExitName == PartialName(0) || exportExitName == PartialName(1))
                    && left > 0 && !exitPending && stopOrder != null) SubmitStop(currentStop, left);
            }
        }

        protected override void OnOrderUpdate(Order order, double limitPrice, double stopPrice, int quantity,
            int filled, double averageFillPrice, OrderState orderState, DateTime time, ErrorCode error, string comment)
        {
            if (order == null) return;
            if (order.Name == activeSignal
                && (orderState == OrderState.Filled || orderState == OrderState.Cancelled || orderState == OrderState.Rejected))
                entryPending = false;
            if (order.Name == stopName)
                stopOrder = Order.IsTerminalState(orderState) ? null : order;
            for (int i = 0; i < 2; i++)
                if (order.Name == PartialName(i)) partialOrders[i] = Order.IsTerminalState(orderState) ? null : order;
            // A market exit that was not filled may be tried again.
            if ((order.Name == "TimeExit" || order.Name == "MomentumEnd" || order.Name == "T1StopExit" || order.Name == "TrailExit")
                && (orderState == OrderState.Cancelled || orderState == OrderState.Rejected))
                exitPending = false;
        }

        // Whatever closed the position (stop, market exit, session close), start clean.
        protected override void OnPositionUpdate(Position position, double averagePrice, int quantity, MarketPosition marketPosition)
        {
            if (marketPosition == MarketPosition.Flat) { CancelStop(); CancelPartials(); ExportTrade(); ResetTrade(); }
        }

        // ---- Research export -------------------------------------------------------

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
                    "trade_id,signal,entry_type,direction,entry_time,entry_price,exit_time,exit_price,exit_reason,points,currency,mfe_points,mae_points,minutes,bars,t1_hit,t2_hit,contracts,atr_entry,area_bps,bars_since_cross,sma_dist_atr,sma_stack,atr_ratio,sma_slope_pts,bb_width_pts,efficiency_ratio,atr_f1_points,atr_f1_rel,atr_f1_natr,bb_width_change_pct");
                exportPaths = ExportFile(folder, "TradePaths",
                    "trade_id,time,bar,open,high,low,close,close_points,bar_best_points,bar_worst_points,mfe_points,mae_points,stop_price,t1_hit,t2_hit");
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
                    dir * (Closes[b][0] - entry), best, worst, exportMfe, exportMae, currentStop, t1Hit, t2Hit);
            });
        }

        private void ExportTrade()
        {
            if (exportTrades == null || entryTime == DateTime.MinValue || exportEntryQty <= 0 || exportExitQty <= 0) return;
            ExportSafe(() =>
            {
                double entry = exportEntryValue / exportEntryQty, exit = exportExitValue / exportExitQty;
                double points = tradeDir * (exit - entry);
                string reason = exportExitName == PartialName(0) ? "Partial sale 1" : exportExitName == PartialName(1) ? "Partial sale 2"
                    : exportExitName == stopName ? (t2Hit ? "Trailing stop" : t1Hit ? "T1 stop" : "Stop loss") : exportExitName;
                ExportRow(exportTrades, tradeNumber, activeSignal, activeEntry, tradeDir,
                    entryTime, entry, exportExitTime, exit, reason, points,
                    points * exportEntryQty * Instrument.MasterInstrument.PointValue,
                    Math.Max(exportMfe, points), Math.Min(exportMae, points),
                    (exportExitTime - entryTime).TotalMinutes, exportBars, t1Hit, t2Hit, (int)exportEntryQty, exportEntryAtr,
                    ctxArea, ctxCrossAge, ctxSmaDistAtr, ctxStack, ctxAtrRatio, ctxSlope, ctxBBWidth, ctxER, ctxF1Points, ctxF1Rel, ctxF1Natr, ctxBBChange);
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

        private void DrawInfo()
        {
            string text = string.Format("DornellMomentumStrategy: MACD ({0}/{1}/{2})\nMomentum: {3}\nArea since the {4} cross: {5:0.0} {8} (momentum starts at {6:0.0}{7})",
                MACDFast, MACDSlow, MACDSmooth, MomentumText(areaMain),
                areaMain.Hist < 0 ? "down" : "up", areaMain.Area, AreaStart,
                EndBelow > 0 ? string.Format(", ends below {0:0.0}", EndBelow) : "", AreaUnit);
            if (areaMain.State != 0)
                text += string.Format("\nStarted {0} bars ago", CurrentBar - areaMain.Bar)
                    + (EndStopOn ? string.Format(", ends on a close {0} {1:0.00} ({2} stop)", areaMain.State > 0 ? "below" : "above", MomentumStop(areaMain), EndStopNATR > 0 ? "NATR" : "ATR") : "");
            text += AreaInfo(areaMid) + AreaInfo(areaSlow);
            text += ATRFilterInfo(1, atrFilter, ATRFilterPeriod, MinATR, MaxATR, 1, 1, ATRFilterUnit);
            double bbw = BBWidth();
            text += string.Format("\nBollinger width ({0}, {1}) over {2} bars: {3:0.00} points{4}", BBPeriod, BBStdDev, BBWidthBars, bbw,
                MinBBWidth <= 0 && MaxBBWidth <= 0 ? " (off)" : BBRejection() != null ? " (no entries)" : "");
            text += string.Format("\nBollinger width change over {0} bars: {1:+0.0;-0.0;0.0}%{2}", BBShrinkBars, BBWidthChangePct(),
                MaxBBShrinkPct <= 0 ? " (off)" : BBShrinkRejection() != null ? " (no entries)" : "");
            text += string.Format("\nEfficiency ratio over {0} bars: {1:+0.00;-0.00;0.00}{2}", ERBars, EfficiencyRatio(),
                MaxER <= 0 ? " (off)" : ERRejection() != null ? " (no entries)" : "");
            text += ATRFilterInfo(2, atrFilter2, ATRFilter2Period, MinATR2, MaxATR2, ATRFilter2Windows, ATRFilter2Interval, ATRFilter2Unit);
            text += string.Format("\nMACD 15m histogram: {0:+0.000;-0.000;0.000}", macdHist);
            if (Position.MarketPosition != MarketPosition.Flat)
                text += string.Format("\nPosition ({8}): {0} {1} @ {2:0.00}, stop {3}, best {4:+0.00;-0.00} pts, T1 {5}, T2 {6}, time check {7:HH:mm}",
                    Position.MarketPosition, Position.Quantity, entryPrice,
                    double.IsNaN(currentStop) ? (UseMomentumEnd ? "at momentum end" : "none") : currentStop.ToString("0.00"),
                    (Position.MarketPosition == MarketPosition.Long ? 1 : -1) * (bestPrice - entryPrice),
                    t1Hit ? "hit" : "-", t2Hit ? "hit, trailing" : "-", entryTime.AddMinutes(TimeExitMinutes),
                    activeEntry);
            Draw.TextFixed(this, "DM_Info", text, TextPosition.BottomLeft, Brushes.Black,
                new SimpleFont("Arial", 11), Brushes.Gray, Brushes.White, 85);
        }

        private static string MomentumText(MacdArea m) { return m.State > 0 ? "UP" : m.State < 0 ? "DOWN" : "none"; }

        private string AreaInfo(MacdArea m)
        {
            return string.Format("\n{0}: momentum {1}, area since the {2} cross {3:0.0} {5} (starts at {4:0.0})",
                m.Name, MomentumText(m), m.Hist < 0 ? "down" : "up", m.Area, m.Start, AreaUnit);
        }

        private string ATRFilterInfo(int number, ATR indicator, int period, double min, double max, int windows, int interval, DornellATRUnit unit)
        {
            string rejection = ATRCheck(indicator, period, min, max, windows, interval, unit);
            return string.Format("\nATR filter {0}, ATR({1}): {2}{3}", number, period, ATRText(ATRInUnit(indicator, 0, unit), unit),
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
        [Display(Name = "All MACDs: measure the area in % of ATR (off = bps of price)", GroupName = "02 - Momentum start", Order = 0)]
        public bool AreaInATR { get; set; }

        [NinjaScriptProperty]
        [Range(1, 10000)]
        [Display(Name = "All MACDs: ATR length for that (chart bars)", GroupName = "02 - Momentum start", Order = 1)]
        public int AreaATRPeriod { get; set; }

        [NinjaScriptProperty]
        [Range(0.1, 10000.0)]
        [Display(Name = "Main MACD: start when the area reaches (bps, or % of ATR)", GroupName = "02 - Momentum start", Order = 2)]
        public double AreaStart { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 1000.0)]
        [Display(Name = "Main MACD: fade, bars until a bar counts half (0 = off)", GroupName = "02 - Momentum start", Order = 3)]
        public double AreaHalfLife { get; set; }

        [NinjaScriptProperty]
        [Range(0.1, 10000.0)]
        [Display(Name = "MACD 10/72/10: start when the area reaches (bps, or % of ATR)", GroupName = "02 - Momentum start", Order = 4)]
        public double AreaMidStart { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 1000.0)]
        [Display(Name = "MACD 10/72/10: fade, bars until a bar counts half (0 = off)", GroupName = "02 - Momentum start", Order = 5)]
        public double AreaMidHalfLife { get; set; }

        [NinjaScriptProperty]
        [Range(0.1, 10000.0)]
        [Display(Name = "MACD 20/144/20: start when the area reaches (bps, or % of ATR)", GroupName = "02 - Momentum start", Order = 6)]
        public double AreaSlowStart { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 1000.0)]
        [Display(Name = "MACD 20/144/20: fade, bars until a bar counts half (0 = off)", GroupName = "02 - Momentum start", Order = 7)]
        public double AreaSlowHalfLife { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "All MACDs: deduct bars where the histogram shrinks", GroupName = "02 - Momentum start", Order = 8)]
        public bool AreaDeduct { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "ATR stop: x ATR behind the best price (0 = off)", GroupName = "03 - Momentum end", Order = 0)]
        public double EndStopATR { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 10.0)]
        [Display(Name = "NATR stop: % of price behind the best price (0 = use the ATR stop)", Description = "When above 0 it replaces the ATR stop: a bar closing more than this % of the price at the start behind the best price ends the momentum. 0.3 = 21 points at 7000, 13.5 points at 4500.", GroupName = "03 - Momentum end", Order = 1)]
        public double EndStopNATR { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "ATR length (also used by the trailing stop)", GroupName = "03 - Momentum end", Order = 2)]
        public int ATRPeriod { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, double.MaxValue)]
        [Display(Name = "Area shrinks below (bps, or % of ATR; 0 = off)", GroupName = "03 - Momentum end", Order = 3)]
        public double EndBelow { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Histogram shrinks to % of its largest bar (0 = off)", GroupName = "03 - Momentum end", Order = 4)]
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
        [Range(0, 500)]
        [Display(Name = "Area entries: wait (chart bars; 0 = enter at once)", GroupName = "04 - Entries", Order = 6)]
        public int AreaEntryDelayBars { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Cross entry: 15m MACD zero cross", GroupName = "04 - Entries", Order = 7)]
        public bool EnableCrossEntries { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "ATR filter 1: length (chart bars)", GroupName = "05 - Volatility filters", Order = 0)]
        public int ATRFilterPeriod { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "ATR filter 1: unit", Description = "Points; Relative = ATR / ATR over the long length below (1 = normal); NATR = ATR / close x 100 (% of price).", GroupName = "05 - Volatility filters", Order = 1)]
        public DornellATRUnit ATRFilterUnit { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 10000.0)]
        [Display(Name = "ATR filter 1: minimum (in its unit; 0 = off)", GroupName = "05 - Volatility filters", Order = 2)]
        public double MinATR { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 10000.0)]
        [Display(Name = "ATR filter 1: maximum (in its unit; 0 = off)", GroupName = "05 - Volatility filters", Order = 3)]
        public double MaxATR { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "ATR filter 2: length (chart bars)", GroupName = "05 - Volatility filters", Order = 4)]
        public int ATRFilter2Period { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "ATR filter 2: unit", Description = "Points; Relative = ATR / ATR over the long length below (1 = normal); NATR = ATR / close x 100 (% of price).", GroupName = "05 - Volatility filters", Order = 5)]
        public DornellATRUnit ATRFilter2Unit { get; set; }

        [NinjaScriptProperty]
        [Range(1, 10000)]
        [Display(Name = "Relative unit: long ATR length (chart bars)", GroupName = "05 - Volatility filters", Order = 10)]
        public int RelativeATRPeriod { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 10000.0)]
        [Display(Name = "ATR filter 2: minimum (in its unit; 0 = off)", GroupName = "05 - Volatility filters", Order = 6)]
        public double MinATR2 { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 10000.0)]
        [Display(Name = "ATR filter 2: maximum (in its unit; 0 = off)", GroupName = "05 - Volatility filters", Order = 7)]
        public double MaxATR2 { get; set; }

        [NinjaScriptProperty]
        [Range(1, 250)]
        [Display(Name = "ATR filter 2: number of windows (1 = last closed bar only)", GroupName = "05 - Volatility filters", Order = 8)]
        public int ATRFilter2Windows { get; set; }

        [NinjaScriptProperty]
        [Range(1, 250)]
        [Display(Name = "ATR filter 2: interval between windows (chart bars)", GroupName = "05 - Volatility filters", Order = 9)]
        public int ATRFilter2Interval { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Area entries: 15m SMA above (long) / below (short) the 1h SMA", GroupName = "06 - SMA filter", Order = 0)]
        public bool AreaSMA1h { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Area entries: 15m SMA above (long) / below (short) the 4h SMA", GroupName = "06 - SMA filter", Order = 1)]
        public bool AreaSMA4h { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Cross entry: 15m SMA above (long) / below (short) the 1h SMA", GroupName = "06 - SMA filter", Order = 2)]
        public bool CrossSMA1h { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Cross entry: 15m SMA above (long) / below (short) the 4h SMA", GroupName = "06 - SMA filter", Order = 3)]
        public bool CrossSMA4h { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Main MACD entry: needs 10/72/10 area", GroupName = "07 - MACD area filter", Order = 0)]
        public bool MainNeedsMid { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Main MACD entry: needs 20/144/20 area", GroupName = "07 - MACD area filter", Order = 1)]
        public bool MainNeedsSlow { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "10/72/10 entry: needs main MACD area", GroupName = "07 - MACD area filter", Order = 2)]
        public bool MidNeedsMain { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "10/72/10 entry: needs 20/144/20 area", GroupName = "07 - MACD area filter", Order = 3)]
        public bool MidNeedsSlow { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "20/144/20 entry: needs main MACD area", GroupName = "07 - MACD area filter", Order = 4)]
        public bool SlowNeedsMain { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "20/144/20 entry: needs 10/72/10 area", GroupName = "07 - MACD area filter", Order = 5)]
        public bool SlowNeedsMid { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Cross entry: needs 10/72/10 area", GroupName = "07 - MACD area filter", Order = 6)]
        public bool CrossNeedsMid { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Cross entry: needs 20/144/20 area", GroupName = "07 - MACD area filter", Order = 7)]
        public bool CrossNeedsSlow { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable stop loss", GroupName = "08 - Stop loss", Order = 0)]
        public bool EnableStopLoss { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Stop loss type", Description = "Points, ATR or NATR: a stop order. MomentumEnd: no stop order; exits at market when the momentum ends.", GroupName = "08 - Stop loss", Order = 1)]
        public DornellStopType StopType { get; set; }

        [NinjaScriptProperty]
        [Range(0.25, 1000.0)]
        [Display(Name = "Type Points: points from entry", GroupName = "08 - Stop loss", Order = 2)]
        public double StopPoints { get; set; }

        [NinjaScriptProperty]
        [Range(0.1, 100.0)]
        [Display(Name = "Type ATR: x ATR at entry", GroupName = "08 - Stop loss", Order = 3)]
        public double StopATR { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "Type ATR: ATR length (chart bars)", GroupName = "08 - Stop loss", Order = 4)]
        public int StopATRPeriod { get; set; }

        [NinjaScriptProperty]
        [Range(0.01, 10.0)]
        [Display(Name = "Type NATR: % of entry price", Description = "Stop distance in % of the entry price, like the NATR unit of the ATR filters: 0.2 = 14 points at 7000, 9 points at 4500.", GroupName = "08 - Stop loss", Order = 5)]
        public double StopNATR { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Type MomentumEnd: keep holding while the 10/72/10 momentum is active", GroupName = "08 - Stop loss", Order = 6)]
        public bool HoldOnMidArea { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Type MomentumEnd: keep holding while the 20/144/20 momentum is active", GroupName = "08 - Stop loss", Order = 7)]
        public bool HoldOnSlowArea { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable target 1", GroupName = "09 - Target 1 (move stop)", Order = 0)]
        public bool EnableTarget1 { get; set; }

        [NinjaScriptProperty]
        [Range(0.25, 1000.0)]
        [Display(Name = "Target 1 (points in profit)", GroupName = "09 - Target 1 (move stop)", Order = 1)]
        public double Target1Points { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 1000.0)]
        [Display(Name = "New stop: points below target 1", GroupName = "09 - Target 1 (move stop)", Order = 2)]
        public double Target1StopBelow { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable target 2", GroupName = "10 - Target 2 (trailing stop)", Order = 0)]
        public bool EnableTarget2 { get; set; }

        [NinjaScriptProperty]
        [Range(0.25, 1000.0)]
        [Display(Name = "Target 2 (points in profit)", GroupName = "10 - Target 2 (trailing stop)", Order = 1)]
        public double Target2Points { get; set; }

        [NinjaScriptProperty]
        [Range(0.1, 100.0)]
        [Display(Name = "Trailing distance (x ATR)", GroupName = "10 - Target 2 (trailing stop)", Order = 2)]
        public double TrailATR { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Partial sale 1: sell (% of the contracts; 0 = off)", GroupName = "11 - Partial sales", Order = 0)]
        public double Partial1Percent { get; set; }

        [NinjaScriptProperty]
        [Range(0.25, 1000.0)]
        [Display(Name = "Partial sale 1: at (points in profit)", GroupName = "11 - Partial sales", Order = 1)]
        public double Partial1Points { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Partial sale 2: sell (% of the contracts; 0 = off)", GroupName = "11 - Partial sales", Order = 2)]
        public double Partial2Percent { get; set; }

        [NinjaScriptProperty]
        [Range(0.25, 1000.0)]
        [Display(Name = "Partial sale 2: at (points in profit)", GroupName = "11 - Partial sales", Order = 3)]
        public double Partial2Points { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable time exit", GroupName = "12 - Time exit", Order = 0)]
        public bool EnableTimeExit { get; set; }

        [NinjaScriptProperty]
        [Range(1, 10000)]
        [Display(Name = "After (minutes from entry)", GroupName = "12 - Time exit", Order = 1)]
        public int TimeExitMinutes { get; set; }

        [NinjaScriptProperty]
        [Range(0.25, 1000.0)]
        [Display(Name = "Exit if best move has not reached (points)", GroupName = "12 - Time exit", Order = 2)]
        public double TimeExitMinPoints { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "Chart SMA: length", GroupName = "13 - Moving averages", Order = 0)]
        public int SMAChartPeriod { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Chart SMA: show", GroupName = "13 - Moving averages", Order = 1)]
        public bool ShowSMAChart { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "15m SMA: length", GroupName = "13 - Moving averages", Order = 2)]
        public int SMA15mPeriod { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "15m SMA: show", GroupName = "13 - Moving averages", Order = 3)]
        public bool ShowSMA15m { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "1h SMA: length", GroupName = "13 - Moving averages", Order = 4)]
        public int SMA1hPeriod { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "1h SMA: show", GroupName = "13 - Moving averages", Order = 5)]
        public bool ShowSMA1h { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "4h SMA: length", GroupName = "13 - Moving averages", Order = 6)]
        public int SMA4hPeriod { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "4h SMA: show", GroupName = "13 - Moving averages", Order = 7)]
        public bool ShowSMA4h { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show momentum shading", GroupName = "14 - Chart display", Order = 0)]
        public bool ShowShading { get; set; }

        [NinjaScriptProperty]
        [Range(0, 100)]
        [Display(Name = "Shading opacity (%)", GroupName = "14 - Chart display", Order = 1)]
        public int ShadingOpacity { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show momentum labels", GroupName = "14 - Chart display", Order = 2)]
        public bool ShowLabels { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show rejected entries", GroupName = "14 - Chart display", Order = 3)]
        public bool ShowRejected { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show info box", GroupName = "14 - Chart display", Order = 4)]
        public bool ShowInfo { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Export trades and trade paths (CSV)", GroupName = "15 - Research export", Order = 0)]
        public bool EnableExport { get; set; }

        [NinjaScriptProperty]
        [Range(1, 200)]
        [Display(Name = "Chart SMA slope at entry: over (chart bars)", GroupName = "15 - Research export", Order = 6)]
        public int SlopeBars { get; set; }

        [NinjaScriptProperty]
        [Range(2, 200)]
        [Display(Name = "Efficiency ratio filter: over (chart bars)", GroupName = "05 - Volatility filters", Order = 19)]
        public int ERBars { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 1.0)]
        [Display(Name = "Efficiency ratio filter: maximum, either direction (0 to 1; 0 = off)", GroupName = "05 - Volatility filters", Order = 20)]
        public double MaxER { get; set; }

        [NinjaScriptProperty]
        [Range(2, 200)]
        [Display(Name = "Bollinger width filter: Bollinger length (chart bars)", GroupName = "05 - Volatility filters", Order = 11)]
        public int BBPeriod { get; set; }

        [NinjaScriptProperty]
        [Range(0.1, 10.0)]
        [Display(Name = "Bollinger width filter: standard deviations", GroupName = "05 - Volatility filters", Order = 12)]
        public double BBStdDev { get; set; }

        [NinjaScriptProperty]
        [Range(1, 200)]
        [Display(Name = "Bollinger width filter: average over (chart bars)", GroupName = "05 - Volatility filters", Order = 13)]
        public int BBWidthBars { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 10000.0)]
        [Display(Name = "Bollinger width filter: minimum (points; 0 = off)", GroupName = "05 - Volatility filters", Order = 14)]
        public double MinBBWidth { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 10000.0)]
        [Display(Name = "Bollinger width filter: maximum (points; 0 = off)", GroupName = "05 - Volatility filters", Order = 15)]
        public double MaxBBWidth { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "ATR filter 1 OR Bollinger width filter (one passing is enough)", GroupName = "05 - Volatility filters", Order = 16)]
        public bool ATR1OrBB { get; set; }

        [NinjaScriptProperty]
        [Range(1, 250)]
        [Display(Name = "Bollinger shrink filter: over (chart bars)", GroupName = "05 - Volatility filters", Order = 17)]
        public int BBShrinkBars { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Bollinger shrink filter: no entry if the width shrank more than (%; 0 = off)", GroupName = "05 - Volatility filters", Order = 18)]
        public double MaxBBShrinkPct { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Export folder (empty = Documents\\NinjaTrader 8\\Research)", GroupName = "15 - Research export", Order = 1)]
        public string ExportFolder { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Make trade-path chart when done (runs Python)", GroupName = "15 - Research export", Order = 2)]
        public bool RunPythonChart { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Python (python.exe)", GroupName = "15 - Research export", Order = 3)]
        public string PythonExe { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Chart script (Dornell_Trade_Paths.py)", GroupName = "15 - Research export", Order = 4)]
        public string PythonScript { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Chart options (e.g. --max-minutes 180 --type Area)", GroupName = "15 - Research export", Order = 5)]
        public string PythonArgs { get; set; }

        // Used only by the optimizer fitness "Dornell: best within limits"
        // (OptimizationFitnesses/DornellLimits.cs); they do not change trading.
        [NinjaScriptProperty]
        [Display(Name = "Rank by", GroupName = "16 - Optimizer limits", Order = 0)]
        public DornellOptimizeTarget OptTarget { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 1.0)]
        [Display(Name = "Minimum R squared (0 to 1; 0 = off)", GroupName = "16 - Optimizer limits", Order = 1)]
        public double OptMinR2 { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Maximum probability (%; lower = less likely chance; 100 = off)", GroupName = "16 - Optimizer limits", Order = 2)]
        public double OptMaxProbability { get; set; }

        [NinjaScriptProperty]
        [Range(0, 100000)]
        [Display(Name = "Minimum number of trades (0 = off)", GroupName = "16 - Optimizer limits", Order = 3)]
        public int OptMinTrades { get; set; }
        #endregion
    }
}
