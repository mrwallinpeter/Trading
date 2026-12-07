#region Using declarations
using System;
using System.ComponentModel.DataAnnotations;
using System.Windows.Media;
using System.Text;
using System.IO;
using System.Globalization;
using System.Reflection;
using NinjaTrader.Cbi;
using NinjaTrader.Data;
using NinjaTrader.Gui.Tools;
using NinjaTrader.Gui.Chart;
using System.Collections.Generic;
using NinjaTrader.NinjaScript;
using NinjaTrader.NinjaScript.Indicators;
using NinjaTrader.NinjaScript.DrawingTools;
#endregion

namespace NinjaTrader.NinjaScript.Strategies
{
    // Shared base of Dornell_Trend and Dornell_Momentum: data series, trend MAs and regime,
    // order handling and the hooks the two strategies implement. Abstract: not listed as a strategy.
    // The other parts of this class: Dornell_Base.Trend/Filters/Exits/Chart/Research.cs.
    public abstract partial class Dornell_Base : Strategy
    {
        protected ISeries<double>[] ma;
        protected int[] periods;
        protected double[] latest = new double[6];
        protected double slope5m;
        protected bool[] ready = new bool[6];
        protected int marketRegime;
        protected DateTime trendSessionOpen = DateTime.MinValue;
        protected bool trendSessionActive;
        protected double latestSlope5m = double.NaN, slope15m = double.NaN;
        protected int rising5m, falling5m, lastCounted5m = -1;
        protected ISeries<double> ma3m;
        protected ATR atr;
        protected RSI entryRSI;
        protected double cachedEntryRSI = double.NaN;
        protected string activeSignal;
        protected double activeATRMultiplier;
        protected bool entryPending, exitPending;
        protected bool partialProfitSubmitted;
        protected DateTime quickExitEntryTime = DateTime.MinValue;
        protected int quickExitBarsSeen;
        protected bool progressExitChecked;
        // 5m entry decisions waiting for the higher-timeframe bars with the same timestamp.
        protected bool primaryDecisionPending;
        protected DateTime primaryDecisionTime = DateTime.MinValue;
        protected int initialStopTicks;
        protected double initialStructuralStop = double.NaN;
        protected double bestClose = double.NaN, stopPrice = double.NaN;
        protected bool validChart;
        protected Series<int> alignmentHistory;
        protected Brush regimeBullBrush, regimeBearBrush, regimeNeutralBrush;
        protected volatile int regimeBarsRecorded;
        protected volatile int visibleDiagnosticCount;

        protected Brush MakeRegimeBrush(Color color)
        {
            var brush = new SolidColorBrush(Color.FromArgb((byte)Math.Round(255.0 * AlignmentStripOpacity / 100.0), color.R, color.G, color.B));
            brush.Freeze();
            return brush;
        }

        protected class CrossNote
        {
            public string Title;
            public List<DiagLine> Lines = new List<DiagLine>();
            public double Low;
            public int Color;
        }

        protected class DiagLine
        {
            public string Text;
            public bool Passed;
            public bool Informational;
        }
        protected readonly object crossNoteLock = new object();
        protected readonly SortedDictionary<int, List<CrossNote>> crossNotes = new SortedDictionary<int, List<CrossNote>>();

        protected TimeZoneInfo swedishEntryZone;
        protected TimeZoneInfo platformEntryZone;
        // Clock that defines the trading session (trend reset, session flatten).
        protected TimeZoneInfo sessionZone;
        protected int sessionOpenHour;

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                AlignMA1MA2 = true;
                AlignMA1MA3 = false;
                AlignMA1MA4 = false;
                AlignMA1MA5 = false;
                AlignMA2MA3 = true;
                AlignMA2MA4 = false;
                AlignMA2MA5 = false;
                AlignMA3MA4 = true;
                AlignMA3MA5 = false;
                AlignMA4MA5 = true;
                Calculate = Calculate.OnBarClose;
                IsOverlay = true;
                ScaleJustification = NinjaTrader.Gui.Chart.ScaleJustification.Right;
                DrawOnPricePanel = true;
                EntriesPerDirection = 1;
                EntryHandling = EntryHandling.AllEntries;
                IsExitOnSessionCloseStrategy = false;
                BarsRequiredToTrade = 0;
                MaximumBarsLookBack = MaximumBarsLookBack.Infinite;
                EnableNoTradeWindow1 = false; NoTradeStart1 = "00:00"; NoTradeEnd1 = "00:00";
                EnableNoTradeWindow2 = false; NoTradeStart2 = "00:00"; NoTradeEnd2 = "00:00";
                EnableSteppedProfitProtection = false; ProfitProtectionStart = 10; ProfitProtectionSpacing = 5; ProfitProtectionPercent = 40;
                ProfitProtectionUsePoints = false; ProfitProtectionGivebackPoints = 5.0;
                EnablePartialProfitTaking = false; PartialProfitTarget = 10; PartialProfitPercent = 50;
                EnableResearchMode = false;
                ResearchExportDirectory = @"C:\Users\mrwal\Dropbox\Trading\NinjaTrader\ResearchStatistics";
                EnableQuickExit = false; QuickExitPoints = 3.0; QuickExitBars = 3;
                EnableProgressExit = false; ProgressExitMinutes = 30; ProgressExitMinPoints = 2.0;
                ATRPeriod = 14; ATRMultiplier = 3; TradeQuantity = 1;
                EnableRSIEntryFilter = false; RSIEntryPeriod = 14;
                LongRSIMin = 40; LongRSIMax = 70; ShortRSIMin = 30; ShortRSIMax = 60;
                EnableGlobalProfitTarget = false; GlobalProfitTargetPoints = 30.0;
                TrendMinSlope5m = 0.3; TrendMaxOpposingSlope5m = 0.2;
                EnableTrendSlope15m = true; TrendSlope15mLookback = 2; TrendOpposingBars5m = 4;
                UseCmeSessionClock = true;
                EnableSessionFlatten = false; SessionFlattenMinutes = 5;
                ShowDashboard = true;
                ShowCrossLabels = true;
                ShowAlignmentStrips = true;
                SidewaysMinSlope = -0.2; SidewaysMaxSlope = 0.2;
                AlignmentStripOpacity = 12;
                MA1Period = 20; MA1UseEMA = true; MA1Window = 5; MA1Windows = 4; MA1Spacing = 2;
                AddPlot(Brushes.DodgerBlue, "MA1");
                MA2Period = 20; MA2UseEMA = true;
                AddPlot(Brushes.Orange, "MA2");
                MA3Period = 20; MA3UseEMA = true;
                AddPlot(Brushes.LimeGreen, "MA3");
                MA4Period = 20; MA4UseEMA = true;
                AddPlot(Brushes.MediumPurple, "MA4");
                MA5Period = 20; MA5UseEMA = true;
                AddPlot(Brushes.IndianRed, "MA5");
                MA6Period = 20; MA6UseEMA = true;
                AddPlot(Brushes.DeepPink, "MA6");
                SetEntryDefaults();
            }
            else if (State == State.Configure)
            {
                AddDataSeries(BarsPeriodType.Minute, 15);
                AddDataSeries(BarsPeriodType.Minute, 60);
                AddDataSeries(BarsPeriodType.Minute, 240);
                AddDataSeries(BarsPeriodType.Day, 1);
                AddDataSeries(BarsPeriodType.Minute, 1);
                AddDataSeries(BarsPeriodType.Minute, 3);
            }
            else if (State == State.DataLoaded)
            {
                swedishEntryZone = TimeZoneInfo.FindSystemTimeZoneById("W. Europe Standard Time");
                platformEntryZone = NinjaTrader.Core.Globals.GeneralOptions.TimeZoneInfo;
                // CME Globex: session 17:00-16:00 Chicago time, daily halt 16:00-17:00.
                sessionZone = UseCmeSessionClock
                    ? TimeZoneInfo.FindSystemTimeZoneById("Central Standard Time") : swedishEntryZone;
                sessionOpenHour = UseCmeSessionClock ? 17 : 23;
                lock (crossNoteLock) crossNotes.Clear();
                marketRegime = 0;
                trendSessionOpen = DateTime.MinValue; trendSessionActive = false;
                primaryDecisionPending = false; primaryDecisionTime = DateTime.MinValue;
                slope5m = latestSlope5m = slope15m = double.NaN;
                rising5m = falling5m = 0; lastCounted5m = -1;
                alignmentHistory = new Series<int>(this, MaximumBarsLookBack.Infinite);
                regimeBarsRecorded = visibleDiagnosticCount = 0;
                regimeBullBrush = MakeRegimeBrush(Colors.ForestGreen);
                regimeBearBrush = MakeRegimeBrush(Colors.Firebrick);
                regimeNeutralBrush = MakeRegimeBrush(Colors.Gray);
                validChart = BarsPeriod.BarsPeriodType == BarsPeriodType.Minute && BarsPeriod.Value == 5;
                if (!validChart) { Print(Name + ": requires a 5-minute primary series"); return; }
                if (!ConfigureEntries()) { validChart = false; return; }
                periods = new int[] {MA1Period,MA2Period,MA3Period,MA4Period,MA5Period};
                bool[] ema = {MA1UseEMA,MA2UseEMA,MA3UseEMA,MA4UseEMA,MA5UseEMA};
                ma = new ISeries<double>[5];
                for (int i=0;i<5;i++)
                    ma[i] = ema[i] ? (ISeries<double>)EMA(Closes[i], periods[i]) : SMA(Closes[i], periods[i]);
                ma3m = MA6UseEMA ? (ISeries<double>)EMA(Closes[6], MA6Period) : SMA(Closes[6], MA6Period);
                // ATR needs the bar series (High/Low/Close); a close-only input gives |close - prior close|.
                atr = ATR(BarsArray[0], ATRPeriod);
                if (EnableRSIEntryFilter) entryRSI = RSI(Closes[0], RSIEntryPeriod, 1);
                cachedEntryRSI = double.NaN;
                ResearchOpen();
            }
            else if (State == State.Terminated) ResearchClose();
        }

        // ---- Hooks implemented by the concrete strategies ----

        // Name, Description and the defaults of the strategy's own parameters.
        protected abstract void SetEntryDefaults();

        // Strategy-specific indicators and validation (State.DataLoaded). Return false to disable the strategy.
        protected abstract bool ConfigureEntries();

        // True for the strategy's own entry order (signal) names.
        protected abstract bool IsEntrySignal(string name);

        // Entry filters that cache readings when their native bars close (called for every series).
        protected virtual void UpdateEntryFilters(int b) { }

        // Called on every completed 15m bar after the shared MA/regime update.
        protected virtual void OnFifteenMinuteBar() { }

        // Called on every completed 5m bar after the regime shading, before the 5m entry decisions.
        protected virtual void OnPrimaryBarClosed(int regime) { }

        // 5m entry decisions (run on the 5m bar or deferred to its 1m bar, see DeferPrimaryDecisions).
        protected virtual void RunPrimaryDecisions() { }

        // True: run RunPrimaryDecisions after the 15m/1h/4h bars with the same timestamp have closed.
        protected virtual bool DeferPrimaryDecisions { get { return false; } }

        // Called on every completed 1m (5) and 3m (6) bar after the exit management.
        protected virtual void OnFastBar(int b) { }

        // Extra research indicators (called while the research export opens).
        protected virtual void ResearchOpenExtra() { }

        protected override void OnBarUpdate()
        {
            if (!validChart) return;
            int b = BarsInProgress;
            try { ProcessBar(); }
            finally { if (researchWriters != null) ResearchSafe(() => ResearchBar(b)); }
        }

        private void ProcessBar()
        {
            int b = BarsInProgress;
            if (b == 0 || b == 1 || b == 5 || b == 6) { UpdateTrendSession(b); if (researchWriters != null) ResearchSafe(() => ResearchRegime(b)); }
            // Strategy-specific entry filters cache their readings when their native bars close.
            UpdateEntryFilters(b);
            // Cache only completed primary (5m) closes.
            if (b == 0 && EnableRSIEntryFilter && CurrentBars[0] >= RSIEntryPeriod)
                cachedEntryRSI = entryRSI[0];
            if (b >= 5)
            {
                // Series 5 (1m) is processed after the 15m/1h/4h/daily bars that share the
                // 5m timestamp, so the deferred 5m decisions now see their fresh MA values.
                if (b == 5 && primaryDecisionPending && Times[5][0] >= primaryDecisionTime)
                {
                    primaryDecisionPending = false;
                    RunPrimaryDecisions();
                }
                if (b == 6 && CurrentBars[6] >= MA6Period - 1)
                {
                    latest[5] = ma3m[0];
                    ready[5] = true;
                    UpdateMarketRegime();
                    if (researchWriters != null) ResearchSafe(() => ResearchRegime(b));
                }
                if (b == 5)
                {
                    // Session flatten, quick exit, progress exit, partial profit, then
                    // trailing: the first one that acts skips the rest this minute.
                    bool handled = TrySessionFlatten()
                        || TryQuickExit(Closes[5][0])
                        || TryProgressExit(Closes[5][0])
                        || TryPartialProfitTaking(Closes[5][0]);
                    // Series 5 is the 1-minute series. Manage existing stops once per minute,
                    // independently of the selected entry-confirmation timeframe.
                    if (!handled && !exitPending && Position.MarketPosition != MarketPosition.Flat
                        && CurrentBars[0] >= ATRPeriod - 1)
                    {
                        double distance = activeATRMultiplier * atr[0];
                        if (!double.IsNaN(distance) && !double.IsInfinity(distance) && distance > 0)
                            UpdateTrailingStop(distance, Closes[5][0]);
                    }
                }
                // Always run, so entry state (e.g. the C1/C2 crossings) sees every bar
                // even when an exit acted above.
                OnFastBar(b);
                return;
            }
            // Update native MA values and slopes before evaluating the shared regime.
            int span = b == 0 ? MA1Window - 1 + (MA1Windows - 1) * MA1Spacing :
                b == 1 && EnableTrendSlope15m ? TrendSlope15mLookback : 0;
            if (CurrentBars[b] >= periods[b] - 1 + span)
            {
                latest[b] = ma[b][0];
                if (b == 0 && TrendWindowReady(0, span))
                {
                    double sum = 0;
                    for (int j = 0; j < MA1Windows; j++)
                    {
                        int offset = j * MA1Spacing;
                        sum += (ma[0][offset] - ma[0][offset + MA1Window - 1]) / (MA1Window - 1);
                    }
                    slope5m = sum / MA1Windows;
                    latestSlope5m = (ma[0][0] - ma[0][MA1Window - 1]) / (MA1Window - 1);
                }
                if (b == 0 && TrendWindowReady(0, 1))
                {
                    if (lastCounted5m != CurrentBars[0])
                    {
                        lastCounted5m = CurrentBars[0];
                        double change = ma[0][0] - ma[0][1];
                        rising5m = change > 0 ? Math.Min(rising5m + 1, TrendOpposingBars5m) : 0;
                        falling5m = change < 0 ? Math.Min(falling5m + 1, TrendOpposingBars5m) : 0;
                    }
                }
                if (b == 1 && CurrentBars[1] >= periods[1] - 1 + TrendSlope15mLookback
                    && TrendWindowReady(1, TrendSlope15mLookback))
                    slope15m = (ma[1][0] - ma[1][TrendSlope15mLookback]) / TrendSlope15mLookback;
                ready[b] = true;
                UpdateMarketRegime();
                if (researchWriters != null) ResearchSafe(() => ResearchRegime(b));
            }
            if (b == 1) OnFifteenMinuteBar();
            if (b != 0) return;
            for (int i=0;i<5;i++)
            {
                if (!ready[i]) return;
                Values[i][0] = latest[i];
            }
            if (ready[5]) Values[5][0] = latest[5];
            // Shared persistent market regime.
            int regime = marketRegime;
            int visualRegime = IsSlopeSideways() ? 0 : regime == 0 ? 2 : regime;
            alignmentHistory[0] = visualRegime;
            regimeBarsRecorded++;
            if (ChartControl != null && ShowAlignmentStrips && AlignmentStripOpacity > 0)
                BackBrush = visualRegime == 1 ? regimeBullBrush : visualRegime == -1 ? regimeBearBrush : visualRegime == 0 ? regimeNeutralBrush : null;
            OnPrimaryBarClosed(regime);
            // NinjaTrader processes the primary 5m bar before secondary bars with the same
            // timestamp, so at :00/:15/:30/:45 the 15m/1h/4h MAs here are still one bar old.
            // A strategy can defer its 5m decisions to the 1m bar of this timestamp (processed
            // after them). A pending decision whose 1m bar never came is replaced by this newer one.
            if (DeferPrimaryDecisions)
            {
                primaryDecisionPending = true;
                primaryDecisionTime = Times[0][0];
            }
            else RunPrimaryDecisions();
        }

        // A managed limit target is measured from the entry execution in ticks.
        // The global target takes precedence over the strategy's own target (0 = none).
        protected void ConfigureFullProfitTarget(double strategyTargetPoints)
        {
            double points = EnableGlobalProfitTarget ? GlobalProfitTargetPoints : strategyTargetPoints;
            if (points <= 0 || TickSize <= 0) return;
            double ticks = Math.Max(1, Math.Ceiling(points / TickSize));
            if (researchWriters != null) ResearchSafe(() => ResearchRiskRequest("full_target", "Ticks", ticks, points));
            SetProfitTarget(activeSignal, CalculationMode.Ticks, ticks);
        }

        // Start the early-exit window at the first actual entry execution, not signal submission.
        protected override void OnExecutionUpdate(Execution execution, string executionId,
            double price, int quantity, MarketPosition marketPosition, string orderId, DateTime time)
        {
            if (execution == null || execution.Order == null || quantity <= 0) return;
            if (researchWriters != null) ResearchSafe(() => ResearchFill(execution, executionId, price, quantity, marketPosition, orderId, time));
            if (quickExitEntryTime == DateTime.MinValue && !string.IsNullOrEmpty(activeSignal)
                && execution.Order.Name == activeSignal
                && (execution.Order.OrderAction == OrderAction.Buy || execution.Order.OrderAction == OrderAction.SellShort))
            {
                quickExitEntryTime = time;
                quickExitBarsSeen = 0;
                progressExitChecked = false;
            }
        }

        // A filled exit (trail, quick, progress, time, stop or target) leaves the position flat:
        // clear the pending-exit flag so later entries (C5 checks it) are not blocked.
        protected override void OnPositionUpdate(Position position, double averagePrice,
            int quantity, MarketPosition marketPosition)
        {
            if (marketPosition == MarketPosition.Flat)
                exitPending = false;
        }

        protected override void OnOrderUpdate(Order order, double limitPrice, double stopPriceValue,
            int quantity, int filled, double averageFillPrice, OrderState orderState,
            DateTime time, ErrorCode error, string comment)
        {
            if (order == null) return;
            if (researchWriters != null) ResearchSafe(() => ResearchOrder(order, limitPrice, stopPriceValue, quantity, filled, averageFillPrice, orderState, time, error, comment));
            if (IsEntrySignal(order.Name))
            {
                if (orderState == OrderState.Filled || orderState == OrderState.Cancelled || orderState == OrderState.Rejected)
                    entryPending = false;
            }
            // Retry only a wholly unfilled cancelled/rejected partial exit, not a partially filled one.
            if (order.Name == "PartialProfitExit" && filled == 0
                && (orderState == OrderState.Cancelled || orderState == OrderState.Rejected))
                partialProfitSubmitted = false;
            if (order.Name == "ProgressExit" && (orderState == OrderState.Cancelled || orderState == OrderState.Rejected))
            { exitPending = false; progressExitChecked = false; }
            if ((order.Name == "ATRTrailExit" || order.Name == "QuickExit" || order.Name == "SessionFlatten") && (orderState == OrderState.Cancelled || orderState == OrderState.Rejected))
                exitPending = false;
        }
    }
}
