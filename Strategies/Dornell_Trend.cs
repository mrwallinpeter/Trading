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
    // Trend strategy: C1/C2 pullback entries, C4 consolidation breakout and C5 reversal,
    // with their ATR-window, MACD and price-slope filters. Shared logic: Dornell_Base.
    public class Dornell_Trend : Dornell_Base
    {
        private double minEntryPriceSlope = double.NaN, maxEntryPriceSlope = double.NaN;
        private int minPriceWindow, maxPriceWindow;
        private int[,] armed = {{-1,-1},{-1,-1}};
        // Diagnostic history only; never used to determine trade eligibility.
        private int[,] lastPullbackStart = {{-1,-1},{-1,-1}};
        private string[,] pullbackStatus = {{"not armed","not armed"},{"not armed","not armed"}};
        private double[] priorDistance = {double.NaN,double.NaN};
        private int confirmationBip;
        private int[,] confirmationStart = {{-1,-1},{-1,-1}};
        private double[,] signalExtreme = new double[2,2];
        private int[,] confirmationAge = new int[2,2];
        private int[,] completedPullbackAge = new int[2,2];
        private int c4Start = -1, c4Direction, c4Length;
        private double c4High, c4Low;
        private int c5CrossBar = -1, c5Direction;
        private double c5PriorMA = double.NaN, c5Extreme;
        private readonly double[] c5PriorPrice = { double.NaN, double.NaN };
        private readonly double[] c5CrossPrice = { double.NaN, double.NaN };
        private ATR entryFilterATR;
        private MACD entryMACD15m, entryMACD1h;
        private double cachedMACD15m = double.NaN, cachedMACD1h = double.NaN;
        private double priorMACD15m = double.NaN, priorMACD1h = double.NaN;
        private double maxWindowATR = double.NaN;
        private int maxATRWindow;

        protected override void SetEntryDefaults()
        {
            Name = "Dornell_Trend";
            Description = "Trend entries: C1/C2 pullbacks, C4 consolidation breakout and C5 reversal.";
            PullbackStopBufferATR = 0.25;
            EnableC1Long = EnableC2Long = EnableC1Short = EnableC2Short = true;
            C1LongMaxPullbackBars = C2LongMaxPullbackBars = C1MaxPullbackBars = C2MaxPullbackBars = 5;
            EntryConfirmationMinutes = 5; MaximumEntryConfirmationCandles = 3; MinimumPullbackCandles = 2;
            EnableC4 = true; C4MinCandles = 4; C4MaxCandles = 8; C4MaxRange = 8; C4BreakoutDistance = 0.25; C4BreakoutCandles = 3; C4StopBuffer = 1;
            C4MinSlope = 0.5;
            EnableC5A = EnableC5B = true;
            C5MaxCrossBars = 12; C5PriceMultiplier = 3.0; C5MinSlope = 0.6;
            EnableATRWindowFilter = false;
            ATRWindowSize = 5; ATRWindows = 3;
            ATRWindowSpacing = 2; ATRWindowMaximum = 8.0;
            EnableMACD15mFilter = EnableMACD1hFilter = false;
            EntryMACD15mFast = EntryMACD1hFast = 5;
            EntryMACD15mSlow = EntryMACD1hSlow = 36;
            EntryMACD15mSignal = EntryMACD1hSignal = 5;
            EntryMACD15mLookback = EntryMACD1hLookback = 3;
            EnablePriceSlopeFilter = true; PriceSlopeLookback = 4; PriceSlopeMultiplier = 2.0; PriceSlopeWindows = 3; PriceSlopeSpacing = 1;
            EvaluateAfterHigherTimeframes = true;
        }

        protected override bool ConfigureEntries()
        {
            c5CrossBar = -1; c5Direction = 0; c5PriorMA = double.NaN;
            for (int i = 0; i < 2; i++) c5PriorPrice[i] = c5CrossPrice[i] = double.NaN;
            if (EntryConfirmationMinutes != 1 && EntryConfirmationMinutes != 3 && EntryConfirmationMinutes != 5)
            { Print(Name + ": Entry confirmation timeframe must be 1, 3 or 5 minutes."); return false; }
            if (EnableC4 && C4MinCandles > C4MaxCandles)
            { Print(Name + ": C4 disabled because minimum candles exceeds maximum."); }
            confirmationBip = EntryConfirmationMinutes == 1 ? 5 : EntryConfirmationMinutes == 3 ? 6 : 0;
            cachedMACD15m = cachedMACD1h = priorMACD15m = priorMACD1h = double.NaN;
            if (EnableMACD15mFilter) entryMACD15m = MACD(Closes[1], EntryMACD15mFast, EntryMACD15mSlow, EntryMACD15mSignal);
            if (EnableMACD1hFilter) entryMACD1h = MACD(Closes[2], EntryMACD1hFast, EntryMACD1hSlow, EntryMACD1hSignal);
            if (EnableATRWindowFilter) entryFilterATR = ATR(BarsArray[0], ATRWindowSize);
            maxWindowATR = double.NaN; maxATRWindow = 0;
            return true;
        }

        protected override bool IsEntrySignal(string name)
        {
            return name == "C5ALong" || name == "C5AShort" || name == "C5BLong" || name == "C5BShort"
                || name == "C4Long" || name == "C4Short"
                || name == "C1Long" || name == "C2Long" || name == "C1Short" || name == "C2Short";
        }

        protected override bool DeferPrimaryDecisions { get { return EvaluateAfterHigherTimeframes; } }

        // Cache histogram readings only when their native bars close; ATR windows and
        // price slopes only on completed primary (5m) bars.
        protected override void UpdateEntryFilters(int b)
        {
            if (b == 1 && EnableMACD15mFilter && CurrentBars[1] >= Math.Max(EntryMACD15mFast, EntryMACD15mSlow) + EntryMACD15mSignal - 1 + EntryMACD15mLookback)
            {
                cachedMACD15m = entryMACD15m.Diff[0];
                priorMACD15m = entryMACD15m.Diff[EntryMACD15mLookback];
            }
            if (b == 2 && EnableMACD1hFilter && CurrentBars[2] >= Math.Max(EntryMACD1hFast, EntryMACD1hSlow) + EntryMACD1hSignal - 1 + EntryMACD1hLookback)
            {
                cachedMACD1h = entryMACD1h.Diff[0];
                priorMACD1h = entryMACD1h.Diff[EntryMACD1hLookback];
            }
            if (b != 0) return;
            UpdateATRWindows();
            minEntryPriceSlope = maxEntryPriceSlope = double.NaN;
            minPriceWindow = maxPriceWindow = 0;
            int spanPrice = PriceSlopeLookback + (PriceSlopeWindows - 1) * PriceSlopeSpacing;
            if (EnablePriceSlopeFilter && CurrentBars[0] >= spanPrice)
            {
                minEntryPriceSlope = double.PositiveInfinity;
                maxEntryPriceSlope = double.NegativeInfinity;
                for (int w = 0; w < PriceSlopeWindows; w++)
                {
                    int offset = w * PriceSlopeSpacing;
                    double slope = (Closes[0][offset] - Closes[0][offset + PriceSlopeLookback]) / PriceSlopeLookback;
                    if (double.IsNaN(slope) || double.IsInfinity(slope))
                    { minEntryPriceSlope = maxEntryPriceSlope = double.NaN; break; }
                    if (slope < minEntryPriceSlope) { minEntryPriceSlope = slope; minPriceWindow = w; }
                    if (slope > maxEntryPriceSlope) { maxEntryPriceSlope = slope; maxPriceWindow = w; }
                }
            }
        }

        protected override void OnPrimaryBarClosed(int regime)
        {
            DrawC4QualifiedRange(regime);
        }

        // 5m entry decisions: C1/C2 (5m confirmation), C4 and C5. Uses only explicit
        // series-0 data, so it gives the same result from the 1m (series 5) context.
        protected override void RunPrimaryDecisions()
        {
            int regime = marketRegime;
            if (confirmationBip == 0) ProcessTrendConfirmation(0);
            ProcessC4(regime);
            ProcessC5();
        }

        // C1/C2 with a 1m or 3m confirmation timeframe.
        protected override void OnFastBar(int b)
        {
            if (b == confirmationBip && AllMAsReady()) ProcessTrendConfirmation(b);
        }

        // Draw the longest qualifying range as soon as its last candle closes.
        // Only in a detected trend with qualifying current 5m slope; independent of alignment, position and breakout.
        private void DrawC4QualifiedRange(int regime)
        {
            if (regime == 0 || !EnableC4 || ChartControl == null || C4MinCandles > C4MaxCandles) return;
            if (!ready[0]) return;
            double c4Slope = slope5m;
            if (!(regime * c4Slope >= C4MinSlope)) return;
            for (int n = Math.Min(C4MaxCandles, CurrentBars[0] + 1); n >= C4MinCandles; n--)
            {
                double h = double.NegativeInfinity, l = double.PositiveInfinity;
                for (int j = 0; j < n; j++)
                { h = Math.Max(h, Highs[0][j]); l = Math.Min(l, Lows[0][j]); }
                if (h - l > C4MaxRange) continue;
                Draw.Rectangle(this, "C4Detected_" + (CurrentBars[0] - n + 1), false,
                    n - 1, h, 0, l, Brushes.Goldenrod, Brushes.Goldenrod, 12);
                break;
            }
        }

        private void C4Rejection(string reason)
        {
            if (!ShowCrossLabels || ChartControl == null) return;
            var note = new CrossNote { Low = Lows[0][0], Color = 0,
                Title = "C4 - REJECTED" };
            AddDiagLine(note.Lines, reason, false);
            lock (crossNoteLock)
            {
                List<CrossNote> notes;
                if (!crossNotes.TryGetValue(CurrentBars[0], out notes))
                { notes = new List<CrossNote>(); crossNotes.Add(CurrentBars[0], notes); }
                notes.Add(note);
            }
        }

        // Breakout evaluation excludes the current candle from the range.
        private void ProcessC4(int regime)
        {
            if (!EnableC4 || C4MinCandles > C4MaxCandles || CurrentBars[0] < C4MinCandles)
            { c4Start = -1; return; }
            double close = Closes[0][0];
            bool flatNow = Position.MarketPosition == MarketPosition.Flat && !entryPending;
            if (c4Start >= 0)
            {
                string reason = !flatNow ? "Open position / pending order" :
                    c4Direction != regime ? "Trend regime changed" :
                    CurrentBars[0] - c4Start >= C4BreakoutCandles ? "Confirmation expired" :
                    (c4Direction > 0 ? close <= c4High : close >= c4Low) ? "Price returned inside range" : null;
                if (reason != null)
                { C4Rejection(reason); c4Start = -1; return; }
            }
            else
            {
                for (int n = Math.Min(C4MaxCandles, CurrentBars[0]); n >= C4MinCandles; n--)
                {
                    double h = double.NegativeInfinity, l = double.PositiveInfinity;
                    for (int j = 1; j <= n; j++)
                    { h = Math.Max(h, Highs[0][j]); l = Math.Min(l, Lows[0][j]); }
                    if (h - l > C4MaxRange) continue;
                    int direction = close > h ? 1 : close < l ? -1 : 0;
                    if (direction == 0) return;
                    if (!flatNow || direction != regime)
                    {
                        string reason = !flatNow ? "Open position / pending order" : "";
                        if (direction != regime)
                            reason += (reason.Length > 0 ? "; " : "") + (regime == 0 ? "Sideways regime" : "Breakout against trend");
                        C4Rejection(reason);
                        return;
                    }
                    c4Start = CurrentBars[0]; c4Direction = direction;
                    c4High = h; c4Low = l; c4Length = n;
                    break;
                }
                if (c4Start < 0) return;
            }
            bool isLong = c4Direction > 0;
            double high = c4High, low = c4Low;
            int selected = c4Length;
            int age = CurrentBars[0] - c4Start + 1;
            double breakout = isLong ? close - high : low - close;
            bool distanceOK = breakout > 0 && breakout + 1e-9 >= C4BreakoutDistance;
            bool alignment = CurrentAlignment() == regime;
            // C4 uses the same configured average-window slope as C1/C2.
            bool slopeReady = ready[0];
            double c4Slope = slopeReady ? slope5m : double.NaN;
            bool slope = slopeReady && regime * c4Slope >= C4MinSlope;
            bool colour = regime * (close - Opens[0][0]) > 0;
            bool priceOK = regime * (close - latest[0]) > 0;
            bool flat = Position.MarketPosition == MarketPosition.Flat && !entryPending;
            bool trailReady = CurrentBars[0] >= ATRPeriod - 1 && atr[0] > 0 && !double.IsInfinity(atr[0]);
            // ATR is used only by the existing trailing stop, not the C4 range or initial stop.
            double raw = isLong ? low - C4StopBuffer : high + C4StopBuffer;
            double stop = Instrument.MasterInstrument.RoundToTickSize(
                (isLong ? Math.Floor(raw / TickSize) : Math.Ceiling(raw / TickSize)) * TickSize);
            double reference = State == State.Realtime
                ? (isLong ? Math.Min(close, GetCurrentBid()) : Math.Max(close, GetCurrentAsk())) : close;
            bool stopOK = isLong ? stop < reference : stop > reference;
            bool priceSlopeOK = PassEntryPriceSlope(regime);
            bool submit = distanceOK && alignment && slope && colour && priceOK && flat && trailReady && stopOK && priceSlopeOK && PassATRWindows() && PassEntryTime() && PassEntryRSI(regime) && PassEntryMACD(regime);
            if (ShowCrossLabels && ChartControl != null)
            {
                var note = new CrossNote { Low = Lows[0][0], Color = submit ? 1 : 0,
                    Title = "C4 " + (isLong ? "LONG" : "SHORT") + (submit ? " - ENTRY" : age < C4BreakoutCandles ? " - WAITING" : " - REJECTED") };
                AddDiagLine(note.Lines, string.Format("Range: {0} candles, {1:0.00} pts (max {2:0.00})", selected, high-low, C4MaxRange), true);
                AddDiagLine(note.Lines, string.Format("High {0:0.00} / Low {1:0.00}", high, low), true);
                AddDiagLine(note.Lines, string.Format("Breakout: {0:0.00} / {1:0.00} pts", breakout, C4BreakoutDistance), distanceOK);
                AddDiagLine(note.Lines, string.Format("Confirmation candle: {0}/{1}", age, C4BreakoutCandles), true);
                AddDiagLine(note.Lines, "MA alignment", alignment);
                AddDiagLine(note.Lines, slopeReady
                    ? string.Format("5m slope (avg): {0:+0.000;-0.000;0.000} (req {1} {2:+0.000;-0.000;0.000})", c4Slope, isLong ? ">=" : "<=", regime * C4MinSlope)
                    : "5m slope: insufficient history", slope);
                AddRegimeDiagnostics(note.Lines, regime);
                AddDiagLine(note.Lines, "Directional candle", colour);
                AddDiagLine(note.Lines, "Price on trend side of 5m MA", priceOK);
                AddPriceSlopeDiagnostic(note.Lines, regime);
                AddATRWindowDiagnostic(note.Lines);
                AddEntryTimeDiagnostic(note.Lines);
                AddEntryRSIDiagnostic(note.Lines, regime);
                AddEntryMACDDiagnostic(note.Lines, regime);
                if (!flat) AddDiagLine(note.Lines, "No open position / pending order", false);
                if (!trailReady) AddDiagLine(note.Lines, "Trailing ATR ready", false);
                if (!stopOK) AddDiagLine(note.Lines, "Valid initial stop", false);
                lock (crossNoteLock)
                {
                    List<CrossNote> notes;
                    if (!crossNotes.TryGetValue(CurrentBars[0], out notes))
                    { notes = new List<CrossNote>(); crossNotes.Add(CurrentBars[0], notes); }
                    notes.Add(note);
                }
            }
            if (submit || age >= C4BreakoutCandles) c4Start = -1;
            if (!submit) return;
            quickExitEntryTime = DateTime.MinValue;
            quickExitBarsSeen = 0;
            partialProfitSubmitted = false;
            bestClose = stopPrice = double.NaN;
            exitPending = false;
            activeSignal = isLong ? "C4Long" : "C4Short";
            activeATRMultiplier = ATRMultiplier;
            initialStructuralStop = stop;
            if (researchWriters != null) ResearchSafe(() => ResearchRiskRequest("initial_stop", "Price", stop, null));
            SetStopLoss(activeSignal, CalculationMode.Price, stop, false);
            ConfigureFullProfitTarget(0);
            entryPending = true;
            if (isLong) EnterLong(0, TradeQuantity, activeSignal);
            else EnterShort(0, TradeQuantity, activeSignal);
        }

        // C5 is independent of regime and full MA alignment. All observations
        // are sampled on completed primary 5m bars using cached native MAs.
        private void ProcessC5()
        {
            if (!EnableC5A && !EnableC5B) return;
            if (!ready[0] || !ready[1] || !ready[2]) return;
            int bar = CurrentBars[0];
            double close = Closes[0][0];
            double maDistance = latest[0] - latest[1];
            int cross = c5PriorMA <= 0 && maDistance > 0 ? 1 :
                        c5PriorMA >= 0 && maDistance < 0 ? -1 : 0;
            double[] distances = { close - latest[1], close - latest[2] };
            if (cross != 0)
            {
                c5CrossBar = bar;
                c5Direction = cross;
                c5Extreme = cross > 0 ? Lows[0][0] : Highs[0][0];
                c5CrossPrice[0] = c5CrossPrice[1] = double.NaN;
            }
            c5PriorMA = maDistance;
            if (c5CrossBar >= 0 && (bar - c5CrossBar > C5MaxCrossBars || c5Direction * maDistance <= 0))
            {
                c5CrossBar = -1;
                c5CrossPrice[0] = c5CrossPrice[1] = double.NaN;
            }
            if (c5CrossBar >= 0)
            {
                int direction = c5Direction;
                c5Extreme = direction > 0 ? Math.Min(c5Extreme, Lows[0][0]) : Math.Max(c5Extreme, Highs[0][0]);
                for (int i = 0; i < 2; i++)
                {
                    if (direction * distances[i] <= 0) c5CrossPrice[i] = double.NaN;
                    else if (direction * c5PriorPrice[i] <= 0 && direction * distances[i] > 0)
                        c5CrossPrice[i] = close;
                }
                bool slopeOK = !double.IsNaN(slope5m) && !double.IsInfinity(slope5m)
                    && direction * slope5m > 0 && direction * slope5m >= C5MinSlope;
                double required = C5PriceMultiplier * Math.Abs(slope5m);
                bool flat = Position.MarketPosition == MarketPosition.Flat && !entryPending && !exitPending;
                bool atrOK = CurrentBars[0] >= ATRPeriod - 1 && atr[0] > 0 && !double.IsInfinity(atr[0]);
                // Prefer 1h confirmation if both alternatives qualify on the same close.
                for (int i = 1; i >= 0; i--)
                {
                    if (!(i == 0 ? EnableC5A : EnableC5B) || double.IsNaN(c5CrossPrice[i])) continue;
                    double movement = direction * (close - c5CrossPrice[i]);
                    bool follow = movement >= required && movement > 0;
                    bool sideOK = direction * distances[i] > 0;
                    double stop = double.NaN;
                    if (atrOK)
                    {
                        double raw = c5Extreme - direction * PullbackStopBufferATR * atr[0];
                        stop = Instrument.MasterInstrument.RoundToTickSize((direction > 0 ? Math.Floor(raw / TickSize) : Math.Ceiling(raw / TickSize)) * TickSize);
                    }
                    double reference = State == State.Realtime ? (direction > 0 ? Math.Min(close, GetCurrentBid()) : Math.Max(close, GetCurrentAsk())) : close;
                    bool stopOK = !double.IsNaN(stop) && !double.IsInfinity(stop) && direction * (reference - stop) > 0;
                    bool submit = slopeOK && follow && sideOK && flat && atrOK && stopOK && PassATRWindows() && PassEntryTime() && PassEntryRSI(direction) && PassEntryMACD(direction);
                    string signal = (i == 0 ? "C5A" : "C5B") + (direction > 0 ? "Long" : "Short");
                    if (ShowCrossLabels && ChartControl != null)
                    {
                        var note = new CrossNote { Low = Lows[0][0], Color = submit ? 1 : 0, Title = signal + (submit ? " - ENTRY" : " - WAITING") };
                        AddDiagLine(note.Lines, string.Format("MA cross age: {0}/{1} x 5m", bar - c5CrossBar, C5MaxCrossBars), true);
                        AddDiagLine(note.Lines, string.Format("Price beyond {0} MA; cross close {1:0.00}", i == 0 ? "15m" : "1h", c5CrossPrice[i]), sideOK);
                        AddDiagLine(note.Lines, string.Format("Follow-through: {0:0.00}/{1:0.00} pts", movement, required), follow);
                        AddDiagLine(note.Lines, string.Format("5m slope: {0:+0.000;-0.000;0.000} (directional min {1:0.000})", slope5m, C5MinSlope), slopeOK);
                        AddATRWindowDiagnostic(note.Lines);
                AddEntryTimeDiagnostic(note.Lines);
                AddEntryRSIDiagnostic(note.Lines, direction);
                AddEntryMACDDiagnostic(note.Lines, direction);
                        if (!flat) AddDiagLine(note.Lines, "No open position / pending order", false);
                        if (!atrOK || !stopOK) AddDiagLine(note.Lines, "Valid protective stop / ATR", false);
                        lock (crossNoteLock)
                        {
                            List<CrossNote> notes;
                            if (!crossNotes.TryGetValue(bar, out notes)) { notes = new List<CrossNote>(); crossNotes.Add(bar, notes); }
                            notes.Add(note);
                        }
                    }
                    if (!submit) continue;
                    quickExitEntryTime = DateTime.MinValue;
                    quickExitBarsSeen = 0;
                    partialProfitSubmitted = false;
                    bestClose = stopPrice = double.NaN;
                    exitPending = false;
                    activeSignal = signal;
                    activeATRMultiplier = ATRMultiplier;
                    initialStructuralStop = stop;
                    if (researchWriters != null) ResearchSafe(() => ResearchRiskRequest("initial_stop", "Price", stop, null));
                    SetStopLoss(activeSignal, CalculationMode.Price, stop, false);
                    ConfigureFullProfitTarget(0);
                    entryPending = true;
                    c5CrossBar = -1; // One submission per MA crossover, across both variants.
                    c5CrossPrice[0] = c5CrossPrice[1] = double.NaN;
                    if (direction > 0) EnterLong(0, TradeQuantity, activeSignal);
                    else EnterShort(0, TradeQuantity, activeSignal);
                    break;
                }
            }
            for (int i = 0; i < 2; i++) c5PriorPrice[i] = distances[i];
        }

        private void ProcessTrendConfirmation(int b)
        {
            int order = CurrentAlignment();
            int regime = marketRegime;
            int trend = regime != 0 && order == regime ? regime : 0;
            int bar = CurrentBars[b];
            bool[] longs = new bool[2], shorts = new bool[2];
            bool[,] show = new bool[2,2];
            int[] oldLong = new int[2], oldShort = new int[2];
            for (int i=0;i<2;i++)
            {
                double d = Closes[b][0] - latest[i];
                bool crossUp = priorDistance[i] <= 0 && d > 0;
                bool crossDown = priorDistance[i] >= 0 && d < 0;
                oldLong[i] = armed[i,0]; oldShort[i] = armed[i,1];
                longs[i] = ConfirmPullback(i,0,1,b,order,trend,crossDown,crossUp,d,
                    i==0 ? EnableC1Long : EnableC2Long, i==0 ? C1LongMaxPullbackBars : C2LongMaxPullbackBars, out show[i,0]);
                shorts[i] = ConfirmPullback(i,1,-1,b,order,trend,crossUp,crossDown,d,
                    i==0 ? EnableC1Short : EnableC2Short, i==0 ? C1MaxPullbackBars : C2MaxPullbackBars, out show[i,1]);
                priorDistance[i] = d;
            }
            if (ShowCrossLabels && ChartControl != null)
                for (int i=0;i<2;i++)
                    for (int side=0;side<2;side++)
                        if (show[i,side] && regime == (side==0 ? 1 : -1))
                            DrawCrossLabel(i,side==0 ? 1 : -1,order,oldLong[i],oldShort[i],longs[0],longs[1],shorts[0],shorts[1]);
            if (longs[0] || longs[1] || shorts[0] || shorts[1])
                ProcessTrade(shorts[0],shorts[1],longs[0],longs[1]);
            for (int i=0;i<2;i++) for (int side=0;side<2;side++)
                if (show[i,side] && armed[i,side]<0 && confirmationStart[i,side]<0)
                { pullbackStatus[i,side]="not armed"; lastPullbackStart[i,side]=-1; }
        }

        private bool ConfirmPullback(int i, int side, int direction, int b, int order, int trend,
            bool start, bool finish, double d, bool enabled, int maxBars, out bool show)
        {
            int bar = CurrentBars[b];
            show = finish;
            if (!enabled || order != direction)
            {
                if (armed[i,side]>=0 || confirmationStart[i,side]>=0 || start)
                    pullbackStatus[i,side] = !enabled ? "entry disabled" : "alignment broken";
                armed[i,side] = confirmationStart[i,side] = -1;
                return false;
            }
            if (confirmationStart[i,side] >= 0)
            {
                show = true;
                if (direction*d <= 0)
                {
                    confirmationStart[i,side] = -1;
                    pullbackStatus[i,side] = "confirmation cancelled: wrong side of MA";
                }
                else
                {
                    // Age zero means the return crossing occurred, but the first
                    // directional-colour candle has not closed yet.
                    if (confirmationAge[i,side] == 0)
                    {
                        if (direction*(Closes[b][0]-Opens[b][0]) <= 0)
                        {
                            pullbackStatus[i,side] = "awaiting first directional candle";
                            return false;
                        }
                        confirmationStart[i,side] = bar;
                    }
                    confirmationAge[i,side] = bar-confirmationStart[i,side]+1;
                    return EvaluateConfirmation(i,side,direction,b,trend);
                }
            }
            if (armed[i,side]>=0 && (long)(bar-armed[i,side])*EntryConfirmationMinutes > (long)maxBars*5)
            {
                pullbackStatus[i,side] = "expired";
                armed[i,side] = -1;
            }
            if (start)
            {
                // Alignment is checked above; slopes are required only at entry confirmation.
                armed[i,side] = bar;
                lastPullbackStart[i,side] = bar;
                pullbackStatus[i,side] = "armed";
            }
            if (finish && armed[i,side]>=0)
            {
                int age=bar-armed[i,side];
                // Count completed candles strictly between the two crossings.
                if (age - 1 < MinimumPullbackCandles)
                {
                    armed[i,side] = -1;
                    pullbackStatus[i,side] = string.Format("too short ({0}/{1} candles between crossings)", age-1, MinimumPullbackCandles);
                    return false;
                }
                if (age>=1 && (long)age*EntryConfirmationMinutes <= (long)maxBars*5)
                {
                    confirmationStart[i,side] = bar;
                    confirmationAge[i,side] = 0;
                    completedPullbackAge[i,side] = age;
                    signalExtreme[i,side] = direction>0 ? Lows[b][0] : Highs[b][0];
                    for (int j=1;j<=age;j++)
                        signalExtreme[i,side] = direction>0 ? Math.Min(signalExtreme[i,side],Lows[b][j]) : Math.Max(signalExtreme[i,side],Highs[b][j]);
                    armed[i,side] = -1;
                    if (direction*(Closes[b][0]-Opens[b][0]) <= 0)
                    {
                        pullbackStatus[i,side] = "awaiting first directional candle";
                        return false;
                    }
                    confirmationAge[i,side] = 1;
                    return EvaluateConfirmation(i,side,direction,b,trend);
                }
                armed[i,side] = -1;
                pullbackStatus[i,side] = "invalid duration";
            }
            return false;
        }

        private bool EvaluateConfirmation(int i,int side,int direction,int b,int trend)
        {
            bool colour = direction*(Closes[b][0]-Opens[b][0])>0;
            int n = confirmationAge[i,side];
            // Count from the first directional-colour close on the entry side.
            if (n <= MaximumEntryConfirmationCandles && colour && trend==direction && PassEntryPriceSlope(direction) && PassATRWindows() && PassEntryTime() && PassEntryRSI(direction) && PassEntryMACD(direction))
            {
                confirmationStart[i,side] = -1;
                pullbackStatus[i,side] = "completed";
                return true;
            }
            if (n >= MaximumEntryConfirmationCandles)
            {
                confirmationStart[i,side] = -1;
                pullbackStatus[i,side] = "confirmation expired";
            }
            else pullbackStatus[i,side] = "awaiting confirmation";
            return false;
        }

        // Cache averages of native 5m ATR values on completed primary bars only.
        private void UpdateATRWindows()
        {
            maxWindowATR = double.NaN; maxATRWindow = 0;
            if (!EnableATRWindowFilter || entryFilterATR == null) return;
            // One native Wilder ATR reading per window endpoint; no second averaging.
            int span = (ATRWindows - 1) * ATRWindowSpacing;
            if (CurrentBars[0] < ATRWindowSize - 1 + span) return;
            double worst = double.NegativeInfinity;
            for (int w = 0; w < ATRWindows; w++)
            {
                double v = entryFilterATR[w * ATRWindowSpacing];
                if (double.IsNaN(v) || double.IsInfinity(v) || v < 0) return;
                if (v > worst) { worst = v; maxATRWindow = w; }
            }
            maxWindowATR = worst;
        }

        private bool PassHistogram(double value, int direction)
        {
            return !double.IsNaN(value) && !double.IsInfinity(value) && direction * value > 0;
        }

        private bool PassEntryMACD(int direction)
        {
            return (!EnableMACD15mFilter || PassHistogram(cachedMACD15m - priorMACD15m, direction))
                && (!EnableMACD1hFilter || PassHistogram(cachedMACD1h - priorMACD1h, direction));
        }

        private void AddEntryMACDDiagnostic(List<DiagLine> lines, int direction)
        {
            if (EnableMACD15mFilter) AddHistogramDiagnostic(lines, "15m", cachedMACD15m, priorMACD15m, EntryMACD15mLookback, direction);
            if (EnableMACD1hFilter) AddHistogramDiagnostic(lines, "1h", cachedMACD1h, priorMACD1h, EntryMACD1hLookback, direction);
        }

        private void AddHistogramDiagnostic(List<DiagLine> lines, string timeframe, double current, double prior, int lookback, int direction)
        {
            double value = current - prior;
            string message = double.IsNaN(value) || double.IsInfinity(value)
                ? timeframe + " MACD histogram: insufficient history / invalid data"
                : string.Format("{0} MACD histogram ({1} bars): {2:+0.000;-0.000;0.000} to {3:+0.000;-0.000;0.000}; change {4:+0.000;-0.000;0.000} (req {5} 0)", timeframe, lookback, prior, current, value, direction > 0 ? ">" : "<");
            AddDiagLine(lines, message, PassHistogram(value, direction));
        }

        private bool PassATRWindows()
        {
            return !EnableATRWindowFilter || (!double.IsNaN(maxWindowATR)
                && !double.IsInfinity(maxWindowATR) && maxWindowATR <= ATRWindowMaximum);
        }

        private void AddATRWindowDiagnostic(List<DiagLine> lines)
        {
            if (!EnableATRWindowFilter) return;
            AddDiagLine(lines, double.IsNaN(maxWindowATR) || double.IsInfinity(maxWindowATR)
                ? "ATR windows: insufficient history / invalid data"
                : string.Format("ATR windows: max W{0} {1:0.00} pts (limit {2:0.00})",
                    maxATRWindow + 1, maxWindowATR, ATRWindowMaximum), PassATRWindows());
        }

        private bool PassEntryPriceSlope(int direction)
        {
            if (!EnablePriceSlopeFilter) return true;
            double worst = direction > 0 ? minEntryPriceSlope : maxEntryPriceSlope;
            if (!ready[0] || double.IsNaN(worst) || double.IsInfinity(worst)
                || double.IsNaN(slope5m) || double.IsInfinity(slope5m)) return false;
            double limit = PriceSlopeMultiplier * Math.Abs(slope5m);
            return !double.IsInfinity(limit) && direction * worst >= -limit;
        }

        private void AddPriceSlopeDiagnostic(List<DiagLine> lines, int direction)
        {
            if (!EnablePriceSlopeFilter) return;
            double worst = direction > 0 ? minEntryPriceSlope : maxEntryPriceSlope;
            int window = direction > 0 ? minPriceWindow : maxPriceWindow;
            double limit = PriceSlopeMultiplier * Math.Abs(slope5m);
            if (double.IsNaN(worst) || double.IsInfinity(worst))
            {
                AddDiagLine(lines, "Price windows: insufficient history / invalid data", false);
                return;
            }
            AddDiagLine(lines, string.Format("Price windows {0} x {1}, spacing {2}: worst W{3} {4:+0.000;-0.000;0.000} (req {5} {6:+0.000;-0.000;0.000})",
                PriceSlopeWindows, PriceSlopeLookback, PriceSlopeSpacing, window + 1, worst,
                direction > 0 ? ">=" : "<=", direction > 0 ? -limit : limit), PassEntryPriceSlope(direction));
        }

        private void DrawCrossLabel(int i, int direction, int order,
            int oldLong, int oldShort, bool c1l, bool c2l, bool c1s, bool c2s)
        {
            bool isLong = direction > 0;
            bool enabled = isLong ? (i == 0 ? EnableC1Long : EnableC2Long) : (i == 0 ? EnableC1Short : EnableC2Short);
            int oldArm = isLong ? oldLong : oldShort;
            int maxBars = isLong ? (i == 0 ? C1LongMaxPullbackBars : C2LongMaxPullbackBars) : (i == 0 ? C1MaxPullbackBars : C2MaxPullbackBars);
            int sideIndex = isLong ? 0 : 1;
            int diagBip = confirmationBip;
            int age = oldArm >= 0 ? CurrentBars[diagBip] - oldArm : -1;
            bool signal = isLong ? (i == 0 ? c1l : c2l) : (i == 0 ? c1s : c2s);
            bool alignOK = order == direction;
            bool pullbackOK = pullbackStatus[i,sideIndex] == "completed" || pullbackStatus[i,sideIndex] == "awaiting confirmation" || pullbackStatus[i,sideIndex] == "confirmation expired" || pullbackStatus[i,sideIndex] == "awaiting first directional candle";
            bool flatOK = Position.MarketPosition == MarketPosition.Flat && !entryPending;
            bool atrOK = CurrentBars[0] >= ATRPeriod - 1;
            if (atrOK)
            {
                double d = ATRMultiplier * atr[0];
                atrOK = !double.IsNaN(d) && !double.IsInfinity(d) && d > 0;
            }
            bool conflict = isLong ? (c1s || c2s) : (c1l || c2l);
            bool priorityOK = i == 1 || !(isLong ? c2l : c2s);
            bool submit = signal && enabled && flatOK && atrOK && !conflict && priorityOK && PassEntryPriceSlope(direction) && PassATRWindows() && PassEntryTime() && PassEntryRSI(direction) && PassEntryMACD(direction);

            var note = new CrossNote();
            note.Low = Lows[diagBip][0];
            note.Color = submit ? 1 : 0;
            note.Title = "TREND " + string.Format("{0} {1} - {2}", i == 0 ? "5m" : "15m", isLong ? "LONG" : "SHORT", submit ? "ENTRY" : ((pullbackStatus[i,sideIndex] == "awaiting confirmation" || pullbackStatus[i,sideIndex] == "awaiting first directional candle") ? "WAITING" : "REJECTED"));
            AddDiagLine(note.Lines, "MA alignment", alignOK);
            AddRegimeDiagnostics(note.Lines, direction);
            AddPriceSlopeDiagnostic(note.Lines, direction);
            int side = isLong ? 0 : 1;
            string pullbackText;
            if (pullbackOK && lastPullbackStart[i,side]>=0)
                pullbackText = string.Format("Pullback: {0} x {1}m (limit {2} x 5m)", completedPullbackAge[i,side], EntryConfirmationMinutes, maxBars);
            else if (pullbackStatus[i,side] == "expired" && lastPullbackStart[i,side] >= 0)
                pullbackText = string.Format("Pullback: expired ({0} x {1}m; limit {2} x 5m)", CurrentBars[diagBip]-lastPullbackStart[i,side], EntryConfirmationMinutes,maxBars);
            else pullbackText = "Pullback: " + pullbackStatus[i,side];
            AddDiagLine(note.Lines, pullbackText, pullbackOK);
            if (pullbackOK)
            {
                bool colour = direction*(Closes[diagBip][0]-Opens[diagBip][0])>0;
                if (pullbackStatus[i,side] == "awaiting first directional candle")
                    note.Lines.Add(new DiagLine { Text = string.Format("Waiting for first {0}m {1} candle (timer not started)", EntryConfirmationMinutes, isLong ? "green" : "red"), Informational = true });
                else
                    AddDiagLine(note.Lines, string.Format("{0}m {1} candle: {2}/{3}",EntryConfirmationMinutes,isLong?"green":"red",confirmationAge[i,side],MaximumEntryConfirmationCandles),colour);
                if (pullbackStatus[i,side]=="confirmation expired") AddDiagLine(note.Lines,"Confirmation expired",false);
            }
            note.Lines.Add(new DiagLine { Text = Times[diagBip][0].ToString("HH:mm"), Informational = true });
            AddATRWindowDiagnostic(note.Lines);
                AddEntryTimeDiagnostic(note.Lines);
                AddEntryRSIDiagnostic(note.Lines, direction);
                AddEntryMACDDiagnostic(note.Lines, direction);
            if (!enabled) AddDiagLine(note.Lines, "Entry type enabled", false);
            if (!flatOK) AddDiagLine(note.Lines, "No open position / pending order", false);
            if (!atrOK) AddDiagLine(note.Lines, "ATR ready", false);
            if (!priorityOK) AddDiagLine(note.Lines, "15m signal has priority", false);
            if (conflict) AddDiagLine(note.Lines, "No conflicting signal", false);

            lock (crossNoteLock)
            {
                List<CrossNote> notes;
                int noteBar = diagBip == 0 ? CurrentBars[0] : BarsArray[0].GetBar(Times[diagBip][0]);
                if (noteBar < 0) noteBar = CurrentBars[0];
                if (!crossNotes.TryGetValue(noteBar, out notes))
                {
                    notes = new List<CrossNote>();
                    crossNotes.Add(noteBar, notes);
                }
                notes.Add(note);
            }
        }

        private void ProcessTrade(bool c1, bool c2, bool c1Long, bool c2Long)
        {
            if (CurrentBars[0] < ATRPeriod - 1) return;
            // Preserve the entry regime multiplier throughout the position.
            bool inPosition = Position.MarketPosition == MarketPosition.Long || Position.MarketPosition == MarketPosition.Short;
            double multiplier = inPosition ? activeATRMultiplier : ATRMultiplier;
            double distance = multiplier * atr[0];
            if (double.IsNaN(distance) || double.IsInfinity(distance) || distance <= 0) return;

            if (inPosition) return; // Trailing is evaluated only on completed 1-minute bars.
            if (Position.MarketPosition != MarketPosition.Flat || entryPending) return;
            quickExitEntryTime = DateTime.MinValue;
            quickExitBarsSeen = 0;
            partialProfitSubmitted = false;
            bestClose = stopPrice = double.NaN;
            exitPending = false;
            activeSignal = null;
            if (!c1 && !c2 && !c1Long && !c2Long) return;

            // C2 takes priority when both signals occur on the same close.
            bool isLong = c1Long || c2Long;
            if (isLong && (c1 || c2)) return; // Avoid conflicting signals.
            if (!PassATRWindows() || !PassEntryTime() || !PassEntryRSI(isLong ? 1 : -1) || !PassEntryMACD(isLong ? 1 : -1)) return;
            if (!PassEntryPriceSlope(isLong ? 1 : -1)) return;
            activeSignal = isLong ? (c2Long ? "C2Long" : "C1Long") : (c2 ? "C2Short" : "C1Short");
            activeATRMultiplier = multiplier;
            initialStructuralStop = double.NaN;
            // Use the selected C1/C2 setup, including both crossing candles.
            int i = isLong ? (c2Long ? 1 : 0) : (c2 ? 1 : 0);
            double extreme = signalExtreme[i,isLong ? 0 : 1];
            double buffer = PullbackStopBufferATR * atr[0];
            double raw = isLong ? extreme - buffer : extreme + buffer;
            // Round away from the pullback and ensure a valid protective side.
            double reference = State == State.Realtime
                ? (isLong ? Math.Min(Closes[confirmationBip][0], GetCurrentBid()) : Math.Max(Closes[confirmationBip][0], GetCurrentAsk())) : Closes[confirmationBip][0];
            raw = isLong ? Math.Min(raw, reference - TickSize) : Math.Max(raw, reference + TickSize);
            initialStructuralStop = Instrument.MasterInstrument.RoundToTickSize(
                (isLong ? Math.Floor(raw / TickSize) : Math.Ceiling(raw / TickSize)) * TickSize);
            if (double.IsNaN(initialStructuralStop) || double.IsInfinity(initialStructuralStop)) return;
            if (researchWriters != null) ResearchSafe(() => ResearchRiskRequest("initial_stop", "Price", initialStructuralStop, null));
            SetStopLoss(activeSignal, CalculationMode.Price, initialStructuralStop, false);
            ConfigureFullProfitTarget(0);
            entryPending = true;
            int executionBip = confirmationBip;
            if (isLong) EnterLong(executionBip, TradeQuantity, activeSignal);
            else EnterShort(executionBip, TradeQuantity, activeSignal);
        }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Pullback stop buffer (ATR multiplier)", GroupName = "17 - Risk and position sizing", Order = 4)]
        public double PullbackStopBufferATR { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable C1 Long", GroupName = "09 - C1-C2 pullback entries", Order = 0)]
        public bool EnableC1Long { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "C1 Long maximum pullback bars", GroupName = "09 - C1-C2 pullback entries", Order = 1)]
        public int C1LongMaxPullbackBars { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable C2 Long", GroupName = "09 - C1-C2 pullback entries", Order = 4)]
        public bool EnableC2Long { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "C2 Long maximum pullback bars", GroupName = "09 - C1-C2 pullback entries", Order = 5)]
        public int C2LongMaxPullbackBars { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable C1 Short", GroupName = "09 - C1-C2 pullback entries", Order = 2)]
        public bool EnableC1Short { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "C1 Short maximum pullback bars", GroupName = "09 - C1-C2 pullback entries", Order = 3)]
        public int C1MaxPullbackBars { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable C2 Short", GroupName = "09 - C1-C2 pullback entries", Order = 6)]
        public bool EnableC2Short { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "C2 Short maximum pullback bars", GroupName = "09 - C1-C2 pullback entries", Order = 7)]
        public int C2MaxPullbackBars { get; set; }

        [NinjaScriptProperty]
        [Range(1, 5)]
        [Display(Name = "Entry confirmation timeframe (minutes: 1, 3 or 5)", GroupName = "09 - C1-C2 pullback entries", Order = 8)]
        public int EntryConfirmationMinutes { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "Maximum entry confirmation candles", GroupName = "09 - C1-C2 pullback entries", Order = 9)]
        public int MaximumEntryConfirmationCandles { get; set; }

        [NinjaScriptProperty]
        [Range(0, 500)]
        [Display(Name = "Minimum candles between crossings", GroupName = "09 - C1-C2 pullback entries", Order = 10)]
        public int MinimumPullbackCandles { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Evaluate 5m entries after higher timeframes close", Description = "On: C1/C2 (5m), C4 and C5 use the 15m/1h/4h bars closing at the same time. Off: previous behaviour (one bar older at :00/:15/:30/:45).", GroupName = "03 - Trend regime and slopes", Order = 8)]
        public bool EvaluateAfterHigherTimeframes { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable C4", GroupName = "10 - C4 consolidation breakout", Order = 0)]
        public bool EnableC4 { get; set; }

        [NinjaScriptProperty]
        [Range(2, 500)]
        [Display(Name = "Minimum candles", GroupName = "10 - C4 consolidation breakout", Order = 1)]
        public int C4MinCandles { get; set; }

        [NinjaScriptProperty]
        [Range(2, 500)]
        [Display(Name = "Maximum candles", GroupName = "10 - C4 consolidation breakout", Order = 2)]
        public int C4MaxCandles { get; set; }

        [NinjaScriptProperty]
        [Range(0.01, 100000)]
        [Display(Name = "Maximum range (points)", GroupName = "10 - C4 consolidation breakout", Order = 3)]
        public double C4MaxRange { get; set; }

        [NinjaScriptProperty]
        [Range(0, 100000)]
        [Display(Name = "Minimum breakout distance (points)", GroupName = "10 - C4 consolidation breakout", Order = 4)]
        public double C4BreakoutDistance { get; set; }

        [NinjaScriptProperty]
        [Range(0, 100000)]
        [Display(Name = "Initial stop buffer (points)", GroupName = "10 - C4 consolidation breakout", Order = 5)]
        public double C4StopBuffer { get; set; }

        [NinjaScriptProperty]
        [Range(1, 100)]
        [Display(Name = "Maximum breakout confirmation candles", GroupName = "10 - C4 consolidation breakout", Order = 6)]
        public int C4BreakoutCandles { get; set; }

        [NinjaScriptProperty]
        [Range(0, 100000)]
        [Display(Name = "Minimum 5m slope (points/bar)", GroupName = "10 - C4 consolidation breakout", Order = 8)]
        public double C4MinSlope { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable C5A (15m price cross)", GroupName = "11 - C5 reversal", Order = 0)]
        public bool EnableC5A { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable C5B (1h price cross)", GroupName = "11 - C5 reversal", Order = 1)]
        public bool EnableC5B { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "Maximum 5m bars since MA cross", GroupName = "11 - C5 reversal", Order = 2)]
        public int C5MaxCrossBars { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100000.0)]
        [Display(Name = "Price follow-through slope multiplier", GroupName = "11 - C5 reversal", Order = 3)]
        public double C5PriceMultiplier { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100000.0)]
        [Display(Name = "Minimum directional average 5m slope", GroupName = "11 - C5 reversal", Order = 4)]
        public double C5MinSlope { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable ATR window filter", GroupName = "14 - C1-C5 ATR window filter", Order = 0)]
        public bool EnableATRWindowFilter { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "ATR window length / period (5m bars)", GroupName = "14 - C1-C5 ATR window filter", Order = 1)]
        public int ATRWindowSize { get; set; }

        [NinjaScriptProperty]
        [Range(1, 100)]
        [Display(Name = "Number of windows", GroupName = "14 - C1-C5 ATR window filter", Order = 3)]
        public int ATRWindows { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "Window spacing (5m bars)", GroupName = "14 - C1-C5 ATR window filter", Order = 4)]
        public int ATRWindowSpacing { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100000.0)]
        [Display(Name = "Maximum ATR (points)", GroupName = "14 - C1-C5 ATR window filter", Order = 5)]
        public double ATRWindowMaximum { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable 15m MACD histogram change filter", GroupName = "15 - C1-C5 native MACD filters", Order = 0)]
        public bool EnableMACD15mFilter { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "15m MACD fast", GroupName = "15 - C1-C5 native MACD filters", Order = 1)]
        public int EntryMACD15mFast { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "15m MACD slow", GroupName = "15 - C1-C5 native MACD filters", Order = 2)]
        public int EntryMACD15mSlow { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "15m MACD signal", GroupName = "15 - C1-C5 native MACD filters", Order = 3)]
        public int EntryMACD15mSignal { get; set; }

        [NinjaScriptProperty]
        [Range(1, 250)]
        [Display(Name = "15m histogram lookback (bars)", GroupName = "15 - C1-C5 native MACD filters", Order = 4)]
        public int EntryMACD15mLookback { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable 1h MACD histogram change filter", GroupName = "15 - C1-C5 native MACD filters", Order = 5)]
        public bool EnableMACD1hFilter { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "1h MACD fast", GroupName = "15 - C1-C5 native MACD filters", Order = 6)]
        public int EntryMACD1hFast { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "1h MACD slow", GroupName = "15 - C1-C5 native MACD filters", Order = 7)]
        public int EntryMACD1hSlow { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "1h MACD signal", GroupName = "15 - C1-C5 native MACD filters", Order = 8)]
        public int EntryMACD1hSignal { get; set; }

        [NinjaScriptProperty]
        [Range(1, 250)]
        [Display(Name = "1h histogram lookback (bars)", GroupName = "15 - C1-C5 native MACD filters", Order = 9)]
        public int EntryMACD1hLookback { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable price slope filter", GroupName = "16 - C1-C5 price slope filter", Order = 0)]
        public bool EnablePriceSlopeFilter { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "Price window size (5m bar intervals)", GroupName = "16 - C1-C5 price slope filter", Order = 1)]
        public int PriceSlopeLookback { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100000.0)]
        [Display(Name = "Maximum opposing price slope multiplier", GroupName = "16 - C1-C5 price slope filter", Order = 2)]
        public double PriceSlopeMultiplier { get; set; }

        [NinjaScriptProperty]
        [Range(1, 100)]
        [Display(Name = "Number of price windows", GroupName = "16 - C1-C5 price slope filter", Order = 3)]
        public int PriceSlopeWindows { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "Price window spacing (5m bars)", GroupName = "16 - C1-C5 price slope filter", Order = 4)]
        public int PriceSlopeSpacing { get; set; }
    }
}
