#region Using declarations
using System;
using System.Collections.Generic;
using System.ComponentModel.DataAnnotations;
using System.Windows.Media;
using NinjaTrader.Cbi;
using NinjaTrader.Data;
using NinjaTrader.Gui;
using NinjaTrader.Gui.Tools;
using NinjaTrader.NinjaScript;
using NinjaTrader.NinjaScript.Indicators;
using NinjaTrader.NinjaScript.DrawingTools;
#endregion

namespace NinjaTrader.NinjaScript.Strategies
{
    // Dornell_Trend (rebuild, step 1): marks up- and downtrends on a 5-minute chart
    // from the slope of an SMA. Places no orders yet.
    //
    // Live detection (known at each bar close, shown as background shading):
    //   slope    = (SMA[0] - SMA[k]) / k                  points per bar
    //   slopeATR = slope / ATR                            comparable across volatility regimes
    //   Uptrend starts when, for ConfirmBars bars in a row:
    //     close > SMA, slopeATR >= StartThreshold, and the SMA rose on at least
    //     MinConsistentBars of the last k bars (0 = off; rejects a V-shape in the window),
    //     and the bar that completes the start is green (optional).
    //   Uptrend ends on whichever comes first:
    //     price: close < SMA and the close is at least FallATR x ATR below the highest
    //            close of the last FallBars bars;
    //     slope (backup, for slow roll-overs): slopeATR < EndThreshold.
    //   Either must hold for EndConfirmBars bars in a row; for the price rule the move
    //   triggers once and the close must then stay below the SMA. A confirmed opposite
    //   start ends the trend at once ("reversal").
    //   Downtrends mirror this.
    //
    // Hindsight segment (drawn as a line on the SMA, labelled when the trend ends):
    //   starts at the SMA turning point before confirmation and ends at the SMA extreme
    //   of the trend, so its average slope excludes the move before the turn.
    //   "lag in" = bars from turning point to confirmation; "lag out" = bars from the
    //   SMA extreme to the end signal. They show what the chosen k and thresholds cost.
    public class Dornell_Trend : Strategy
    {
        private SMA sma;
        private ATR atr;
        private bool valid;
        private Brush upShade, downShade;

        // Live state.
        private int state;                  // +1 uptrend, -1 downtrend, 0 none
        private int upStreak, downStreak;
        private double slope = double.NaN, slopeAtr = double.NaN;
        private int upBars, downBars;
        private double fallUp = double.NaN, riseDown = double.NaN;
        // End confirmation: consecutive bars the end conditions have held.
        private bool priceEndArmed;
        private int priceEndStreak, slopeEndStreak;

        // Active segment (absolute bar indexes).
        private int segId;
        private int segStartBar = -1, segConfirmBar = -1, segPeakBar = -1;
        private double segPeakSma;
        private int lastSegEndBar;

        // Labels of trends that end close together are stacked instead of overlapping.
        private struct LabelSlot { public int Bar, Side, Level; }
        private readonly List<LabelSlot> labelSlots = new List<LabelSlot>();
        private const int LabelProximityBars = 25;
        private const int LabelOffsetPixels = 40, LabelStackPixels = 70;

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Name = "Dornell_Trend";
                Description = "Marks SMA-slope up- and downtrends. No orders.";
                Calculate = Calculate.OnBarClose;
                EntriesPerDirection = 1;
                IsExitOnSessionCloseStrategy = false;
                BarsRequiredToTrade = 0;
                MaximumBarsLookBack = MaximumBarsLookBack.Infinite;

                SMAPeriod = 20;
                SlopeLookback = 5;
                ATRPeriod = 14;
                StartThreshold = 0.08;
                ConfirmBars = 1;
                MinConsistentBars = 4;
                RequireCandleColour = true;
                FallBars = 3;
                FallATR = 1.0;
                EndThreshold = 0.0;
                EndConfirmBars = 2;
                PivotLookback = 20;

                ShowShading = true;
                ShadingOpacity = 15;
                ShowSegments = true;
                ShowLabels = true;
                ShowInfo = true;

                AddPlot(Brushes.Gray, "SMA");
            }
            else if (State == State.DataLoaded)
            {
                valid = true;
                if (BarsPeriod.BarsPeriodType != BarsPeriodType.Minute || BarsPeriod.Value != 5)
                    Print(Name + ": built for a 5-minute chart; thresholds are per bar and will mean something else here.");
                if (EndThreshold >= StartThreshold)
                { Print(Name + ": backup end slope must be lower than the start threshold. Strategy inactive."); valid = false; }
                if (MinConsistentBars > SlopeLookback)
                { Print(Name + ": minimum consistent bars cannot exceed the slope lookback k. Strategy inactive."); valid = false; }

                sma = SMA(SMAPeriod);
                atr = ATR(ATRPeriod);
                upShade = MakeShade(Colors.ForestGreen);
                downShade = MakeShade(Colors.Firebrick);

                state = upStreak = downStreak = 0;
                ResetEndConfirmation();
                slope = slopeAtr = double.NaN;
                segId = 0;
                segStartBar = segConfirmBar = segPeakBar = -1;
                lastSegEndBar = 0;
                labelSlots.Clear();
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
            if (!valid || BarsInProgress != 0) return;
            Values[0][0] = sma[0];
            if (CurrentBar < SMAPeriod - 1 + SlopeLookback || CurrentBar < ATRPeriod || CurrentBar < FallBars) return;

            double a = atr[0];
            if (!(a > 0) || double.IsInfinity(a)) return;
            slope = (sma[0] - sma[SlopeLookback]) / SlopeLookback;
            slopeAtr = slope / a;

            upBars = downBars = 0;
            for (int i = 0; i < SlopeLookback; i++)
            {
                double d = sma[i] - sma[i + 1];
                if (d > 0) upBars++;
                else if (d < 0) downBars++;
            }

            bool upCandidate = Close[0] > sma[0] && slopeAtr >= StartThreshold && upBars >= MinConsistentBars;
            bool downCandidate = Close[0] < sma[0] && slopeAtr <= -StartThreshold && downBars >= MinConsistentBars;
            upStreak = upCandidate ? upStreak + 1 : 0;
            downStreak = downCandidate ? downStreak + 1 : 0;

            // Price end: close on the wrong side of the SMA after a move of FallATR x ATR
            // from the most extreme close of the last FallBars bars.
            double hi = double.MinValue, lo = double.MaxValue;
            for (int j = 1; j <= FallBars; j++) { hi = Math.Max(hi, Close[j]); lo = Math.Min(lo, Close[j]); }
            fallUp = hi - Close[0];
            riseDown = Close[0] - lo;
            bool priceEndUp = Close[0] < sma[0] && fallUp >= FallATR * a;
            bool priceEndDown = Close[0] > sma[0] && riseDown >= FallATR * a;

            // The SMA extreme of the active trend becomes the segment's end point.
            if (state != 0 && state * (sma[0] - segPeakSma) > 0)
            { segPeakSma = sma[0]; segPeakBar = CurrentBar; }

            // End confirmation over EndConfirmBars consecutive bars:
            //   price: the move against the trend triggers once, then the close must stay on
            //          the wrong side of the SMA (a close back on the trend side cancels it);
            //   slope: the slope must stay below the backup end threshold.
            if (state != 0)
            {
                bool wrongSide = state > 0 ? Close[0] < sma[0] : Close[0] > sma[0];
                if (!wrongSide) priceEndArmed = false;
                if (state > 0 ? priceEndUp : priceEndDown) priceEndArmed = true;
                priceEndStreak = priceEndArmed ? priceEndStreak + 1 : 0;
                bool slopeEnd = state > 0 ? slopeAtr < EndThreshold : slopeAtr > -EndThreshold;
                slopeEndStreak = slopeEnd ? slopeEndStreak + 1 : 0;
                if (priceEndStreak >= EndConfirmBars) EndSegment("price");
                else if (slopeEndStreak >= EndConfirmBars) EndSegment("slope");
            }

            // The bar that completes the start must close in the trend direction.
            // A confirmed opposite start ends a trend whose end is still being confirmed.
            bool green = Close[0] > Open[0], red = Close[0] < Open[0];
            if (state != 1 && upStreak >= ConfirmBars && (!RequireCandleColour || green))
            { if (state == -1) EndSegment("reversal"); StartSegment(1); }
            else if (state != -1 && downStreak >= ConfirmBars && (!RequireCandleColour || red))
            { if (state == 1) EndSegment("reversal"); StartSegment(-1); }

            if (state != 0)
            {
                PlotBrushes[0][0] = state > 0 ? Brushes.ForestGreen : Brushes.Firebrick;
                if (ShowShading && ShadingOpacity > 0) BackBrush = state > 0 ? upShade : downShade;
            }

            // Provisional drawings only near the right edge; finished segments are drawn once.
            if (ChartControl != null && (State == State.Realtime || CurrentBar >= Count - 2))
            {
                if (state != 0 && ShowSegments) DrawSegmentLine(CurrentBar, DashStyleHelper.Dash);
                if (ShowInfo) DrawInfo();
            }
        }

        private void ResetEndConfirmation()
        {
            priceEndArmed = false;
            priceEndStreak = slopeEndStreak = 0;
        }

        private void StartSegment(int direction)
        {
            state = direction;
            ResetEndConfirmation();
            segId++;
            segConfirmBar = CurrentBar;
            // Turning point: the SMA extreme against the trend within the pivot search,
            // never earlier than the end of the previous segment.
            int oldestAgo = CurrentBar - Math.Max(lastSegEndBar, Math.Max(0, CurrentBar - PivotLookback));
            int pivotAgo = 0;
            for (int j = 1; j <= oldestAgo; j++)
                if (direction * (sma[j] - sma[pivotAgo]) < 0) pivotAgo = j;
            segStartBar = CurrentBar - pivotAgo;
            int peakAgo = 0;
            for (int j = 1; j <= pivotAgo; j++)
                if (direction * (sma[j] - sma[peakAgo]) > 0) peakAgo = j;
            segPeakBar = CurrentBar - peakAgo;
            segPeakSma = sma[peakAgo];
        }

        private void EndSegment(string reason)
        {
            int direction = state;
            int startAgo = CurrentBar - segStartBar, endAgo = CurrentBar - segPeakBar;
            int bars = segPeakBar - segStartBar;
            if (ChartControl != null && bars > 0)
            {
                if (ShowSegments) DrawSegmentLine(segPeakBar, DashStyleHelper.Solid);
                if (ShowLabels)
                {
                    double smaMove = sma[endAgo] - sma[startAgo];
                    double priceMove = Close[endAgo] - Close[startAgo];
                    double atrSum = 0, extreme = direction > 0 ? double.MinValue : double.MaxValue;
                    for (int j = endAgo; j <= startAgo; j++)
                    {
                        atrSum += atr[j];
                        extreme = direction > 0 ? Math.Max(extreme, High[j]) : Math.Min(extreme, Low[j]);
                    }
                    double avgSlope = smaMove / bars;
                    double avgAtr = atrSum / (bars + 1);
                    string text = string.Format(
                        "{0} {1} bars\nSMA {2:+0.00;-0.00} pts, price {3:+0.00;-0.00}\nslope {4:+0.000;-0.000} pts/bar = {5:+0.000;-0.000} ATR\nlag in {6} / out {7} bars, ended by {8}",
                        direction > 0 ? "UP" : "DOWN", bars, smaMove, priceMove, avgSlope,
                        avgAtr > 0 ? avgSlope / avgAtr : double.NaN,
                        segConfirmBar - segStartBar, CurrentBar - segPeakBar, reason);
                    int level = NextLabelLevel(segPeakBar, direction);
                    Draw.Text(this, "DT_Label_" + segId, false, text, endAgo, extreme,
                        direction * (LabelOffsetPixels + level * LabelStackPixels),
                        direction > 0 ? Brushes.ForestGreen : Brushes.Firebrick,
                        new SimpleFont("Arial", 10), System.Windows.TextAlignment.Center,
                        Brushes.Transparent, Brushes.White, 75);
                }
            }
            state = 0;
            ResetEndConfirmation();
            lastSegEndBar = segPeakBar;
            segStartBar = segConfirmBar = segPeakBar = -1;
        }

        // Lowest free stack level on this side (above for up, below for down) among
        // labels placed within the last LabelProximityBars bars.
        private int NextLabelLevel(int bar, int side)
        {
            labelSlots.RemoveAll(s => bar - s.Bar > LabelProximityBars);
            int level = 0;
            while (labelSlots.Exists(s => s.Side == side && s.Level == level)) level++;
            labelSlots.Add(new LabelSlot { Bar = bar, Side = side, Level = level });
            return level;
        }

        private void DrawSegmentLine(int endBar, DashStyleHelper style)
        {
            int startAgo = CurrentBar - segStartBar, endAgo = CurrentBar - endBar;
            if (startAgo <= endAgo) return;
            Draw.Line(this, "DT_Segment_" + segId, false, startAgo, sma[startAgo], endAgo, sma[endAgo],
                state > 0 ? Brushes.ForestGreen : Brushes.Firebrick, style, 3);
        }

        private void DrawInfo()
        {
            string text = string.Format(
                "Dornell_Trend: SMA({0}), slope over k = {1} bars\nState: {2}\nSlope: {3:+0.000;-0.000} pts/bar = {4:+0.000;-0.000} ATR (start {5:0.000}, backup end {6:0.000})\nSMA bars up/down: {7}/{8} of {1} (need {9})\nMove over {10} bars: down {11:0.00} / up {12:0.00} pts (price end needs {13:0.00})",
                SMAPeriod, SlopeLookback, state > 0 ? "UPTREND" : state < 0 ? "DOWNTREND" : "no trend",
                slope, slopeAtr, StartThreshold, EndThreshold, upBars, downBars, MinConsistentBars,
                FallBars, fallUp, riseDown, FallATR * atr[0]);
            if (state != 0)
            {
                int startAgo = CurrentBar - segStartBar;
                double soFar = startAgo > 0 ? (sma[0] - sma[startAgo]) / startAgo : double.NaN;
                text += string.Format("\nTrend: {0} bars since turn, confirmed after {1}, slope so far {2:+0.000;-0.000} pts/bar\nEnd confirmation: price {3}/{5}, slope {4}/{5} bars",
                    startAgo, segConfirmBar - segStartBar, soFar, priceEndStreak, slopeEndStreak, EndConfirmBars);
            }
            Draw.TextFixed(this, "DT_Info", text, TextPosition.BottomLeft, Brushes.Black,
                new SimpleFont("Arial", 11), Brushes.Gray, Brushes.White, 85);
        }

        #region Properties
        [NinjaScriptProperty]
        [Range(2, 500)]
        [Display(Name = "SMA period (5m bars)", GroupName = "01 - Slope measurement", Order = 0)]
        public int SMAPeriod { get; set; }

        [NinjaScriptProperty]
        [Range(1, 200)]
        [Display(Name = "Slope lookback k (bars)", GroupName = "01 - Slope measurement", Order = 1)]
        public int SlopeLookback { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "ATR period (5m bars)", GroupName = "01 - Slope measurement", Order = 2)]
        public int ATRPeriod { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 10.0)]
        [Display(Name = "Start: minimum slope (ATR per bar)", GroupName = "02 - Trend start", Order = 0)]
        public double StartThreshold { get; set; }

        [NinjaScriptProperty]
        [Range(1, 100)]
        [Display(Name = "Start: bars to confirm", GroupName = "02 - Trend start", Order = 1)]
        public int ConfirmBars { get; set; }

        [NinjaScriptProperty]
        [Range(0, 200)]
        [Display(Name = "Start: minimum SMA bars in trend direction (of k; 0 = off)", GroupName = "02 - Trend start", Order = 2)]
        public int MinConsistentBars { get; set; }

        [NinjaScriptProperty]
        [Range(0, 500)]
        [Display(Name = "Turning point search (bars back)", GroupName = "02 - Trend start", Order = 4)]
        public int PivotLookback { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Start: signal bar green (up) / red (down)", GroupName = "02 - Trend start", Order = 3)]
        public bool RequireCandleColour { get; set; }

        [NinjaScriptProperty]
        [Range(1, 100)]
        [Display(Name = "End: price move lookback N (bars)", GroupName = "03 - Trend end", Order = 0)]
        public int FallBars { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "End: price move against trend (x ATR)", GroupName = "03 - Trend end", Order = 1)]
        public double FallATR { get; set; }

        [NinjaScriptProperty]
        [Range(-10.0, 10.0)]
        [Display(Name = "End (backup): slope below (ATR per bar)", GroupName = "03 - Trend end", Order = 2)]
        public double EndThreshold { get; set; }

        [NinjaScriptProperty]
        [Range(1, 100)]
        [Display(Name = "End: bars to confirm", GroupName = "03 - Trend end", Order = 3)]
        public int EndConfirmBars { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show trend shading", GroupName = "04 - Chart", Order = 0)]
        public bool ShowShading { get; set; }

        [NinjaScriptProperty]
        [Range(0, 100)]
        [Display(Name = "Shading opacity (%)", GroupName = "04 - Chart", Order = 1)]
        public int ShadingOpacity { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show trend segments", GroupName = "04 - Chart", Order = 2)]
        public bool ShowSegments { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show segment labels", GroupName = "04 - Chart", Order = 3)]
        public bool ShowLabels { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show info box", GroupName = "04 - Chart", Order = 4)]
        public bool ShowInfo { get; set; }
        #endregion
    }
}
