#region Using declarations
using System;
using System.ComponentModel.DataAnnotations;
using System.Windows.Media;
using NinjaTrader.Cbi;
using NinjaTrader.Data;
using NinjaTrader.Gui;
using NinjaTrader.Gui.Chart;
using NinjaTrader.Gui.Tools;
using NinjaTrader.NinjaScript;
#endregion

namespace NinjaTrader.NinjaScript.Indicators
{
    // MACD divided by price (like PPO), in basis points of the close (1 bps = 0.01%).
    // With AreaInATR on, divided by the ATR over AreaATRPeriod bars instead, in % of that ATR.
    // Shows the momentum signal of DornellMomentumStrategy:
    //   area = sum of the histogram since it last crossed zero. With fade on, n bars after the
    //   cross a bar counts 0.5^(n / AreaHalfLife), so early bars count most. With deduct on, a bar
    //   whose histogram is smaller than the bar before is subtracted instead of added.
    // The space between the MACD and signal lines is left empty after a cross and is filled green
    // (up) or red (down) from the bar on which the area reaches AreaStart, until a bar closes
    // more than EndStopATR x ATR(ATRPeriod) behind the best price since the momentum started (ATR fixed
    // at the start; 0 = off; with EndStopNATR above 0 instead EndStopNATR % of the close at the start), the area shrinks below EndBelow (0 = off), the histogram shrinks to
    // EndHist % of its largest bar since the cross (0 = off), or at the latest the next cross.
    // With AreaFromTurn on, the area is measured from the last low (long) / high (short) instead of
    // zero, as in DornellMomentumStrategy: it starts when the histogram turns, keeps counting
    // through the cross, and resets on a new low/high or a new stretch beyond zero. Momentum then
    // ends on that reset, when the other side starts, or on EndHist as usual (the real histogram,
    // once it is on the momentum's side of zero);
    // EndStopATR, EndStopNATR and EndBelow are not used.
    // The histogram bars turn from grey to the same colours. Dots mark the crosses; the number on each stretch
    // is the largest area it reached (for the newest stretch, so far).
    public class DornellPPOMACD : Indicator
    {
        private MACD macd;
        private ATR atr, areaAtr;
        private Series<double> best;    // best price since the momentum started
        private Series<double> stopDist;    // ATR or NATR stop distance, fixed when the momentum started
        private Series<double> net;     // area since the last cross, in the direction of the cross
        private Series<double> area;    // largest net since the last cross; negative after a down cross
        private Series<double> momentum;    // +1 up, -1 down, 0 none
        private Series<double> peak;    // the largest histogram bar since the cross
        private Series<double> age;     // bars since the last cross (0 = the cross bar)
        private Series<double> ended;   // 1 when this cross's momentum has ended by a rule (not a cross)
        private Series<TurnSide> upSide, downSide;  // AreaFromTurn: the long and short side

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Name = "DornellPPOMACD";
                Description = "MACD in basis points of price; colours the area between the lines once it is large enough to start momentum in DornellMomentumStrategy.";
                Calculate = Calculate.OnBarClose;
                IsOverlay = false;
                MACDFast = 5; MACDSlow = 36; MACDSmooth = 5;
                AreaInATR = false;
                AreaATRPeriod = 460;
                AreaStart = 12;
                AreaHalfLife = 4;
                AreaDeduct = true;
                EndStopATR = 1.5;
                EndStopNATR = 0;
                EndBelow = 0;
                EndHist = 0;
                AreaFromTurn = false;
                ATRPeriod = 14;
                ShowAreaNumbers = true;

                AddPlot(new Stroke(Brushes.DarkGray, 3), PlotStyle.Bar, "Histogram");
                AddPlot(new Stroke(Brushes.DodgerBlue, 2), PlotStyle.Line, "PPO-MACD");
                AddPlot(new Stroke(Brushes.DarkOrange, 2), PlotStyle.Line, "Signal");
                AddLine(Brushes.Gray, 0, "Zero");
            }
            else if (State == State.DataLoaded)
            {
                macd = MACD(Close, MACDFast, MACDSlow, MACDSmooth);
                atr = ATR(ATRPeriod);
                areaAtr = ATR(AreaATRPeriod);
                best = new Series<double>(this, MaximumBarsLookBack.Infinite);
                stopDist = new Series<double>(this, MaximumBarsLookBack.Infinite);
                net = new Series<double>(this, MaximumBarsLookBack.Infinite);
                area = new Series<double>(this, MaximumBarsLookBack.Infinite);
                momentum = new Series<double>(this, MaximumBarsLookBack.Infinite);
                peak = new Series<double>(this, MaximumBarsLookBack.Infinite);
                age = new Series<double>(this, MaximumBarsLookBack.Infinite);
                ended = new Series<double>(this, MaximumBarsLookBack.Infinite);
                upSide = new Series<TurnSide>(this, MaximumBarsLookBack.Infinite);
                downSide = new Series<TurnSide>(this, MaximumBarsLookBack.Infinite);
            }
        }

        protected override void OnBarUpdate()
        {
            double unit = AreaInATR ? areaAtr[0] / 100 : Close[0] / 10000;     // 1 % of ATR or 1 bps of price, in points
            double perPoint = unit > 0 ? 1 / unit : 0;
            double hist = macd.Diff[0] * perPoint;
            Values[0][0] = hist;
            Values[1][0] = macd.Default[0] * perPoint;
            Values[2][0] = macd.Avg[0] * perPoint;

            // Same rule as DornellMomentumStrategy.UpdateArea.
            int ready = MACDSlow + MACDSmooth;
            double before = CurrentBar > ready ? Values[0][1] : 0;      // the previous histogram bar
            bool same = before * hist > 0;
            age[0] = same ? age[1] + 1 : 0;
            double size = Math.Abs(hist) * (AreaHalfLife > 0 ? Math.Pow(0.5, age[0] / AreaHalfLife) : 1);
            bool shrank = Math.Abs(hist) < Math.Abs(before);
            net[0] = CurrentBar < ready ? 0 : !same ? size : net[1] + (AreaDeduct && shrank ? -size : size);
            double largest = same ? Math.Max(Math.Abs(area[1]), net[0]) : net[0];
            area[0] = hist < 0 ? -largest : largest;

            peak[0] = same ? Math.Max(peak[1], Math.Abs(hist)) : Math.Abs(hist);

            if (AreaFromTurn)
            {
                // Same rule as DornellMomentumStrategy.UpdateTurnMomentum.
                TurnSide up = CurrentBar > 0 && upSide[1] != null ? upSide[1].Copy() : new TurnSide(1);
                TurnSide down = CurrentBar > 0 && downSide[1] != null ? downSide[1].Copy() : new TurnSide(-1);
                int state = CurrentBar > 0 ? (int)momentum[1] : 0;
                if (CurrentBar >= ready)
                {
                    up.Update(hist, before, AreaHalfLife, AreaDeduct);
                    down.Update(hist, before, AreaHalfLife, AreaDeduct);
                    if (state != 0)
                    {
                        TurnSide s = state > 0 ? up : down;
                        if (s.JustReset) state = 0;
                        else if (state * hist > 0 && Math.Abs(hist) <= peak[0] * EndHist / 100) { state = 0; s.Over = true; }
                    }
                    TurnSide next = null;
                    foreach (TurnSide s in new[] { up, down })
                        if (s.Dir != state && !s.Over && s.HasLine && s.Area >= AreaStart && (next == null || s.Area > next.Area)) next = s;
                    if (next != null)
                    {
                        if (state != 0) (state > 0 ? up : down).Over = true;
                        state = next.Dir;
                    }
                }
                upSide[0] = up;
                downSide[0] = down;
                momentum[0] = state;
                area[0] = up.AreaMax >= down.AreaMax ? up.AreaMax : -down.AreaMax;
                PlotBrushes[0][0] = state > 0 ? Brushes.LimeGreen : state < 0 ? Brushes.Red : Brushes.DarkGray;
                return;
            }

            // Same rule as DornellMomentumStrategy.UpdateMomentum: momentum once per cross; after it
            // ends by a rule it does not start again until the next cross. The strategy starts
            // momentum only once ATR(ATRPeriod) has a value.
            ended[0] = same ? ended[1] : 0;
            bool end = EndBelow > 0 && largest >= EndBelow && net[0] < EndBelow || Math.Abs(hist) <= peak[0] * EndHist / 100;
            if (same && momentum[1] != 0)
            {
                int dir = (int)momentum[1];
                best[0] = dir > 0 ? Math.Max(best[1], High[0]) : Math.Min(best[1], Low[0]);
                stopDist[0] = stopDist[1];
                if (stopDist[0] > 0 && dir * (Close[0] - best[0]) < -stopDist[0]) end = true;
                momentum[0] = end ? 0 : dir;
                if (end) ended[0] = 1;
            }
            else
            {
                bool atrReady = CurrentBar >= ATRPeriod && atr[0] > 0 && !double.IsInfinity(atr[0]);
                momentum[0] = atrReady && ended[0] == 0 && net[0] >= AreaStart ? (hist < 0 ? -1 : 1) : 0;
                best[0] = hist < 0 ? Low[0] : High[0];
                stopDist[0] = EndStopNATR > 0 ? Close[0] * EndStopNATR / 100 : EndStopATR * atr[0];
            }
            PlotBrushes[0][0] = momentum[0] > 0 ? Brushes.LimeGreen : momentum[0] < 0 ? Brushes.Red : Brushes.DarkGray;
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

            public TurnSide Copy() { return (TurnSide)MemberwiseClone(); }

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

        protected override void OnRender(ChartControl chartControl, ChartScale chartScale)
        {
            if (IsInHitTest || Bars == null || ChartBars == null || RenderTarget == null || area == null)
            {
                base.OnRender(chartControl, chartScale);
                return;
            }
            int first = Math.Max(ChartBars.FromIndex, 1);
            int last = Math.Min(ChartBars.ToIndex, Values[1].Count - 1);
            while (last >= first && !area.IsValidDataPointAt(last)) last--;     // the bar still forming

            // Filled space between the two lines: index 0 = red, 1 = green. It stays empty until
            // the area since the cross is large enough.
            var shapes = new SharpDX.Direct2D1.PathGeometry[2];
            var sinks = new SharpDX.Direct2D1.GeometrySink[2];
            for (int k = 0; k < 2; k++)
            {
                shapes[k] = new SharpDX.Direct2D1.PathGeometry(NinjaTrader.Core.Globals.D2DFactory);
                sinks[k] = shapes[k].Open();
                sinks[k].SetFillMode(SharpDX.Direct2D1.FillMode.Winding);
            }
            var crosses = new System.Collections.Generic.List<SharpDX.Vector3>();   // x, y, direction
            for (int i = first; i <= last; i++)
            {
                if (!area.IsValidDataPointAt(i - 1) || !area.IsValidDataPointAt(i)) continue;
                float x0 = chartControl.GetXByBarIndex(ChartBars, i - 1), x1 = chartControl.GetXByBarIndex(ChartBars, i);
                double m0 = Values[1].GetValueAt(i - 1), m1 = Values[1].GetValueAt(i);
                double s0 = Values[2].GetValueAt(i - 1), s1 = Values[2].GetValueAt(i);
                float ym0 = chartScale.GetYByValue(m0), ym1 = chartScale.GetYByValue(m1);
                float ys0 = chartScale.GetYByValue(s0), ys1 = chartScale.GetYByValue(s1);
                double h0 = m0 - s0, h1 = m1 - s1;
                // Each piece has the colour of the bar it starts from, so colour begins at the bar
                // on which the momentum starts and stops at the bar on which it ends.
                double colour = momentum.GetValueAt(i - 1);
                SharpDX.Direct2D1.GeometrySink sink = colour < 0 ? sinks[0] : colour > 0 ? sinks[1] : null;
                if (h0 * h1 < 0)
                {
                    float part = (float)(h0 / (h0 - h1));
                    float xc = x0 + part * (x1 - x0), yc = chartScale.GetYByValue(m0 + part * (m1 - m0));
                    if (sink != null) AddShape(sink, x0, ym0, ys0, xc, yc, yc);
                    crosses.Add(new SharpDX.Vector3(xc, yc, h1 > 0 ? 1 : -1));
                }
                else if (sink != null) AddShape(sink, x0, ym0, ys0, x1, ym1, ys1);
            }
            for (int k = 0; k < 2; k++) { sinks[k].Close(); sinks[k].Dispose(); }

            SharpDX.Direct2D1.AntialiasMode oldMode = RenderTarget.AntialiasMode;
            using (SharpDX.Direct2D1.Brush red = Brushes.Red.ToDxBrush(RenderTarget))
            using (SharpDX.Direct2D1.Brush green = Brushes.LimeGreen.ToDxBrush(RenderTarget))
            {
                var fills = new[] { red, green };
                RenderTarget.AntialiasMode = SharpDX.Direct2D1.AntialiasMode.Aliased;   // no seams between bars
                for (int k = 0; k < 2; k++)
                {
                    fills[k].Opacity = 0.4f;
                    RenderTarget.FillGeometry(shapes[k], fills[k]);
                    fills[k].Opacity = 1f;
                    shapes[k].Dispose();
                }
                RenderTarget.AntialiasMode = SharpDX.Direct2D1.AntialiasMode.PerPrimitive;

                base.OnRender(chartControl, chartScale);    // the lines and the histogram

                foreach (SharpDX.Vector3 c in crosses)
                    RenderTarget.FillEllipse(new SharpDX.Direct2D1.Ellipse(new SharpDX.Vector2(c.X, c.Y), 4f, 4f), c.Z > 0 ? green : red);
            }
            if (ShowAreaNumbers) DrawAreaNumbers(chartControl, chartScale, first, last);
            RenderTarget.AntialiasMode = oldMode;
        }

        private static void AddShape(SharpDX.Direct2D1.GeometrySink sink, float x0, float top0, float bottom0, float x1, float top1, float bottom1)
        {
            sink.BeginFigure(new SharpDX.Vector2(x0, top0), SharpDX.Direct2D1.FigureBegin.Filled);
            sink.AddLine(new SharpDX.Vector2(x1, top1));
            sink.AddLine(new SharpDX.Vector2(x1, bottom1));
            sink.AddLine(new SharpDX.Vector2(x0, bottom0));
            sink.EndFigure(SharpDX.Direct2D1.FigureEnd.Closed);
        }

        // The total area of each stretch between two crosses, above (up) or below (down) the lines.
        private void DrawAreaNumbers(ChartControl chartControl, ChartScale chartScale, int first, int last)
        {
            using (SharpDX.Direct2D1.Brush ink = chartControl.Properties.ChartText.ToDxBrush(RenderTarget))
            using (SharpDX.DirectWrite.TextFormat format = new SimpleFont("Arial", 11).ToDirectWriteTextFormat())
            {
                format.TextAlignment = SharpDX.DirectWrite.TextAlignment.Center;
                int start = first;
                for (int i = first; i <= last; i++)
                {
                    if (!area.IsValidDataPointAt(i)) { start = i + 1; continue; }
                    double value = area.GetValueAt(i);
                    if (i < last && area.IsValidDataPointAt(i + 1) && value * area.GetValueAt(i + 1) > 0) continue;
                    if (Math.Abs(value) >= 1)
                    {
                        int middle = (start + i) / 2;
                        double m = Values[1].GetValueAt(middle), s = Values[2].GetValueAt(middle);
                        float x = chartControl.GetXByBarIndex(ChartBars, middle);
                        float y = value > 0 ? chartScale.GetYByValue(Math.Max(m, s)) - 18f : chartScale.GetYByValue(Math.Min(m, s)) + 4f;
                        RenderTarget.DrawText(Math.Abs(value).ToString("0"), format, new SharpDX.RectangleF(x - 25f, y, 50f, 16f), ink);
                    }
                    start = i + 1;
                }
            }
        }

        #region Properties
        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "Fast length", GroupName = "01 - MACD", Order = 0)]
        public int MACDFast { get; set; }

        [NinjaScriptProperty]
        [Range(2, 500)]
        [Display(Name = "Slow length", GroupName = "01 - MACD", Order = 1)]
        public int MACDSlow { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "Signal length", GroupName = "01 - MACD", Order = 2)]
        public int MACDSmooth { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Measure the area in % of ATR (off = bps of price)", GroupName = "02 - Momentum start", Order = 0)]
        public bool AreaInATR { get; set; }

        [NinjaScriptProperty]
        [Range(1, 10000)]
        [Display(Name = "ATR length for that (chart bars)", GroupName = "02 - Momentum start", Order = 1)]
        public int AreaATRPeriod { get; set; }

        [NinjaScriptProperty]
        [Range(0.1, 10000.0)]
        [Display(Name = "Start when the area reaches (bps, or % of ATR)", GroupName = "02 - Momentum start", Order = 2)]
        public double AreaStart { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 1000.0)]
        [Display(Name = "Fade, bars until a bar counts half (0 = off)", GroupName = "02 - Momentum start", Order = 3)]
        public double AreaHalfLife { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Deduct bars where the histogram shrinks", GroupName = "02 - Momentum start", Order = 4)]
        public bool AreaDeduct { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Measure the area from the last low/high instead of zero", Description = "As in DornellMomentumStrategy (AreaFromTurn).", GroupName = "02 - Momentum start", Order = 5)]
        public bool AreaFromTurn { get; set; }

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
        [Display(Name = "ATR length (chart bars)", GroupName = "03 - Momentum end", Order = 2)]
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
        [Display(Name = "Show area numbers", GroupName = "04 - Chart", Order = 0)]
        public bool ShowAreaNumbers { get; set; }
        #endregion
    }
}
