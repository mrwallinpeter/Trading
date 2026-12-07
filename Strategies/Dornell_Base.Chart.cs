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
    // Shared chart output: MA legend, regime shading and the entry diagnostic labels.
    public abstract partial class Dornell_Base
    {
        protected void AddDiagLine(List<DiagLine> lines, string label, bool passed)
        {
            lines.Add(new DiagLine { Text = (passed ? "✓ " : "✗ ") + label, Passed = passed });
        }

        protected void RenderMALegend()
        {
            string[] names = { "MA1 - 5m", "MA2 - 15m", "MA3 - 1h", "MA4 - 4h", "MA5 - Daily", "MA6 - 3m" };
            const float width = 200f, row = 19f;
            float x = Math.Max(ChartPanel.X, ChartPanel.X + ChartPanel.W - width - 12f);
            float y = ChartPanel.Y + 24f;
            using (var format = new SharpDX.DirectWrite.TextFormat(NinjaTrader.Core.Globals.DirectWriteFactory, "Arial", 12f))
            using (var background = new SharpDX.Direct2D1.SolidColorBrush(RenderTarget, new SharpDX.Color4(1f, 1f, 1f, 0.94f)))
            using (var ink = new SharpDX.Direct2D1.SolidColorBrush(RenderTarget, new SharpDX.Color4(0.12f, 0.12f, 0.12f, 1f)))
            {
                RenderTarget.FillRectangle(new SharpDX.RectangleF(x, y, width, row * 10 + 8f), background);
                using (var heading = new SharpDX.DirectWrite.TextLayout(NinjaTrader.Core.Globals.DirectWriteFactory, "Moving averages", format, width - 10f, row))
                    RenderTarget.DrawTextLayout(new SharpDX.Vector2(x + 6f, y + 4f), heading, ink);
                string[] status = {
                    "Regime bars: " + regimeBarsRecorded,
                    "Visible notes: " + visibleDiagnosticCount,
                    "Shading: " + (ShowAlignmentStrips ? AlignmentStripOpacity + "%" : "off")
                };
                for (int i = 0; i < status.Length; i++)
                    using (var info = new SharpDX.DirectWrite.TextLayout(NinjaTrader.Core.Globals.DirectWriteFactory, status[i], format, width - 10f, row))
                        RenderTarget.DrawTextLayout(new SharpDX.Vector2(x + 6f, y + 4f + (7 + i) * row), info, ink);
                for (int i = 0; i < 6; i++)
                {
                    var solid = Plots[i].Brush as SolidColorBrush;
                    var c = solid != null ? solid.Color : Colors.Gray;
                    float yy = y + 4f + (i + 1) * row;
                    using (var swatch = new SharpDX.Direct2D1.SolidColorBrush(RenderTarget, new SharpDX.Color4(c.R / 255f, c.G / 255f, c.B / 255f, 1f)))
                        RenderTarget.DrawLine(new SharpDX.Vector2(x + 7f, yy + 8f), new SharpDX.Vector2(x + 27f, yy + 8f), swatch, 3f);
                    using (var label = new SharpDX.DirectWrite.TextLayout(NinjaTrader.Core.Globals.DirectWriteFactory, names[i], format, width - 36f, row))
                        RenderTarget.DrawTextLayout(new SharpDX.Vector2(x + 33f, yy), label, ink);
                }
            }
        }

        protected void RenderAlignmentStrips(ChartControl chartControl)
        {
            if (!ShowAlignmentStrips || AlignmentStripOpacity == 0 || alignmentHistory == null || ChartBars == null || ChartPanel == null || RenderTarget == null) return;
            int first = Math.Max(0, ChartBars.FromIndex);
            int last = Math.Min(ChartBars.ToIndex, alignmentHistory.Count - 1);
            float panelLeft = ChartPanel.X, panelRight = ChartPanel.X + ChartPanel.W;
            float alpha = AlignmentStripOpacity / 100f;
            using (var bull = new SharpDX.Direct2D1.SolidColorBrush(RenderTarget, new SharpDX.Color4(0.13f, 0.63f, 0.31f, alpha)))
            using (var bear = new SharpDX.Direct2D1.SolidColorBrush(RenderTarget, new SharpDX.Color4(0.82f, 0.18f, 0.18f, alpha)))
            using (var grey = new SharpDX.Direct2D1.SolidColorBrush(RenderTarget, new SharpDX.Color4(0.5f, 0.5f, 0.5f, alpha)))
            {
                for (int bar = first; bar <= last; bar++)
                {
                    if (!alignmentHistory.IsValidDataPointAt(bar)) continue;
                    int direction = alignmentHistory.GetValueAt(bar);
                    float x = chartControl.GetXByBarIndex(ChartBars, bar);
                    float half = Math.Max(1f, (float)chartControl.BarWidth);
                    float left = bar > 0 ? (x + chartControl.GetXByBarIndex(ChartBars, bar - 1)) / 2f : x - half;
                    float right = bar < last ? (x + chartControl.GetXByBarIndex(ChartBars, bar + 1)) / 2f : x + (x - left);
                    left = Math.Max(panelLeft, left);
                    right = Math.Min(panelRight, right);
                    if (right > left && direction != 2)
                        RenderTarget.FillRectangle(new SharpDX.RectangleF(left, ChartPanel.Y, right - left, ChartPanel.H), direction == 1 ? bull : direction == -1 ? bear : grey);
                }
            }
        }

        protected override void OnRender(ChartControl chartControl, ChartScale chartScale)
        {
            // Custom decorations must not participate in mouse hit-testing.
            // Preserve normal selection of the actual MA plots.
            if (IsInHitTest)
            {
                base.OnRender(chartControl, chartScale);
                return;
            }
            base.OnRender(chartControl, chartScale);
            if (ChartBars == null || ChartPanel == null || RenderTarget == null) return;
            if (!ShowCrossLabels) { visibleDiagnosticCount = 0; if (ShowDashboard) RenderMALegend(); return; }
            int first = Math.Max(0, ChartBars.FromIndex);
            int last = Math.Min(ChartBars.ToIndex, ChartBars.Bars.Count - 2);
            var visible = new List<KeyValuePair<int, CrossNote>>();
            lock (crossNoteLock)
            {
                for (int bar = first; bar <= last; bar++)
                {
                    List<CrossNote> notes;
                    if (crossNotes.TryGetValue(bar, out notes))
                        foreach (CrossNote note in notes)
                            visible.Add(new KeyValuePair<int, CrossNote>(bar, note));
                }
            }
            visibleDiagnosticCount = visible.Count;
            if (ShowDashboard) RenderMALegend();
            if (visible.Count == 0) return;

            float left = ChartPanel.X, right = ChartPanel.X + ChartPanel.W;
            float bottom = ChartPanel.Y + ChartPanel.H;
            const float lineHeight = 13f;
            const float padX = 5f;
            const float padY = 4f;
            // Reserve space for eligible entries before placing rejected crossings.
            visible.Sort((a, b) => {
                int priority = b.Value.Color.CompareTo(a.Value.Color);
                return priority != 0 ? priority : a.Key.CompareTo(b.Key);
            });
            var occupied = new List<SharpDX.RectangleF>();

            using (var format = new SharpDX.DirectWrite.TextFormat(NinjaTrader.Core.Globals.DirectWriteFactory, "Arial", 10f))
            using (var red = new SharpDX.Direct2D1.SolidColorBrush(RenderTarget, new SharpDX.Color4(0.82f, 0.24f, 0.24f, 1f)))
            using (var green = new SharpDX.Direct2D1.SolidColorBrush(RenderTarget, new SharpDX.Color4(0.12f, 0.62f, 0.28f, 1f)))
            using (var neutral = new SharpDX.Direct2D1.SolidColorBrush(RenderTarget, new SharpDX.Color4(0.25f, 0.25f, 0.25f, 1f)))
            using (var boxFill = new SharpDX.Direct2D1.SolidColorBrush(RenderTarget, new SharpDX.Color4(1f, 1f, 1f, 0.88f)))
            using (var boxFillRejected = new SharpDX.Direct2D1.SolidColorBrush(RenderTarget, new SharpDX.Color4(1f, 0.98f, 0.98f, 0.90f)))
            {
                foreach (var item in visible)
                {
                    float x = chartControl.GetXByBarIndex(ChartBars, item.Key);
                    if (x < left || x > right) continue;

                    CrossNote note = item.Value;
                    var titleBrush = note.Color == 1 ? green : red;
                    float candleY = Math.Max(ChartPanel.Y + 4f, Math.Min(bottom - 8f, chartScale.GetYByValue(note.Low) + 4f));

                    var textItems = new List<Tuple<string, SharpDX.Direct2D1.SolidColorBrush>>();
                    textItems.Add(Tuple.Create(note.Title, titleBrush));
                    foreach (DiagLine line in note.Lines)
                        textItems.Add(Tuple.Create(line.Text, line.Informational ? neutral : line.Passed ? green : red));

                    float maxWidth = 0f;
                    foreach (var ti in textItems)
                        using (var layout = new SharpDX.DirectWrite.TextLayout(NinjaTrader.Core.Globals.DirectWriteFactory, ti.Item1, format, Math.Max(1f, right - left), lineHeight))
                            maxWidth = Math.Max(maxWidth, layout.Metrics.Width);

                    float width = maxWidth + 2f * padX;
                    float height = textItems.Count * lineHeight + 2f * padY;
                    float tx = Math.Max(left, Math.Min(right - width, x - width / 2f));
                    float y = bottom - height - 4f;
                    float minY = note.Color == 1 ? ChartPanel.Y + 4f
                        : Math.Max(ChartPanel.Y + 4f, bottom - ChartPanel.H * 0.42f);
                    // Use actual label dimensions; tall labels cannot overlap adjacent rows.
                    bool fits = false;
                    while (y >= minY)
                    {
                        bool collision = false;
                        float nextY = y;
                        foreach (var used in occupied)
                        {
                            if (tx < used.Right + 8f && tx + width > used.Left - 8f
                                && y < used.Bottom + 4f && y + height > used.Top - 4f)
                            {
                                collision = true;
                                nextY = Math.Min(nextY, used.Top - height - 4f);
                            }
                        }
                        if (!collision) { fits = true; break; }
                        y = nextY;
                    }
                    if (!fits)
                    {
                        if (note.Color != 1) continue;
                        // Never silently discard an eligible entry, even at extreme zoom.
                        y = Math.Max(ChartPanel.Y + 4f, bottom - height - 4f);
                    }
                    occupied.Add(new SharpDX.RectangleF(tx, y, width, height));
                    float connectorX = Math.Max(tx + 6f, Math.Min(tx + width - 6f, x));

                    RenderTarget.DrawLine(new SharpDX.Vector2(x, candleY), new SharpDX.Vector2(x, y - 4f), titleBrush, 1.1f);
                    RenderTarget.DrawEllipse(new SharpDX.Direct2D1.Ellipse(new SharpDX.Vector2(x, candleY), 2.2f, 2.2f), titleBrush, 1.1f);
                    if (Math.Abs(connectorX - x) > 1f)
                        RenderTarget.DrawLine(new SharpDX.Vector2(x, y - 4f), new SharpDX.Vector2(connectorX, y - 4f), titleBrush, 1.1f);

                    var rect = new SharpDX.RectangleF(tx, y, width, height);
                    RenderTarget.FillRectangle(rect, note.Color == 1 ? boxFill : boxFillRejected);
                    RenderTarget.DrawRectangle(rect, titleBrush, 1.0f);

                    float ty = y + padY;
                    foreach (var ti in textItems)
                    {
                        using (var layout = new SharpDX.DirectWrite.TextLayout(NinjaTrader.Core.Globals.DirectWriteFactory, ti.Item1, format, width - 2f * padX, lineHeight))
                            RenderTarget.DrawTextLayout(new SharpDX.Vector2(tx + padX, ty), layout, ti.Item2);
                        ty += lineHeight;
                    }
                }
            }
        }

        [NinjaScriptProperty]
        [Display(Name = "Show MA colour legend", GroupName = "21 - Chart and diagnostics", Order = 0)]
        public bool ShowDashboard { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show cross condition labels", GroupName = "21 - Chart and diagnostics", Order = 1)]
        public bool ShowCrossLabels { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show alignment strips", GroupName = "21 - Chart and diagnostics", Order = 2)]
        public bool ShowAlignmentStrips { get; set; }

        [NinjaScriptProperty]
        [Range(0, 100)]
        [Display(Name = "Alignment strip opacity (%)", GroupName = "21 - Chart and diagnostics", Order = 3)]
        public int AlignmentStripOpacity { get; set; }

        [NinjaScriptProperty]
        [Range(-100000.0, 100000.0)]
        [Display(Name = "Sideways shading: minimum average 5m slope", GroupName = "21 - Chart and diagnostics", Order = 4)]
        public double SidewaysMinSlope { get; set; }

        [NinjaScriptProperty]
        [Range(-100000.0, 100000.0)]
        [Display(Name = "Sideways shading: maximum average 5m slope", GroupName = "21 - Chart and diagnostics", Order = 5)]
        public double SidewaysMaxSlope { get; set; }
    }
}
