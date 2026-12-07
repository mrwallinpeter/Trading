using System;
using System.ComponentModel.DataAnnotations;
using System.Collections.Generic;
using NinjaTrader.Gui.Chart;
using NinjaTrader.Cbi;
using NinjaTrader.Data;
using NinjaTrader.NinjaScript;
using NinjaTrader.NinjaScript.Indicators;

namespace NinjaTrader.NinjaScript.Strategies
{
    // Dornell_Momentum
    //  - Signal: 15m MACD histogram (Diff) crosses zero. Up-cross = long, down-cross = short.
    //  - Filter: 15m ATR must be between min and max (each can be turned off); a second ATR with its own
    //    length and min/max can filter too. Stops and momentum filters use the first ATR.
    //  - Trend filter: 15m SMA fast vs slow (default 20/80); long only if fast > slow, short only if fast < slow.
    //  - Momentum filters (cross strength, each with min/max, signed in the trade direction):
    //      Price move / ATR     = (Close[0] - Close[1]) / ATR on the 15m cross bar
    //      Histogram jump / ATR = (Hist[0] - Hist[1]) / ATR on the 15m cross bar
    //  - Strategy off: random long/short entries with no filters at all (baseline for comparison).
    //  - Chart: every MACD cross gets a label listing each condition, its value and whether it passed.
    //  - Exit: initial stop at N x ATR or N points from fill, optional time exit after N minutes
    //    (optionally only if the trade has not reached a minimum profit by then).
    //  - Stop steps (points): when profit reaches level 1, the stop moves to level 1 minus distance 1;
    //    the same for level 2. Optionally the stop keeps trailing the best price at that distance.
    //  - Only enters when flat; signals while in a position are ignored.
    //
    //
    // Series: BIP 0 = chart, BIP 1 = 15m (signal + ATR), BIP 2 = 1m (order routing + timed exit).
    public class Dornell_Momentum : Strategy
    {
        private const string LongName = "MomLong";
        private const string ShortName = "MomShort";
        private const int Bip15 = 1, Bip1 = 2;

        private MACD macd15;
        private ATR atr15, atr15b;
        private SMA fastMA15, slowMA15;
        private Random rng;
        private readonly object notesLock = new object();
        private readonly SortedDictionary<int, CrossNote> notes = new SortedDictionary<int, CrossNote>();

        private bool entryPending, exitPending;
        private string activeSignal;
        private double entryATR;
        private DateTime entryTime = DateTime.MinValue;
        private int tradeDirection, trailStage;
        private bool holdCheckDone;
        private double entryPrice, bestPrice, currentStop;

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Name = "Dornell_Momentum";
                Description = "15m MACD histogram zero-cross entries, ATR band filter, N x ATR catastrophic stop, timed exit. Unfiltered random entries when strategy is off.";
                Calculate = Calculate.OnBarClose;
                IsOverlay = true;
                EntriesPerDirection = 1;
                EntryHandling = EntryHandling.AllEntries;
                IsExitOnSessionCloseStrategy = false;
                BarsRequiredToTrade = 0;
                StopTargetHandling = StopTargetHandling.PerEntryExecution;

                StrategyEnabled = true;
                TradeQuantity = 1;
                AllowLongs = true;
                AllowShorts = true;

                MACDFast = 5;
                MACDSlow = 36;
                MACDSignal = 5;

                ATRPeriod = 14;
                EnableMinATR = false;
                MinATR = 0;
                EnableMaxATR = false;
                ATR2Period = 50;
                EnableMinATR2 = false;
                MinATR2 = 0;
                EnableMaxATR2 = false;
                MaxATR2 = 100;
                MaxATR = 100;

                StopInPoints = false;
                StopATRMultiplier = 3.0;
                StopPoints = 10;
                EnableTrail1 = false;
                Trail1Level = 5;
                Trail1Distance = 5;
                EnableTrail2 = false;
                Trail2Level = 10;
                Trail2Distance = 5;
                TrailKeepFollowing = false;
                EnableHoldTime = true;
                HoldMinutes = 60;
                EnableHoldMinProfit = false;
                HoldMinProfitPoints = 2;
                HoldUseBestProfit = false;

                RandomEntryChancePercent = 10;
                RandomSeed = 0;
                ShowCrossLabels = true;
                LabelFontSize = 12;

                EnablePriceMoveFilter = false;
                MinPriceMoveATR = 0.35;
                MaxPriceMoveATR = 0.90;
                EnableMAFilter = true;
                FastMAPeriod = 20;
                SlowMAPeriod = 80;
                ShowMAs = true;

                EnableHistJumpFilter = false;
                MinHistJumpATR = 0.0;
                MaxHistJumpATR = 1.0;

                PrintLog = false;
            }
            else if (State == State.Configure)
            {
                AddDataSeries(BarsPeriodType.Minute, 15);
                AddDataSeries(BarsPeriodType.Minute, 1);
            }
            else if (State == State.DataLoaded)
            {
                macd15 = MACD(Closes[Bip15], MACDFast, MACDSlow, MACDSignal);
                atr15 = ATR(BarsArray[Bip15], ATRPeriod);
                atr15b = ATR(BarsArray[Bip15], ATR2Period);
                fastMA15 = SMA(Closes[Bip15], FastMAPeriod);
                slowMA15 = SMA(Closes[Bip15], SlowMAPeriod);
                if (ShowMAs)
                {
                    fastMA15.Plots[0].Brush = System.Windows.Media.Brushes.DodgerBlue;
                    slowMA15.Plots[0].Brush = System.Windows.Media.Brushes.DarkOrange;
                    AddChartIndicator(fastMA15);
                    AddChartIndicator(slowMA15);
                }
                rng = RandomSeed == 0 ? new Random() : new Random(RandomSeed);
            }
        }

        protected override void OnBarUpdate()
        {
            if (BarsInProgress == Bip15) On15mBar();
            else if (BarsInProgress == Bip1) On1mBar();
        }


        private void On15mBar()
        {
            int warmup = Math.Max(Math.Max(Math.Max(Math.Max(MACDSlow, MACDFast) + MACDSignal, ATRPeriod), ATR2Period), EnableMAFilter ? Math.Max(FastMAPeriod, SlowMAPeriod) : 0) + 1;
            if (CurrentBars[Bip15] < warmup || CurrentBars[Bip1] < 1) return;

            bool flat = Position.MarketPosition == MarketPosition.Flat && !entryPending && !exitPending;
            double atr = atr15[0];

            if (!StrategyEnabled)
            {
                // Random mode: no filters at all, only the entry chance and a coin flip for direction.
                if (!flat || rng.NextDouble() * 100.0 >= RandomEntryChancePercent) return;
                int randomDirection = rng.Next(2) == 0 ? 1 : -1;
                AddNote(new CrossNote { Title = "RND " + (randomDirection > 0 ? "LONG" : "SHORT"), Direction = randomDirection, Entry = true, Anchor = Lows[Bip15][0] });
                Log("RANDOM " + Dir(randomDirection) + " entry");
                Enter(randomDirection, atr);
                return;
            }

            double hist = macd15.Diff[0], prev = macd15.Diff[1];
            int direction = 0;
            if (prev <= 0 && hist > 0) direction = 1;
            else if (prev >= 0 && hist < 0) direction = -1;
            if (direction == 0) return;

            double priceMove = PriceMoveATR(direction, atr);
            double histJump = HistJumpATR(direction, atr);

            // Label abbreviations: dir = direction allowed, atr = ATR, atr2 = second ATR, pm = price move / ATR,
            // hj = histogram jump / ATR, ma = fast MA minus slow MA (long needs > 0, short < 0),
            // flat = not already in a trade. Ranges in [min-max].
            var note = new CrossNote { Direction = direction, Anchor = Lows[Bip15][0] };
            bool pass = true;
            pass &= AddCondition(note, "dir " + (direction > 0 ? "L" : "S"), direction > 0 ? AllowLongs : AllowShorts, true);
            pass &= AddCondition(note, "atr " + atr.ToString("F2") + " [" + (EnableMinATR ? MinATR.ToString("0.##") : "") + "-" + (EnableMaxATR ? MaxATR.ToString("0.##") : "") + "]",
                ATRPasses(atr), EnableMinATR || EnableMaxATR);
            double atr2 = atr15b[0];
            pass &= AddCondition(note, "atr2 " + atr2.ToString("F2") + " [" + (EnableMinATR2 ? MinATR2.ToString("0.##") : "") + "-" + (EnableMaxATR2 ? MaxATR2.ToString("0.##") : "") + "]",
                (!EnableMinATR2 || atr2 >= MinATR2) && (!EnableMaxATR2 || atr2 <= MaxATR2), EnableMinATR2 || EnableMaxATR2);
            pass &= AddCondition(note, "pm " + priceMove.ToString("F2") + " [" + MinPriceMoveATR.ToString("0.##") + "-" + MaxPriceMoveATR.ToString("0.##") + "]",
                priceMove >= MinPriceMoveATR && priceMove <= MaxPriceMoveATR, EnablePriceMoveFilter);
            pass &= AddCondition(note, "hj " + histJump.ToString("F3") + " [" + MinHistJumpATR.ToString("0.###") + "-" + MaxHistJumpATR.ToString("0.###") + "]",
                histJump >= MinHistJumpATR && histJump <= MaxHistJumpATR, EnableHistJumpFilter);
            double maGap = fastMA15[0] - slowMA15[0];
            pass &= AddCondition(note, "ma" + FastMAPeriod + "-" + SlowMAPeriod + " " + maGap.ToString("+0.00;-0.00;0.00") + (direction > 0 ? " [>0]" : " [<0]"),
                direction > 0 ? maGap > 0 : maGap < 0, EnableMAFilter);
            pass &= AddCondition(note, "flat", flat, true);

            note.Entry = pass;
            note.Title = (direction > 0 ? "LONG" : "SHORT") + (pass ? " ENTRY" : " no entry");
            AddNote(note);
            Log(note.Title + " | " + string.Join(" | ", note.Lines.ConvertAll(l => (l.State == 0 ? "off " : l.State > 0 ? "ok " : "X ") + l.Text)));

            if (pass) Enter(direction, atr);
        }

        // Adds one condition line; disabled filters show their value but never block.
        private static bool AddCondition(CrossNote note, string text, bool met, bool enabled)
        {
            note.Lines.Add(new NoteLine { Text = text, State = !enabled ? 0 : met ? 1 : -1 });
            return !enabled || met;
        }

        // Notes are keyed by the chart (primary) bar that was current when the 15m bar closed.
        private void AddNote(CrossNote note)
        {
            if (!ShowCrossLabels) return;
            lock (notesLock) notes[CurrentBars[0]] = note;
        }

        private class CrossNote
        {
            public string Title;
            public int Direction;
            public bool Entry;
            public double Anchor;
            public readonly List<NoteLine> Lines = new List<NoteLine>();
        }

        private class NoteLine
        {
            public string Text;
            public int State; // 1 = met, -1 = failed, 0 = filter off
        }

        // Labels sit at the bottom of the chart; a line runs from each label up to the low of its bar.
        protected override void OnRender(ChartControl chartControl, ChartScale chartScale)
        {
            base.OnRender(chartControl, chartScale);
            if (IsInHitTest || !ShowCrossLabels || ChartBars == null || ChartPanel == null || RenderTarget == null) return;

            var visible = new List<KeyValuePair<int, CrossNote>>();
            int first = Math.Max(0, ChartBars.FromIndex), last = ChartBars.ToIndex;
            lock (notesLock)
                foreach (var item in notes)
                    if (item.Key >= first && item.Key <= last) visible.Add(item);
            if (visible.Count == 0) return;

            var factory = NinjaTrader.Core.Globals.DirectWriteFactory;
            float left = ChartPanel.X, right = ChartPanel.X + ChartPanel.W;
            float top = ChartPanel.Y, bottom = ChartPanel.Y + ChartPanel.H;
            float fontSize = (float)LabelFontSize;
            float lineHeight = fontSize * 1.3f, padX = 4f, padY = 3f, gap = 3f;
            var occupied = new List<SharpDX.RectangleF>();

            using (var format = new SharpDX.DirectWrite.TextFormat(factory, "Arial", fontSize))
            using (var green = new SharpDX.Direct2D1.SolidColorBrush(RenderTarget, new SharpDX.Color4(0.12f, 0.62f, 0.28f, 1f)))
            using (var red = new SharpDX.Direct2D1.SolidColorBrush(RenderTarget, new SharpDX.Color4(0.85f, 0.22f, 0.22f, 1f)))
            using (var grey = new SharpDX.Direct2D1.SolidColorBrush(RenderTarget, new SharpDX.Color4(0.5f, 0.5f, 0.5f, 1f)))
            using (var fill = new SharpDX.Direct2D1.SolidColorBrush(RenderTarget, new SharpDX.Color4(1f, 1f, 1f, 0.9f)))
            {
                foreach (var item in visible)
                {
                    CrossNote note = item.Value;
                    float x = chartControl.GetXByBarIndex(ChartBars, item.Key);
                    if (x < left || x > right) continue;

                    var rows = new List<Tuple<string, SharpDX.Direct2D1.SolidColorBrush>>();
                    var frame = note.Entry ? (note.Direction > 0 ? green : red) : grey;
                    rows.Add(Tuple.Create(note.Title, frame));
                    foreach (NoteLine line in note.Lines)
                        rows.Add(Tuple.Create(line.Text, line.State > 0 ? green : line.State < 0 ? red : grey));

                    float textWidth = 0f;
                    foreach (var row in rows)
                        using (var layout = new SharpDX.DirectWrite.TextLayout(factory, row.Item1, format, 400f, lineHeight))
                            textWidth = Math.Max(textWidth, layout.Metrics.Width);
                    float width = textWidth + 2f * padX, height = rows.Count * lineHeight + 2f * padY;
                    float tx = Math.Max(left, Math.Min(right - width, x - width / 2f));

                    // Start at the bottom and move up until the label no longer overlaps an earlier one.
                    float y = bottom - height - gap;
                    for (bool moved = true; moved && y > top; )
                    {
                        moved = false;
                        foreach (var used in occupied)
                            if (tx < used.Right + gap && tx + width > used.Left - gap && y < used.Bottom + gap && y + height > used.Top - gap)
                            { y = used.Top - height - gap; moved = true; }
                    }
                    var rect = new SharpDX.RectangleF(tx, y, width, height);
                    occupied.Add(rect);

                    float barY = chartScale.GetYByValue(note.Anchor) + 3f;
                    if (barY < y) RenderTarget.DrawLine(new SharpDX.Vector2(x, barY), new SharpDX.Vector2(x, y), frame, 1f);
                    RenderTarget.FillRectangle(rect, fill);
                    RenderTarget.DrawRectangle(rect, frame, 1f);

                    float ty = y + padY;
                    foreach (var row in rows)
                    {
                        using (var layout = new SharpDX.DirectWrite.TextLayout(factory, row.Item1, format, width, lineHeight))
                            RenderTarget.DrawTextLayout(new SharpDX.Vector2(tx + padX, ty), layout, row.Item2);
                        ty += lineHeight;
                    }
                }
            }
        }

        // Signal-bar close-to-close move in the trade direction, in ATR units (positive = moved with the trade).
        private double PriceMoveATR(int direction, double atr)
        {
            if (atr <= 0) return 0;
            return direction * (Closes[Bip15][0] - Closes[Bip15][1]) / atr;
        }

        // Change in the MACD histogram on the cross bar in the trade direction, in ATR units.
        private double HistJumpATR(int direction, double atr)
        {
            if (atr <= 0) return 0;
            return direction * (macd15.Diff[0] - macd15.Diff[1]) / atr;
        }

        private bool ATRPasses(double atr)
        {
            if (EnableMinATR && atr < MinATR) return false;
            if (EnableMaxATR && atr > MaxATR) return false;
            return true;
        }

        private void Enter(int direction, double atr)
        {
            activeSignal = direction > 0 ? LongName : ShortName;
            entryATR = atr;
            double stopDistance = InitialStopDistance(atr);
            double reference = Closes[Bip1][0];
            // Provisional stop from the last price; replaced with the real fill price in OnExecutionUpdate.
            double stop = Instrument.MasterInstrument.RoundToTickSize(direction > 0 ? reference - stopDistance : reference + stopDistance);
            SetStopLoss(activeSignal, CalculationMode.Price, stop, false);

            entryPending = true;
            Log((StrategyEnabled ? "MACD " : "RANDOM ") + Dir(direction) + " entry, ATR=" + atr.ToString("F2") + " stop~" + stop);
            if (direction > 0) EnterLong(Bip1, TradeQuantity, activeSignal);
            else EnterShort(Bip1, TradeQuantity, activeSignal);
        }

        private void On1mBar()
        {
            if (Position.MarketPosition == MarketPosition.Flat || exitPending || entryTime == DateTime.MinValue) return;
            bestPrice = tradeDirection > 0 ? Math.Max(bestPrice, Highs[Bip1][0]) : Math.Min(bestPrice, Lows[Bip1][0]);
            UpdateTrailingStop();
            if (exitPending) return;
            // Bar closing at entry + hold submits the exit, which fills at the open of the next bar (= entry + hold).
            if (!EnableHoldTime || holdCheckDone || Times[Bip1][0] < entryTime.AddMinutes(HoldMinutes)) return;
            holdCheckDone = true;

            if (EnableHoldMinProfit)
            {
                // Checked once at the hold time: a trade that has reached the minimum profit stays open (stops manage it).
                double profit = HoldUseBestProfit ? tradeDirection * (bestPrice - entryPrice) : tradeDirection * (Closes[Bip1][0] - entryPrice);
                if (profit >= HoldMinProfitPoints)
                {
                    Log("Hold time reached with " + profit.ToString("F2") + " pts >= " + HoldMinProfitPoints + ", staying in");
                    return;
                }
                Log("Hold time reached with " + profit.ToString("F2") + " pts < " + HoldMinProfitPoints + ", exiting");
            }

            exitPending = true;
            Log("Time exit after " + HoldMinutes + " min");
            if (Position.MarketPosition == MarketPosition.Long) ExitLong(Bip1, Position.Quantity, "TimeExit", activeSignal);
            else ExitShort(Bip1, Position.Quantity, "TimeExit", activeSignal);
        }

        private double InitialStopDistance(double atr)
        {
            return StopInPoints ? StopPoints : StopATRMultiplier * atr;
        }

        // Checked on every 1m bar close: moves the stop to level - distance once profit reaches a level.
        // The stop only ever moves in the trade's favour.
        private void UpdateTrailingStop()
        {
            if (!EnableTrail1 && !EnableTrail2) return;
            int dir = tradeDirection;
            double bestProfit = dir * (bestPrice - entryPrice);

            int stage = trailStage;
            if (EnableTrail1 && bestProfit >= Trail1Level) stage = Math.Max(stage, 1);
            if (EnableTrail2 && bestProfit >= Trail2Level) stage = Math.Max(stage, 2);
            if (stage == 0) return;
            if (stage != trailStage) { Log("Stop level " + stage + " reached, best profit " + bestProfit.ToString("F2") + " pts"); trailStage = stage; }

            double level = stage == 2 ? Trail2Level : Trail1Level;
            double distance = stage == 2 ? Trail2Distance : Trail1Distance;
            double reference = TrailKeepFollowing ? bestPrice : entryPrice + dir * level;
            double newStop = Instrument.MasterInstrument.RoundToTickSize(reference - dir * distance);
            if (dir * (newStop - currentStop) <= 0) return;

            currentStop = newStop;
            if (dir * (Closes[Bip1][0] - newStop) <= 0)
            {
                // Price has already come back through the new stop: a stop order there would be rejected, exit at market.
                exitPending = true;
                Log("Price already through new stop " + newStop + ", exiting at market");
                if (dir > 0) ExitLong(Bip1, Position.Quantity, "TrailExit", activeSignal);
                else ExitShort(Bip1, Position.Quantity, "TrailExit", activeSignal);
                return;
            }
            SetStopLoss(activeSignal, CalculationMode.Price, newStop, false);
            Log("Stop moved to " + newStop + " (level " + stage + ")");
        }

        protected override void OnExecutionUpdate(Execution execution, string executionId, double price, int quantity,
            MarketPosition marketPosition, string orderId, DateTime time)
        {
            Order order = execution.Order;
            if (order == null) return;

            bool isEntry = order.Name == LongName || order.Name == ShortName;
            if (isEntry && order.OrderState == OrderState.Filled)
            {
                entryPending = false;
                entryTime = time;
                double stopDistance = InitialStopDistance(entryATR);
                double fill = order.AverageFillPrice;
                tradeDirection = order.OrderAction == OrderAction.Buy ? 1 : -1;
                double stop = Instrument.MasterInstrument.RoundToTickSize(fill - tradeDirection * stopDistance);
                SetStopLoss(order.Name, CalculationMode.Price, stop, false);
                entryPrice = fill;
                bestPrice = fill;
                currentStop = stop;
                trailStage = 0;
                holdCheckDone = false;
                Log("Filled " + order.Name + " @ " + fill + ", initial stop " + stop);
            }

            if (Position.MarketPosition == MarketPosition.Flat && !isEntry)
            {
                exitPending = false;
                entryTime = DateTime.MinValue;
            }
        }

        protected override void OnOrderUpdate(Order order, double limitPrice, double stopPrice, int quantity, int filled,
            double averageFillPrice, OrderState orderState, DateTime time, ErrorCode error, string comment)
        {
            bool dead = orderState == OrderState.Cancelled || orderState == OrderState.Rejected;
            if (!dead) return;
            if ((order.Name == LongName || order.Name == ShortName) && filled == 0) entryPending = false;
            if (order.Name == "TimeExit" || order.Name == "TrailExit") exitPending = false;
        }

        private static string Dir(int direction) { return direction > 0 ? "LONG" : "SHORT"; }

        private void Log(string message)
        {
            if (PrintLog) Print(Time[0].ToString("yyyy-MM-dd HH:mm") + " [Dornell_Momentum] " + message);
        }

        #region Properties

        [NinjaScriptProperty]
        [Display(Name = "Strategy on (off = random entries)", GroupName = "01 - General", Order = 0)]
        public bool StrategyEnabled { get; set; }

        [NinjaScriptProperty]
        [Range(1, int.MaxValue)]
        [Display(Name = "Quantity", GroupName = "01 - General", Order = 1)]
        public int TradeQuantity { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Allow longs", GroupName = "01 - General", Order = 2)]
        public bool AllowLongs { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Allow shorts", GroupName = "01 - General", Order = 3)]
        public bool AllowShorts { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Print log", GroupName = "01 - General", Order = 4)]
        public bool PrintLog { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show cross labels on chart", GroupName = "01 - General", Order = 5)]
        public bool ShowCrossLabels { get; set; }

        [NinjaScriptProperty]
        [Range(6, 30)]
        [Display(Name = "Cross label font size", GroupName = "01 - General", Order = 6)]
        public double LabelFontSize { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "15m MACD fast", GroupName = "02 - 15m MACD entry", Order = 0)]
        public int MACDFast { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "15m MACD slow", GroupName = "02 - 15m MACD entry", Order = 1)]
        public int MACDSlow { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "15m MACD signal", GroupName = "02 - 15m MACD entry", Order = 2)]
        public int MACDSignal { get; set; }


        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "ATR length (15m bars)", GroupName = "03 - ATR filter", Order = 0)]
        public int ATRPeriod { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable minimum ATR", GroupName = "03 - ATR filter", Order = 1)]
        public bool EnableMinATR { get; set; }

        [NinjaScriptProperty]
        [Range(0, double.MaxValue)]
        [Display(Name = "Minimum ATR (points)", GroupName = "03 - ATR filter", Order = 2)]
        public double MinATR { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable maximum ATR", GroupName = "03 - ATR filter", Order = 3)]
        public bool EnableMaxATR { get; set; }

        [NinjaScriptProperty]
        [Range(0, double.MaxValue)]
        [Display(Name = "Maximum ATR (points)", GroupName = "03 - ATR filter", Order = 4)]
        public double MaxATR { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "ATR 2 length (15m bars)", GroupName = "03 - ATR filter", Order = 5)]
        public int ATR2Period { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable minimum ATR 2", GroupName = "03 - ATR filter", Order = 6)]
        public bool EnableMinATR2 { get; set; }

        [NinjaScriptProperty]
        [Range(0, double.MaxValue)]
        [Display(Name = "Minimum ATR 2 (points)", GroupName = "03 - ATR filter", Order = 7)]
        public double MinATR2 { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable maximum ATR 2", GroupName = "03 - ATR filter", Order = 8)]
        public bool EnableMaxATR2 { get; set; }

        [NinjaScriptProperty]
        [Range(0, double.MaxValue)]
        [Display(Name = "Maximum ATR 2 (points)", GroupName = "03 - ATR filter", Order = 9)]
        public double MaxATR2 { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable MA trend filter (long: fast > slow, short: fast < slow)", GroupName = "04 - MA trend filter", Order = 0)]
        public bool EnableMAFilter { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "Fast SMA (15m bars)", GroupName = "04 - MA trend filter", Order = 1)]
        public int FastMAPeriod { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "Slow SMA (15m bars)", GroupName = "04 - MA trend filter", Order = 2)]
        public int SlowMAPeriod { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show MAs on chart", GroupName = "04 - MA trend filter", Order = 3)]
        public bool ShowMAs { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable price-move filter", GroupName = "05 - Momentum (cross strength)", Order = 0)]
        public bool EnablePriceMoveFilter { get; set; }

        [NinjaScriptProperty]
        [Range(-100.0, 100.0)]
        [Display(Name = "Min price move (x ATR)", GroupName = "05 - Momentum (cross strength)", Order = 1)]
        public double MinPriceMoveATR { get; set; }

        [NinjaScriptProperty]
        [Range(-100.0, 100.0)]
        [Display(Name = "Max price move (x ATR)", GroupName = "05 - Momentum (cross strength)", Order = 2)]
        public double MaxPriceMoveATR { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable histogram-jump filter", GroupName = "05 - Momentum (cross strength)", Order = 3)]
        public bool EnableHistJumpFilter { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Min histogram jump (x ATR)", GroupName = "05 - Momentum (cross strength)", Order = 4)]
        public double MinHistJumpATR { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Max histogram jump (x ATR)", GroupName = "05 - Momentum (cross strength)", Order = 5)]
        public double MaxHistJumpATR { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Stop in points (off = x ATR)", GroupName = "06 - Exits", Order = 0)]
        public bool StopInPoints { get; set; }

        [NinjaScriptProperty]
        [Range(0.1, 100)]
        [Display(Name = "Stop (x ATR)", GroupName = "06 - Exits", Order = 1)]
        public double StopATRMultiplier { get; set; }

        [NinjaScriptProperty]
        [Range(0.01, 10000)]
        [Display(Name = "Stop (points)", GroupName = "06 - Exits", Order = 2)]
        public double StopPoints { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable hold-time exit", GroupName = "06 - Exits", Order = 3)]
        public bool EnableHoldTime { get; set; }

        [NinjaScriptProperty]
        [Range(1, 100000)]
        [Display(Name = "Hold time (minutes)", GroupName = "06 - Exits", Order = 4)]
        public int HoldMinutes { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Hold time: stay in if profit reached", GroupName = "06 - Exits", Order = 5)]
        public bool EnableHoldMinProfit { get; set; }

        [NinjaScriptProperty]
        [Range(-10000, 10000)]
        [Display(Name = "Hold time: min profit (points)", GroupName = "06 - Exits", Order = 6)]
        public double HoldMinProfitPoints { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Hold time: use best profit reached (off = current)", GroupName = "06 - Exits", Order = 7)]
        public bool HoldUseBestProfit { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable stop level 1", GroupName = "06 - Exits", Order = 8)]
        public bool EnableTrail1 { get; set; }

        [NinjaScriptProperty]
        [Range(0.01, 10000)]
        [Display(Name = "Level 1 (points profit)", GroupName = "06 - Exits", Order = 9)]
        public double Trail1Level { get; set; }

        [NinjaScriptProperty]
        [Range(0, 10000)]
        [Display(Name = "Level 1 stop distance (points)", GroupName = "06 - Exits", Order = 10)]
        public double Trail1Distance { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable stop level 2", GroupName = "06 - Exits", Order = 11)]
        public bool EnableTrail2 { get; set; }

        [NinjaScriptProperty]
        [Range(0.01, 10000)]
        [Display(Name = "Level 2 (points profit)", GroupName = "06 - Exits", Order = 12)]
        public double Trail2Level { get; set; }

        [NinjaScriptProperty]
        [Range(0, 10000)]
        [Display(Name = "Level 2 stop distance (points)", GroupName = "06 - Exits", Order = 13)]
        public double Trail2Distance { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Keep trailing best price after a level", GroupName = "06 - Exits", Order = 14)]
        public bool TrailKeepFollowing { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Random entry chance per 15m bar (%)", GroupName = "07 - Random mode (strategy off)", Order = 0)]
        public double RandomEntryChancePercent { get; set; }

        [NinjaScriptProperty]
        [Range(0, int.MaxValue)]
        [Display(Name = "Random seed (0 = different every run)", GroupName = "07 - Random mode (strategy off)", Order = 1)]
        public int RandomSeed { get; set; }

        #endregion
    }
}
