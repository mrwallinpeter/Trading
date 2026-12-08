#region Using declarations
using System;
using System.Collections.Generic;
using System.ComponentModel.DataAnnotations;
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
    // Dornell_Trend: marks up- and downtrends on a 5-minute chart from the slope of an
    // SMA, and trades 15m MACD histogram zero crosses with a time exit.
    //
    // Entry (checked when each 15m bar closes, filled at the next 1m bar open):
    //   long when the MACD(5,36,5) histogram crosses above zero, short when it crosses below.
    //   Optional filters: only during a trend; only in the trend's direction; only when the
    //   15m SMA is above (long) / below (short) both the 1h and 4h SMAs. One position at a time.
    // Trend entry (optional, checked on 5m closes): once per trend, in the trend's direction,
    //   on the first close at least TrendEntryDelayBars bars after the trend was confirmed,
    //   when flat. Same exits as MACD trades.
    // Exits (managed on 1m bar closes; each can be switched off):
    //   stop loss     StopPoints from the entry price;
    //   target 1      once the best price reaches +Target1Points, the stop moves to
    //                 Target1Points - Target1StopBelow from entry;
    //   target 2      once the best price reaches +Target2Points, the stop trails
    //                 TrailATR x ATR(5m) behind the best price (it never moves back);
    //   time exit     if the best move since entry has not reached +TimeExitMinPoints
    //                 after TimeExitMinutes, exit at market (checked in every phase);
    //   session close.
    // A stop that would already be through the market is replaced by a market exit.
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
    //   After a trend ends, no new trend may start for LockoutBars bars.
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
        private SMA[] tfSma;                // 5m, 15m, 1h, 4h
        private MACD macd15;
        private double macdHist = double.NaN;
        private bool valid;

        // Trade management (reset when the position goes flat).
        private const int MinuteSeries = 4;
        private int tradeNumber;
        private string activeSignal;        // unique entry name per trade, so stops never carry over
        private bool entryPending, exitPending, t1Hit, t2Hit;
        private bool activeIsTrend;         // the open trade came from the trend entry
        private int tradeDir;               // +1 long, -1 short
        private int trendEnteredSeg = -1;   // one trend entry per trend
        private DateTime entryTime = DateTime.MinValue;
        private double entryPrice = double.NaN, bestPrice = double.NaN, currentStop = double.NaN;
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
        private int endedBar = -1;          // bar on which the last trend ended (lockout start)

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
                Description = "Marks SMA-slope trends; trades 15m MACD histogram zero crosses with a time exit.";
                Calculate = Calculate.OnBarClose;
                EntriesPerDirection = 1;
                EntryHandling = EntryHandling.AllEntries;
                IsExitOnSessionCloseStrategy = true;
                ExitOnSessionCloseSeconds = 30;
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
                LockoutBars = 3;
                PivotLookback = 20;

                ShowShading = true;
                ShadingOpacity = 15;
                ShowSegments = true;
                ShowLabels = true;
                ShowInfo = true;

                ShowSMA5m = ShowSMA15m = ShowSMA1h = ShowSMA4h = true;
                SMA5mPeriod = SMA15mPeriod = SMA1hPeriod = SMA4hPeriod = 20;

                EnableMACDEntries = true;
                MACDFast = 5; MACDSlow = 36; MACDSmooth = 5;
                Contracts = 1;
                EnableTrendEntries = false;
                TrendEntryDelayBars = 0;
                OnlyInTrend = false;
                AgreeWithTrend = false;
                RequireSMAStack = false;
                ShowRejected = true;
                EnableStopLoss = true; StopPoints = 10;
                EnableTarget1 = true; Target1Points = 6; Target1StopBelow = 4;
                EnableTarget2 = true; Target2Points = 12; TrailATR = 2.0;
                EnableTimeExit = true; TimeExitMinutes = 30; TimeExitMinPoints = 3;

                AddPlot(Brushes.Gray, "SMA");
                // Multi-timeframe SMAs; they do not affect trend detection (the 15m/1h/4h
                // values are used by the optional SMA entry filter).
                AddPlot(new Stroke(Brushes.DodgerBlue, 1), PlotStyle.Line, "SMA 5m");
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
                if (BarsPeriod.BarsPeriodType != BarsPeriodType.Minute || BarsPeriod.Value != 5)
                    Print(Name + ": built for a 5-minute chart; thresholds are per bar and will mean something else here.");
                if (EndThreshold >= StartThreshold)
                { Print(Name + ": backup end slope must be lower than the start threshold. Strategy inactive."); valid = false; }
                if (MinConsistentBars > SlopeLookback)
                { Print(Name + ": minimum consistent bars cannot exceed the slope lookback k. Strategy inactive."); valid = false; }
                if (MACDFast >= MACDSlow)
                { Print(Name + ": MACD fast period must be shorter than slow. Strategy inactive."); valid = false; }
                if (EnableTarget1 && EnableTarget2 && Target2Points <= Target1Points)
                { Print(Name + ": target 2 must be further than target 1. Strategy inactive."); valid = false; }

                sma = SMA(SMAPeriod);
                atr = ATR(ATRPeriod);
                tfSma = new SMA[] { SMA(BarsArray[0], SMA5mPeriod), SMA(BarsArray[1], SMA15mPeriod),
                    SMA(BarsArray[2], SMA1hPeriod), SMA(BarsArray[3], SMA4hPeriod) };
                macd15 = MACD(BarsArray[1], MACDFast, MACDSlow, MACDSmooth);
                macdHist = double.NaN;
                tradeNumber = 0;
                activeSignal = null;
                entryPending = activeIsTrend = false;
                tradeDir = 0;
                trendEnteredSeg = -1;
                ResetTrade();
                upShade = MakeShade(Colors.ForestGreen);
                downShade = MakeShade(Colors.Firebrick);

                state = upStreak = downStreak = 0;
                ResetEndConfirmation();
                slope = slopeAtr = double.NaN;
                segId = 0;
                segStartBar = segConfirmBar = segPeakBar = -1;
                lastSegEndBar = 0;
                endedBar = -1;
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
            if (!valid) return;
            // The 15m bar is processed after the 5m bar closing at the same time, so the
            // trend state it sees is already up to date.
            if (BarsInProgress == 1) { ProcessMACDEntry(); return; }
            if (BarsInProgress == MinuteSeries) { ManagePosition(); return; }
            if (BarsInProgress != 0) return;
            Values[0][0] = sma[0];
            PlotTimeframeSMAs();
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
            // After a trend has ended, no new trend starts for LockoutBars bars; the start
            // conditions keep counting, so a trend can start as soon as the lockout is over.
            bool green = Close[0] > Open[0], red = Close[0] < Open[0];
            bool canStart = state != 0 || !InLockout();
            if (canStart && state != 1 && upStreak >= ConfirmBars && (!RequireCandleColour || green))
            { if (state == -1) EndSegment("reversal"); StartSegment(1); }
            else if (canStart && state != -1 && downStreak >= ConfirmBars && (!RequireCandleColour || red))
            { if (state == 1) EndSegment("reversal"); StartSegment(-1); }

            ProcessTrendTrade();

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

        // Plots 1-4: SMAs of the 5m, 15m, 1h and 4h series, from completed bars only.
        // A higher-timeframe bar that closes at the same time as a 5m bar is processed
        // after it, so its new value appears from the next 5m bar (a 5-minute step delay).
        private void PlotTimeframeSMAs()
        {
            bool[] show = { ShowSMA5m, ShowSMA15m, ShowSMA1h, ShowSMA4h };
            int[] periods = { SMA5mPeriod, SMA15mPeriod, SMA1hPeriod, SMA4hPeriod };
            for (int i = 0; i < 4; i++)
                if (show[i] && CurrentBars[i] >= periods[i] - 1)
                    Values[i + 1][0] = tfSma[i][0];
        }

        // 15m MACD histogram zero cross, evaluated when the 15m bar closes. The order is
        // submitted to the 1m series and fills at the next 1m bar open (the same open as
        // the next 5m bar), so exits are managed from the first minute.
        private void ProcessMACDEntry()
        {
            if (CurrentBars[0] < 0 || CurrentBars[1] < MACDSlow + MACDSmooth) return;
            double prev = macd15.Diff[1], cur = macd15.Diff[0];
            macdHist = cur;
            if (!EnableMACDEntries) return;
            int direction = prev <= 0 && cur > 0 ? 1 : prev >= 0 && cur < 0 ? -1 : 0;
            if (direction == 0) return;

            string reason = null;
            if (Position.MarketPosition != MarketPosition.Flat || entryPending) reason = "in position";
            else if (OnlyInTrend && state == 0) reason = "no trend";
            else if (AgreeWithTrend && state != direction) reason = "against trend";
            else if (RequireSMAStack && !SMAStackAgrees(direction)) reason = "SMA filter";
            if (reason != null)
            {
                if (ShowRejected && ChartControl != null)
                {
                    double y = direction > 0 ? Lows[1][0] : Highs[1][0];
                    Draw.Text(this, "DT_Rejected_" + CurrentBars[1], false,
                        (direction > 0 ? "MACD long x " : "MACD short x ") + reason, Times[1][0], y,
                        direction > 0 ? -15 : 15, Brushes.Gray, new SimpleFont("Arial", 9),
                        System.Windows.TextAlignment.Center, Brushes.Transparent, Brushes.Transparent, 0);
                }
                return;
            }

            SubmitEntry(direction, "MACD", false);
        }

        // Trend entry: once per trend, on the first 5m close at least TrendEntryDelayBars
        // bars after the trend was confirmed (0 = the confirmation bar itself), when flat.
        // Exits are the same as for MACD trades.
        private void ProcessTrendTrade()
        {
            if (!EnableTrendEntries || state == 0 || segId == trendEnteredSeg) return;
            if (CurrentBar - segConfirmBar < TrendEntryDelayBars) return;
            if (Position.MarketPosition != MarketPosition.Flat || entryPending || exitPending) return;
            trendEnteredSeg = segId;
            SubmitEntry(state, "Trend", true);
        }

        // Shared entry for MACD and trend trades. Orders go to the 1m series and fill at
        // the next 1m bar open. Each trade gets a unique name, so its stop never carries over.
        private void SubmitEntry(int direction, string prefix, bool isTrend)
        {
            if (CurrentBars[MinuteSeries] < 0) return;
            ResetTrade();
            tradeNumber++;
            activeIsTrend = isTrend;
            tradeDir = direction;
            activeSignal = prefix + (direction > 0 ? "Long_" : "Short_") + tradeNumber;
            // The initial stop is set in ticks before the entry, so it applies from the fill.
            if (EnableStopLoss && TickSize > 0)
                SetStopLoss(activeSignal, CalculationMode.Ticks, Math.Max(1, Math.Round(StopPoints / TickSize)), false);
            Order entry = direction > 0 ? EnterLong(MinuteSeries, Contracts, activeSignal)
                                        : EnterShort(MinuteSeries, Contracts, activeSignal);
            entryPending = entry != null;
        }

        // 15m SMA above (long) / below (short) both the 1h and 4h SMAs. At :00 the 1h and
        // 4h bars closing at the same time are processed after the 15m bar, so their
        // values are from the previous completed bar there.
        private bool SMAStackAgrees(int direction)
        {
            if (CurrentBars[1] < SMA15mPeriod - 1 || CurrentBars[2] < SMA1hPeriod - 1 || CurrentBars[3] < SMA4hPeriod - 1)
                return false;
            double s15 = tfSma[1][0], s1h = tfSma[2][0], s4h = tfSma[3][0];
            return direction > 0 ? s15 > s1h && s15 > s4h : s15 < s1h && s15 < s4h;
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

        // Trailing stop TrailATR x ATR(5m) behind the best price since entry.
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
            SetStopLoss(activeSignal, CalculationMode.Price, stop, false);
            currentStop = stop;
        }

        private void ExitNow(string name)
        {
            exitPending = true;
            if (Position.MarketPosition == MarketPosition.Long) ExitLong(MinuteSeries, Position.Quantity, name, activeSignal);
            else ExitShort(MinuteSeries, Position.Quantity, name, activeSignal);
        }

        private void MarkEvent(string text, int dir)
        {
            if (ChartControl == null) return;
            Draw.Text(this, "DT_" + text + "_" + tradeNumber, false, text, Times[MinuteSeries][0],
                dir > 0 ? Highs[MinuteSeries][0] : Lows[MinuteSeries][0], dir * 12, Brushes.RoyalBlue,
                new SimpleFont("Arial", 9), System.Windows.TextAlignment.Center,
                Brushes.Transparent, Brushes.Transparent, 0);
        }

        private void ResetTrade()
        {
            exitPending = t1Hit = t2Hit = false;
            entryTime = DateTime.MinValue;
            entryPrice = bestPrice = currentStop = double.NaN;
        }

        // The first entry fill starts the trade clock and sets the reference prices.
        protected override void OnExecutionUpdate(Execution execution, string executionId, double price,
            int quantity, MarketPosition marketPosition, string orderId, DateTime time)
        {
            if (execution == null || execution.Order == null || execution.Order.Name != activeSignal) return;
            if (entryTime != DateTime.MinValue) return;
            entryTime = time;
            entryPrice = bestPrice = price;
            int dir = execution.Order.OrderAction == OrderAction.Buy ? 1 : -1;
            currentStop = EnableStopLoss ? entryPrice - dir * StopPoints : double.NaN;
        }

        protected override void OnOrderUpdate(Order order, double limitPrice, double stopPrice, int quantity,
            int filled, double averageFillPrice, OrderState orderState, DateTime time, ErrorCode error, string comment)
        {
            if (order == null) return;
            if (order.Name == activeSignal
                && (orderState == OrderState.Filled || orderState == OrderState.Cancelled || orderState == OrderState.Rejected))
                entryPending = false;
            // A market exit that was not filled may be tried again.
            if ((order.Name == "TimeExit" ||order.Name == "T1StopExit" || order.Name == "TrailExit")
                && (orderState == OrderState.Cancelled || orderState == OrderState.Rejected))
                exitPending = false;
        }

        // Whatever closed the position (stop, market exit, session close), start clean.
        protected override void OnPositionUpdate(Position position, double averagePrice, int quantity, MarketPosition marketPosition)
        {
            if (marketPosition == MarketPosition.Flat) ResetTrade();
        }

        // True on the bar a trend ended and the LockoutBars bars after it (0 = off).
        private bool InLockout()
        {
            return LockoutBars > 0 && endedBar >= 0 && CurrentBar - endedBar <= LockoutBars;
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
            endedBar = CurrentBar;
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
            else if (InLockout() && LockoutBars - (CurrentBar - endedBar) > 0)
                text += string.Format("\nLockout: no new trend for the next {0} bar(s)", LockoutBars - (CurrentBar - endedBar));
            text += string.Format("\nMACD 15m histogram: {0:+0.000;-0.000;0.000}", macdHist);
            if (Position.MarketPosition != MarketPosition.Flat)
                text += string.Format("\nPosition ({8}): {0} {1} @ {2:0.00}, stop {3}, best {4:+0.00;-0.00} pts, T1 {5}, T2 {6}, time check {7:HH:mm}",
                    Position.MarketPosition, Position.Quantity, entryPrice,
                    double.IsNaN(currentStop) ? "none" : currentStop.ToString("0.00"),
                    (Position.MarketPosition == MarketPosition.Long ? 1 : -1) * (bestPrice - entryPrice),
                    t1Hit ? "hit" : "-", t2Hit ? "hit, trailing" : "-", entryTime.AddMinutes(TimeExitMinutes),
                    activeIsTrend ? "trend" : "MACD");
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
        [Range(0, 500)]
        [Display(Name = "Lockout after trend end (bars; 0 = off)", GroupName = "03 - Trend end", Order = 4)]
        public int LockoutBars { get; set; }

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

        [NinjaScriptProperty]
        [Display(Name = "Show 5m SMA", GroupName = "05 - Timeframe SMAs", Order = 0)]
        public bool ShowSMA5m { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "5m SMA period", GroupName = "05 - Timeframe SMAs", Order = 1)]
        public int SMA5mPeriod { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show 15m SMA", GroupName = "05 - Timeframe SMAs", Order = 2)]
        public bool ShowSMA15m { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "15m SMA period", GroupName = "05 - Timeframe SMAs", Order = 3)]
        public int SMA15mPeriod { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show 1h SMA", GroupName = "05 - Timeframe SMAs", Order = 4)]
        public bool ShowSMA1h { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "1h SMA period", GroupName = "05 - Timeframe SMAs", Order = 5)]
        public int SMA1hPeriod { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show 4h SMA", GroupName = "05 - Timeframe SMAs", Order = 6)]
        public bool ShowSMA4h { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "4h SMA period", GroupName = "05 - Timeframe SMAs", Order = 7)]
        public int SMA4hPeriod { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable MACD entries", GroupName = "06 - MACD entry (15m)", Order = 0)]
        public bool EnableMACDEntries { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "MACD fast", GroupName = "06 - MACD entry (15m)", Order = 1)]
        public int MACDFast { get; set; }

        [NinjaScriptProperty]
        [Range(2, 500)]
        [Display(Name = "MACD slow", GroupName = "06 - MACD entry (15m)", Order = 2)]
        public int MACDSlow { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "MACD signal", GroupName = "06 - MACD entry (15m)", Order = 3)]
        public int MACDSmooth { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "Contracts", GroupName = "06 - MACD entry (15m)", Order = 4)]
        public int Contracts { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Only enter during a trend", GroupName = "07 - MACD entry filters", Order = 0)]
        public bool OnlyInTrend { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Only enter in the trend's direction", GroupName = "07 - MACD entry filters", Order = 1)]
        public bool AgreeWithTrend { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "15m SMA above (long) / below (short) 1h and 4h SMAs", GroupName = "07 - MACD entry filters", Order = 2)]
        public bool RequireSMAStack { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show rejected signals", GroupName = "07 - MACD entry filters", Order = 3)]
        public bool ShowRejected { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable stop loss", GroupName = "09 - Stop loss", Order = 0)]
        public bool EnableStopLoss { get; set; }

        [NinjaScriptProperty]
        [Range(0.25, 1000.0)]
        [Display(Name = "Stop loss (points from entry)", GroupName = "09 - Stop loss", Order = 1)]
        public double StopPoints { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable target 1 (move stop)", GroupName = "10 - Target 1", Order = 0)]
        public bool EnableTarget1 { get; set; }

        [NinjaScriptProperty]
        [Range(0.25, 1000.0)]
        [Display(Name = "Target 1 (points in profit)", GroupName = "10 - Target 1", Order = 1)]
        public double Target1Points { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 1000.0)]
        [Display(Name = "New stop: points below target 1", GroupName = "10 - Target 1", Order = 2)]
        public double Target1StopBelow { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable target 2 (start trailing)", GroupName = "11 - Target 2 trailing stop", Order = 0)]
        public bool EnableTarget2 { get; set; }

        [NinjaScriptProperty]
        [Range(0.25, 1000.0)]
        [Display(Name = "Target 2 (points in profit)", GroupName = "11 - Target 2 trailing stop", Order = 1)]
        public double Target2Points { get; set; }

        [NinjaScriptProperty]
        [Range(0.1, 100.0)]
        [Display(Name = "Trailing distance (x ATR 5m)", GroupName = "11 - Target 2 trailing stop", Order = 2)]
        public double TrailATR { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable time exit", GroupName = "08 - Time exit", Order = 0)]
        public bool EnableTimeExit { get; set; }

        [NinjaScriptProperty]
        [Range(1, 10000)]
        [Display(Name = "After (minutes from entry)", GroupName = "08 - Time exit", Order = 1)]
        public int TimeExitMinutes { get; set; }

        [NinjaScriptProperty]
        [Range(0.25, 1000.0)]
        [Display(Name = "Exit if best move has not reached (points)", GroupName = "08 - Time exit", Order = 2)]
        public double TimeExitMinPoints { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable trend entries", GroupName = "12 - Trend entry", Order = 0)]
        public bool EnableTrendEntries { get; set; }

        [NinjaScriptProperty]
        [Range(0, 500)]
        [Display(Name = "Enter after trend active for (5m bars; 0 = at start)", GroupName = "12 - Trend entry", Order = 1)]
        public int TrendEntryDelayBars { get; set; }
        #endregion
    }
}
