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
using NinjaTrader.NinjaScript.Indicators;
using NinjaTrader.NinjaScript.DrawingTools;
#endregion

namespace NinjaTrader.NinjaScript.Strategies
{
    // What crosses zero to trigger an entry.
    public enum DornellCrossOf { Histogram, MacdLine }

    // The entry signal: the close breaks through the 5m SMA, or the MACD crosses zero.
    public enum DornellSignal5m { SmaBreak, MacdCross }

    // DornellMacdCross5m (2026-12-28): a simple breakout strategy, meant for a 5m chart.
    //
    // Entry (one position at a time, decided at a chart-bar close; orders on the 1m series):
    //   Signal (SignalType):
    //     SmaBreak   the chart bar closes above the chart SMA (SMAPeriod) after the previous bar closed
    //                at or below it: long; closes below after at or above: short.
    //     MacdCross  the MACD histogram (or the MACD line, CrossOf) crosses zero on the chart bar:
    //                long when it crosses above, short when it crosses below.
    //   MACD area filter (AreaFilterOn): area = sum of the MACD histogram (MACD settings in 01) / ATR(AreaATRPeriod)
    //     x 100 over the chart bars since the histogram last crossed zero, in % of ATR, as in
    //     DornellMomentumStrategy: n bars after the cross a bar counts 0.5^(n / AreaHalfLife) (0 = all
    //     fully); with AreaDeduct a bar whose histogram shrank is subtracted. Signed in the trade's
    //     direction (negative when the histogram is on the other side of zero). No entry when it is
    //     below MinArea or (MaxArea > 0) above MaxArea.
    //   1h SMA slope filter (Min1hSlopeOn): slope = (last completed 1h SMA - the one SlopeBars 1h bars
    //     before) / SlopeBars / SMA x 100, % of price per 1h bar, signed in the trade's direction.
    //     No entry when the slope is below Min1hSlope (e.g. 0.01 = the 1h SMA rises at least 0.01 %
    //     per hour for a long; a negative value allows a slightly falling SMA).
    //   ATR filter (MinATR / MaxATR, points, 0 = off): no entry when ATR(ATRPeriod) of the chart bars
    //     on the signal bar is below MinATR or above MaxATR.
    //   Entry hours (EntryFrom = EntryTo = always): chart time, HHMM, may span midnight.
    //   ATR limit entry (LimitATR, 0 = at market): a limit order LimitATR x ATR(ATRPeriod) of the chart
    //     bars below (long) / above (short) the signal bar's close, valid LimitBars chart bars.
    // Exits (distances in ATR of the signal bar, fixed for the trade; 0 = off):
    //   stop        StopATR x ATR from the entry price, a stop order on the 1m series;
    //   target      TargetATR x ATR from the entry price, a limit order on the 1m series;
    //   trailing    TrailATR x ATR behind the best 1m high (long) / low (short) since entry; the
    //               stop only moves in the trade's favour (with or without StopATR);
    //   reverse     (ExitOnOppositeCross) the signal fires against the trade (the close breaks back
    //               through the SMA, or the MACD crosses back), at the chart-bar close, filled at the
    //               next 1m open;
    //   session close.
    public class DornellMacdCross5m : Strategy
    {
        private const int HourSeries = 1;       // BarsArray[1]: 60m, for the 1h SMA
        private const int MinuteSeries = 2;     // BarsArray[2]: 1m, orders and the trailing stop

        private MACD macd;
        private SMA sma;
        private ATR atr, areaAtr;
        private double areaHist, area;          // MACD area: last histogram and area since its cross, % of ATR
        private int areaAge;
        private bool areaReady;
        private SMA sma1h;
        private bool valid;

        // The trade (reset when flat).
        private int tradeNumber, tradeDir, entryDeadline;
        private string signal;
        private bool entryPending, exitPending;
        private Order entryOrder, stopOrder, targetOrder;
        private double tradeAtr = double.NaN, entryPrice = double.NaN, bestPrice = double.NaN;
        private double stopPrice = double.NaN, targetPrice = double.NaN;

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Name = "DornellMacdCross5m";
                Description = "5m SMA breakout (or MACD zero-cross) entries with a 1h SMA slope filter, an ATR limit entry and ATR exits.";
                Calculate = Calculate.OnBarClose;
                EntriesPerDirection = 1;
                EntryHandling = EntryHandling.AllEntries;
                IsExitOnSessionCloseStrategy = true;
                ExitOnSessionCloseSeconds = 30;
                BarsRequiredToTrade = 0;

                SignalType = DornellSignal5m.SmaBreak;
                SMAPeriod = 20;
                MACDFast = 5; MACDSlow = 36; MACDSmooth = 5;
                CrossOf = DornellCrossOf.Histogram;
                Contracts = 1;
                EnableLongs = true; EnableShorts = false;
                EntryFrom = 1400; EntryTo = 2100;
                ATRPeriod = 14;
                MinATR = 0; MaxATR = 0;
                AreaFilterOn = false; MinArea = 10; MaxArea = 0; AreaATRPeriod = 2760; AreaHalfLife = 12; AreaDeduct = true;
                LimitATR = 0.1; LimitBars = 2;
                Min1hSlopeOn = true; SMA1hPeriod = 20; SlopeBars = 3; Min1hSlope = 0;
                StopATR = 2; TargetATR = 3; TrailATR = 0;
                ExitOnOppositeCross = false;
                ShowRejected = true;

                AddPlot(new Stroke(Brushes.DarkViolet, 2), PlotStyle.Line, "SMA 1h");
                AddPlot(new Stroke(Brushes.DodgerBlue, 2), PlotStyle.Line, "SMA 5m");
            }
            else if (State == State.Configure)
            {
                AddDataSeries(BarsPeriodType.Minute, 60);   // BarsArray[1]
                AddDataSeries(BarsPeriodType.Minute, 1);    // BarsArray[2]
            }
            else if (State == State.DataLoaded)
            {
                valid = (SignalType != DornellSignal5m.MacdCross && !AreaFilterOn) || MACDFast < MACDSlow;
                if (!valid) Print(Name + ": MACD fast period must be shorter than slow. Strategy inactive.");
                macd = MACD(BarsArray[0], MACDFast, MACDSlow, MACDSmooth);
                sma = SMA(BarsArray[0], SMAPeriod);
                atr = ATR(BarsArray[0], ATRPeriod);
                areaAtr = ATR(BarsArray[0], AreaATRPeriod);
                areaHist = area = 0; areaAge = 0; areaReady = false;
                sma1h = SMA(BarsArray[HourSeries], SMA1hPeriod);
                tradeNumber = 0;
                ResetTrade();
            }
        }

        protected override void OnBarUpdate()
        {
            if (!valid) return;
            if (BarsInProgress == MinuteSeries) { TrailStop(); return; }
            if (BarsInProgress != 0) return;
            if (CurrentBars[HourSeries] >= SMA1hPeriod - 1) Values[0][0] = sma1h[0];
            UpdateArea();
            if (SignalType == DornellSignal5m.SmaBreak)
            {
                if (CurrentBar >= SMAPeriod - 1) Values[1][0] = sma[0];
                if (CurrentBar < SMAPeriod) return;
            }
            else if (CurrentBar < MACDSlow + MACDSmooth + 1) return;

            CancelStaleEntry();
            int cross = Cross();
            if (Position.MarketPosition != MarketPosition.Flat)
            {
                if (ExitOnOppositeCross && cross == -tradeDir && !exitPending) ExitNow("SignalExit");
                return;
            }
            if (cross == 0 || entryPending || exitPending) return;
            if (cross > 0 ? !EnableLongs : !EnableShorts) return;
            string reason = !InEntryHours(Time[0]) ? "time" : AtrRejection() ?? AreaRejection(cross) ?? SlopeRejection(cross);
            string kind = SignalType == DornellSignal5m.SmaBreak ? "break " : "x ";
            if (reason != null)
            {
                if (ShowRejected && ChartControl != null)
                    Draw.Text(this, "MC_Rej_" + CurrentBar, false, (cross > 0 ? "long " : "short ") + kind + reason, 0,
                        cross > 0 ? Low[0] : High[0], cross > 0 ? -15 : 15, Brushes.Gray, new SimpleFont("Arial", 9),
                        System.Windows.TextAlignment.Center, Brushes.Transparent, Brushes.Transparent, 0);
                return;
            }
            SubmitEntry(cross);
        }

        // +1: long signal on this bar, -1: short signal, 0: none.
        // SmaBreak: the close went through the SMA; MacdCross: the MACD crossed zero.
        private int Cross()
        {
            if (SignalType == DornellSignal5m.SmaBreak)
            {
                if (Close[0] > sma[0] && Close[1] <= sma[1]) return 1;
                if (Close[0] < sma[0] && Close[1] >= sma[1]) return -1;
                return 0;
            }
            ISeries<double> s = CrossOf == DornellCrossOf.Histogram ? macd.Diff : macd.Default;
            if (s[0] > 0 && s[1] <= 0) return 1;
            if (s[0] < 0 && s[1] >= 0) return -1;
            return 0;
        }

        private bool InEntryHours(DateTime time)
        {
            if (EntryFrom == EntryTo) return true;
            int t = time.Hour * 100 + time.Minute;
            return EntryFrom < EntryTo ? t >= EntryFrom && t < EntryTo : t >= EntryFrom || t < EntryTo;
        }

        // ATR(ATRPeriod) of the chart bars on the signal bar must be within MinATR..MaxATR (0 = no limit).
        private string AtrRejection()
        {
            double a = atr[0];
            if (MinATR > 0 && a < MinATR) return string.Format("ATR {0:0.00}<{1:0.00}", a, MinATR);
            if (MaxATR > 0 && a > MaxATR) return string.Format("ATR {0:0.00}>{1:0.00}", a, MaxATR);
            return null;
        }

        // The MACD area since the histogram's last zero cross, % of ATR(AreaATRPeriod), with fade and deduct.
        private void UpdateArea()
        {
            double unit = areaAtr[0] / 100;     // 1 % of ATR, in points
            if (CurrentBar < MACDSlow + MACDSmooth || !(unit > 0) || double.IsInfinity(unit)) return;
            double h = macd.Diff[0] / unit;
            double size = Math.Abs(h);
            if (!(areaHist * h > 0)) { area = size; areaAge = 0; }   // crossed: starts again
            else
            {
                areaAge++;
                if (AreaHalfLife > 0) size *= Math.Pow(0.5, areaAge / AreaHalfLife);
                area += AreaDeduct && Math.Abs(h) < Math.Abs(areaHist) ? -size : size;
            }
            areaHist = h;
            areaReady = true;
        }

        // The area in the trade's direction must be at least MinArea and (MaxArea > 0) at most MaxArea.
        private string AreaRejection(int direction)
        {
            if (!AreaFilterOn) return null;
            if (!areaReady) return "area bars";
            double a = direction * areaHist > 0 ? area : -area;
            if (a < MinArea) return string.Format("area {0:0}<{1:0}", a, MinArea);
            if (MaxArea > 0 && a > MaxArea) return string.Format("area {0:0}>{1:0}", a, MaxArea);
            return null;
        }

        // The 1h SMA slope in the trade's direction, % of price per 1h bar, must be at least Min1hSlope.
        private string SlopeRejection(int direction)
        {
            if (!Min1hSlopeOn) return null;
            if (CurrentBars[HourSeries] < SMA1hPeriod - 1 + SlopeBars || !(sma1h[0] > 0)) return "1h SMA bars";
            double slope = direction * (sma1h[0] - sma1h[SlopeBars]) / SlopeBars / sma1h[0] * 100;
            return slope < Min1hSlope ? string.Format("1h slope {0:0.000}<{1:0.000}", slope, Min1hSlope) : null;
        }

        private void SubmitEntry(int direction)
        {
            if (CurrentBars[MinuteSeries] < 0 || !(atr[0] > 0)) return;
            ResetTrade();
            tradeNumber++;
            tradeDir = direction;
            tradeAtr = atr[0];
            signal = (direction > 0 ? "Long_" : "Short_") + tradeNumber;
            if (LimitATR > 0)
            {
                double price = Instrument.MasterInstrument.RoundToTickSize(Close[0] - direction * LimitATR * tradeAtr);
                entryOrder = direction > 0 ? EnterLongLimit(MinuteSeries, true, Contracts, price, signal)
                                           : EnterShortLimit(MinuteSeries, true, Contracts, price, signal);
                entryDeadline = CurrentBar + LimitBars;
            }
            else
                entryOrder = direction > 0 ? EnterLong(MinuteSeries, Contracts, signal) : EnterShort(MinuteSeries, Contracts, signal);
            entryPending = entryOrder != null;
        }

        // An unfilled limit entry is cancelled at the close of chart bar LimitBars after the signal.
        private void CancelStaleEntry()
        {
            if (!entryPending || entryOrder == null || entryOrder.OrderType != OrderType.Limit
                || Order.IsTerminalState(entryOrder.OrderState) || entryOrder.Filled > 0 || CurrentBar < entryDeadline) return;
            CancelOrder(entryOrder);
        }

        private string StopName { get { return "Stop_" + tradeNumber; } }
        private string TargetName { get { return "Target_" + tradeNumber; } }

        // Stop and target, sized to what is filled; submitting again under the same name changes them.
        private void SubmitExits(int quantity)
        {
            if (quantity <= 0 || exitPending) return;
            if (!double.IsNaN(stopPrice))
            {
                Order o = tradeDir > 0 ? ExitLongStopMarket(MinuteSeries, true, quantity, stopPrice, StopName, signal)
                                       : ExitShortStopMarket(MinuteSeries, true, quantity, stopPrice, StopName, signal);
                if (o != null) stopOrder = o;
            }
            if (!double.IsNaN(targetPrice))
            {
                Order o = tradeDir > 0 ? ExitLongLimit(MinuteSeries, true, quantity, targetPrice, TargetName, signal)
                                       : ExitShortLimit(MinuteSeries, true, quantity, targetPrice, TargetName, signal);
                if (o != null) targetOrder = o;
            }
        }

        // On each 1m close in a trade: the trailing stop follows the best price, only forward.
        private void TrailStop()
        {
            if (Position.MarketPosition == MarketPosition.Flat || exitPending || double.IsNaN(entryPrice)) return;
            int b = MinuteSeries;
            bestPrice = tradeDir > 0 ? Math.Max(bestPrice, Highs[b][0]) : Math.Min(bestPrice, Lows[b][0]);
            if (!(TrailATR > 0)) return;
            double s = Instrument.MasterInstrument.RoundToTickSize(bestPrice - tradeDir * TrailATR * tradeAtr);
            if (!double.IsNaN(stopPrice) && tradeDir * (s - stopPrice) <= 0) return;
            stopPrice = s;
            double savedTarget = targetPrice;
            targetPrice = double.NaN;             // only the stop changes
            SubmitExits(Position.Quantity);
            targetPrice = savedTarget;
        }

        private void ExitNow(string name)
        {
            exitPending = true;
            if (stopOrder != null && !Order.IsTerminalState(stopOrder.OrderState)) CancelOrder(stopOrder);
            if (targetOrder != null && !Order.IsTerminalState(targetOrder.OrderState)) CancelOrder(targetOrder);
            if (Position.MarketPosition == MarketPosition.Long) ExitLong(MinuteSeries, Position.Quantity, name, signal);
            else ExitShort(MinuteSeries, Position.Quantity, name, signal);
        }

        private void ResetTrade()
        {
            entryPending = exitPending = false;
            entryOrder = stopOrder = targetOrder = null;
            tradeAtr = entryPrice = bestPrice = stopPrice = targetPrice = double.NaN;
        }

        protected override void OnExecutionUpdate(Execution execution, string executionId, double price,
            int quantity, MarketPosition marketPosition, string orderId, DateTime time)
        {
            if (execution == null || execution.Order == null || execution.Order.Name != signal) return;
            if (double.IsNaN(entryPrice))
            {
                entryPrice = bestPrice = price;
                if (StopATR > 0) stopPrice = Instrument.MasterInstrument.RoundToTickSize(entryPrice - tradeDir * StopATR * tradeAtr);
                if (TargetATR > 0) targetPrice = Instrument.MasterInstrument.RoundToTickSize(entryPrice + tradeDir * TargetATR * tradeAtr);
            }
            SubmitExits(execution.Order.Filled);
        }

        protected override void OnOrderUpdate(Order order, double limitPrice, double stopPrice, int quantity,
            int filled, double averageFillPrice, OrderState orderState, DateTime time, ErrorCode error, string comment)
        {
            if (order == null) return;
            if (order.Name == signal && Order.IsTerminalState(orderState)) entryPending = false;
            if (order.Name == StopName) stopOrder = Order.IsTerminalState(orderState) ? null : order;
            if (order.Name == TargetName) targetOrder = Order.IsTerminalState(orderState) ? null : order;
            if (order.Name == "SignalExit" && (orderState == OrderState.Cancelled || orderState == OrderState.Rejected)) exitPending = false;
        }

        protected override void OnPositionUpdate(Position position, double averagePrice, int quantity, MarketPosition marketPosition)
        {
            if (marketPosition != MarketPosition.Flat) return;
            if (stopOrder != null && !Order.IsTerminalState(stopOrder.OrderState)) CancelOrder(stopOrder);
            if (targetOrder != null && !Order.IsTerminalState(targetOrder.OrderState)) CancelOrder(targetOrder);
            ResetTrade();
        }

        #region Properties
        [NinjaScriptProperty]
        [Display(Name = "Entry signal", Description = "SmaBreak: the bar closes through the chart SMA (long: above it after closing at or below it). MacdCross: the MACD crosses zero.", GroupName = "01 - Signal", Order = 0)]
        public DornellSignal5m SignalType { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "SMA break: SMA length (chart bars)", GroupName = "01 - Signal", Order = 1)]
        public int SMAPeriod { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "MACD fast (MACD cross and area filter)", GroupName = "01 - Signal", Order = 2)]
        public int MACDFast { get; set; }

        [NinjaScriptProperty]
        [Range(2, 1000)]
        [Display(Name = "MACD slow (MACD cross and area filter)", GroupName = "01 - Signal", Order = 3)]
        public int MACDSlow { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "MACD smooth (MACD cross and area filter)", GroupName = "01 - Signal", Order = 4)]
        public int MACDSmooth { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "MACD cross: entry when this crosses zero", Description = "Histogram: MACD minus its signal line (the usual 'MACD cross'). MacdLine: the MACD line itself.", GroupName = "01 - Signal", Order = 5)]
        public DornellCrossOf CrossOf { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "Contracts", GroupName = "02 - Entries", Order = 0)]
        public int Contracts { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Take long trades", GroupName = "02 - Entries", Order = 1)]
        public bool EnableLongs { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Take short trades", GroupName = "02 - Entries", Order = 2)]
        public bool EnableShorts { get; set; }

        [NinjaScriptProperty]
        [Range(0, 2400)]
        [Display(Name = "Entry hours: from (HHMM, chart time; from = to = always)", GroupName = "02 - Entries", Order = 3)]
        public int EntryFrom { get; set; }

        [NinjaScriptProperty]
        [Range(0, 2400)]
        [Display(Name = "Entry hours: to (HHMM, not included)", GroupName = "02 - Entries", Order = 4)]
        public int EntryTo { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "ATR length (chart bars)", Description = "ATR of the chart bars for the limit entry and the exits, taken on the signal bar and fixed for the trade.", GroupName = "02 - Entries", Order = 5)]
        public int ATRPeriod { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 20.0)]
        [Display(Name = "ATR limit entry: x ATR from the signal close (0 = at market)", Description = "Long: a limit order this many ATR below the close of the signal bar; short: above.", GroupName = "02 - Entries", Order = 6)]
        public double LimitATR { get; set; }

        [NinjaScriptProperty]
        [Range(1, 100)]
        [Display(Name = "ATR limit entry: valid (chart bars)", GroupName = "02 - Entries", Order = 7)]
        public int LimitBars { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 1000.0)]
        [Display(Name = "ATR filter: min ATR (points, 0 = off)", Description = "No entry when ATR (the ATR length in 02 - Entries) of the chart bars on the signal bar is below this.", GroupName = "02 - Entries", Order = 8)]
        public double MinATR { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 1000.0)]
        [Display(Name = "ATR filter: max ATR (points, 0 = off)", Description = "No entry when ATR of the chart bars on the signal bar is above this.", GroupName = "02 - Entries", Order = 9)]
        public double MaxATR { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "MACD area filter: on", Description = "Area of the MACD histogram since its last zero cross (MACD settings in 01 - Signal), in % of ATR, signed in the trade's direction, as in DornellMomentumStrategy.", GroupName = "03 - MACD area filter", Order = 0)]
        public bool AreaFilterOn { get; set; }

        [NinjaScriptProperty]
        [Range(-10000.0, 10000.0)]
        [Display(Name = "Min area (% of ATR; negative allows the histogram on the other side)", GroupName = "03 - MACD area filter", Order = 1)]
        public double MinArea { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 10000.0)]
        [Display(Name = "Max area (% of ATR, 0 = off)", GroupName = "03 - MACD area filter", Order = 2)]
        public double MaxArea { get; set; }

        [NinjaScriptProperty]
        [Range(1, 100000)]
        [Display(Name = "Area ATR length (chart bars)", Description = "The area's unit. 2760 = two trading weeks of 5m bars (920 on 15m in DornellMomentumStrategy).", GroupName = "03 - MACD area filter", Order = 3)]
        public int AreaATRPeriod { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 1000.0)]
        [Display(Name = "Area fade half-life (chart bars, 0 = off)", GroupName = "03 - MACD area filter", Order = 4)]
        public double AreaHalfLife { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Area deduct: subtract bars whose histogram shrank", GroupName = "03 - MACD area filter", Order = 5)]
        public bool AreaDeduct { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "1h SMA slope filter: on", GroupName = "04 - 1h SMA slope filter", Order = 0)]
        public bool Min1hSlopeOn { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "1h SMA: length (1h bars)", GroupName = "04 - 1h SMA slope filter", Order = 1)]
        public int SMA1hPeriod { get; set; }

        [NinjaScriptProperty]
        [Range(1, 250)]
        [Display(Name = "Slope over (1h bars)", GroupName = "04 - 1h SMA slope filter", Order = 2)]
        public int SlopeBars { get; set; }

        [NinjaScriptProperty]
        [Range(-100.0, 100.0)]
        [Display(Name = "Minimum slope (% of price per 1h bar, in the trade's direction)", Description = "Slope = (1h SMA now - n bars before) / n / SMA x 100. 0 = the 1h SMA must not fall (long); 0.01 = rise at least 0.7 points per hour at 7000; a negative value allows a slightly falling SMA.", GroupName = "04 - 1h SMA slope filter", Order = 3)]
        public double Min1hSlope { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Stop: x ATR from the entry (0 = off)", GroupName = "05 - Exits", Order = 0)]
        public double StopATR { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Target: x ATR from the entry (0 = off)", GroupName = "05 - Exits", Order = 1)]
        public double TargetATR { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Trailing stop: x ATR behind the best price (0 = off)", Description = "Follows the best 1m high (long) / low (short) since entry; only moves in the trade's favour.", GroupName = "05 - Exits", Order = 2)]
        public double TrailATR { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Exit when the signal reverses", Description = "SmaBreak: the bar closes back through the SMA. MacdCross: the MACD crosses zero against the trade.", GroupName = "05 - Exits", Order = 3)]
        public bool ExitOnOppositeCross { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show rejected entries", GroupName = "06 - Chart display", Order = 0)]
        public bool ShowRejected { get; set; }
        #endregion
    }
}
