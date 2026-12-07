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
    // Shared research export (CSV files per run).
    public abstract partial class Dornell_Base
    {
        protected Dictionary<string, StreamWriter> researchWriters;
        protected string researchRun;
        protected long researchRegimeId, researchTradeId;
        protected int researchRegimeState = int.MinValue, researchNetQuantity;
        protected DateTime researchStart, researchLast, researchSession;
        protected double researchStartPrice, researchLastPrice;
        protected double researchHigh, researchLow;
        protected int researchEntries;
        protected RSI researchRSI;
        // Filled by Dornell_Momentum; empty columns in MarketData for Dornell_Trend.
        protected double[] researchPPO = new double[9];
        protected DateTime researchPPOTime = DateTime.MinValue;

        protected void ResearchSafe(Action action)
        {
            try { action(); }
            catch (Exception ex) { Print(Name + ": research export stopped: " + ex.Message); ResearchClose(); }
        }

        protected string ResearchCell(object value)
        {
            if (value == null) return "";
            if (value is double && (double.IsNaN((double)value) || double.IsInfinity((double)value))) return "";
            string text = value is DateTime ? ((DateTime)value).ToString("yyyy-MM-dd HH:mm:ss.fff", CultureInfo.InvariantCulture)
                : Convert.ToString(value, CultureInfo.InvariantCulture);
            return "\"" + text.Replace("\"", "\"\"") + "\"";
        }

        protected void ResearchWrite(string file, params object[] values)
        {
            if (researchWriters == null) return;
            var line = new StringBuilder(ResearchCell(researchRun));
            foreach (object value in values) line.Append(',').Append(ResearchCell(value));
            researchWriters[file].WriteLine(line.ToString());
        }

        protected void ResearchFile(string folder, string name, string header)
        {
            var writer = new StreamWriter(Path.Combine(folder, name + ".csv"), false, new UTF8Encoding(false), 65536);
            researchWriters.Add(name, writer);
            writer.WriteLine("run_id," + header);
        }

        protected void ResearchOpen()
        {
            if (!EnableResearchMode) return;
            ResearchSafe(() => {
                researchRun = Guid.NewGuid().ToString("N");
                string folder = Path.Combine(string.IsNullOrWhiteSpace(ResearchExportDirectory) ? Path.Combine(NinjaTrader.Core.Globals.UserDataDir, "Research") : ResearchExportDirectory, DateTime.UtcNow.ToString("yyyyMMdd_HHmmss") + "_" + researchRun);
                Directory.CreateDirectory(folder);
                researchWriters = new Dictionary<string, StreamWriter>();
                researchRegimeId = researchTradeId = 0; researchNetQuantity = 0; researchRegimeState = int.MinValue;
                researchPPOTime = DateTime.MinValue;
                for (int i = 0; i < researchPPO.Length; i++) researchPPO[i] = double.NaN;
                ResearchOpenExtra();
                researchRSI = RSI(Closes[0], RSIEntryPeriod, 1);
                researchEventSequence = 0;
                ResearchFile(folder, "MinuteData", "event_seq,time_platform,time_swedish,regime_id,regime,open,high,low,close,volume,trade_id,net_quantity,average_entry_price,unrealized_points,unrealized_currency,internal_stop_price,best_close,entry_pending,exit_pending,active_signal");
                ResearchFile(folder, "RiskRequests", "event_seq,time_platform,time_swedish,trade_id_hint,signal,reason,calculation_mode,value,aux_value,net_quantity,average_entry_price,previous_internal_stop,best_close,atr5");
                ResearchFile(folder, "OrderUpdates", "event_seq,time_platform,time_swedish,trade_id_hint,order_id,order_name,from_entry_signal,action,order_type,state,quantity,filled,average_fill_price,limit_price,stop_price,error,comment");
                ResearchFile(folder, "Parameters", "parameter,value");
                ResearchFile(folder, "MarketData", "time_platform,time_swedish,regime_id,regime,session_active,trend_ready,age_minutes,open,high,low,close,volume,ma5,ma15,ma60,ma240,ma_daily,ma3,slope5_avg,slope5_latest,slope15,rising5,falling5,alignment,atr5,atr15,rsi5,ppo_time,ppo15,signal15,hist15,ppo30,signal30,hist30,ppo60,signal60,hist60");
                ResearchFile(folder, "Regimes", "regime_id,regime,start_platform,end_platform,start_swedish,end_swedish,duration_minutes,start_price,end_price,observed_high,observed_low,entry_count,end_reason,completed");
                ResearchFile(folder, "Signals", "time_platform,time_swedish,regime_id,regime,timeframe,direction,price,previous_hist,current_hist,min_hist,strength_ok,maturity,maturity_ok,improving,worsening,confirmation_ok,trend_ok,atr_ok,time_ok,rsi_ok,flat_ok,risk_ready,enabled,ready,eligible");
                ResearchFile(folder, "SignalDecisions", "time_platform,timeframe,direction,submitted");
                ResearchFile(folder, "Trades", "trade_id,time_platform,time_swedish,regime_id,regime,regime_age_minutes,execution_id,order_id,order_name,from_entry_signal,action,price,quantity,net_quantity_after,market_position,event_seq");
                foreach (PropertyInfo prop in GetType().GetProperties())
                    if (Attribute.IsDefined(prop, typeof(NinjaScriptPropertyAttribute))) ResearchWrite("Parameters", prop.Name, prop.GetValue(this, null));
                ResearchWrite("Parameters", "Instrument", Instrument.FullName);
                ResearchWrite("Parameters", "PlatformTimeZone", platformEntryZone.Id);
                ResearchWrite("Parameters", "PointValue", Instrument.MasterInstrument.PointValue);
                ResearchWrite("Parameters", "TickSize", TickSize);
                Print(Name + ": research output " + folder);
            });
        }

        protected bool ResearchTrendReady()
        {
            return AllMAsReady() && !double.IsNaN(slope5m) && !double.IsNaN(latestSlope5m)
                && (!EnableTrendSlope15m || !double.IsNaN(slope15m));
        }

        protected void ResearchEndRegime(DateTime end, string reason, bool completed)
        {
            if (researchRegimeState == int.MinValue) return;
            ResearchWrite("Regimes", researchRegimeId, researchRegimeState, researchStart, end,
                TrendSwedishTime(researchStart), TrendSwedishTime(end), (end - researchStart).TotalMinutes,
                researchStartPrice, researchLastPrice, researchHigh, researchLow, researchEntries, reason, completed);
            researchRegimeState = int.MinValue;
        }

        protected void ResearchRegime(int b)
        {
            DateTime stamp = Times[b][0];
            if (researchRegimeState != int.MinValue && stamp < researchLast) return;
            if (!trendSessionActive || (researchRegimeState != int.MinValue && researchSession != trendSessionOpen))
            {
                if (researchRegimeState != int.MinValue)
                {
                    DateTime boundary = TimeZoneInfo.ConvertTime(DateTime.SpecifyKind(researchSession.AddHours(23), DateTimeKind.Unspecified), sessionZone, platformEntryZone);
                    ResearchEndRegime(boundary < stamp ? boundary : stamp, "session_reset", true);
                }
                if (!trendSessionActive) return;
            }
            if (!AllMAsReady()) return;
            double price = Closes[b][0];
            if (researchRegimeState != marketRegime)
            {
                string reason = "regime_transition";
                if (researchRegimeState != int.MinValue && researchRegimeState != 0)
                {
                    int d = researchRegimeState;
                    var reasons = new List<string>();
                    if (CurrentAlignment() != d) reasons.Add("alignment");
                    if (d * latestSlope5m < -TrendMaxOpposingSlope5m) reasons.Add("latest_slope");
                    if (EnableTrendSlope15m && d * slope15m < 0) reasons.Add("slope15");
                    if ((d > 0 ? falling5m : rising5m) >= TrendOpposingBars5m) reasons.Add("opposing_bars");
                    if (reasons.Count > 0) reason = string.Join(";", reasons);
                }
                ResearchEndRegime(stamp, reason, true);
                researchRegimeId++; researchRegimeState = marketRegime; researchStart = stamp;
                researchSession = trendSessionOpen; researchStartPrice = researchHigh = researchLow = price; researchEntries = 0;
            }
            researchLast = stamp; researchLastPrice = price;
            // Observed closes only: exact intrabar excursions can be reconstructed from exported OHLC.
            researchHigh = Math.Max(researchHigh, price); researchLow = Math.Min(researchLow, price);
        }

        protected object ResearchAge(DateTime stamp)
        {
            return researchRegimeState == int.MinValue ? null : (object)(stamp - researchStart).TotalMinutes;
        }
        protected object ResearchId() { return researchRegimeState == int.MinValue ? null : (object)researchRegimeId; }

        protected void ResearchBar(int b)
        {
            if (b == 5) { ResearchMinute(); return; }
            if (b != 0) return;
            DateTime stamp = Times[0][0];
            var row = new List<object> { stamp, TrendSwedishTime(stamp), ResearchId(), marketRegime, trendSessionActive, ResearchTrendReady(), ResearchAge(stamp),
                Opens[0][0], Highs[0][0], Lows[0][0], Closes[0][0], Volumes[0][0] };
            for (int i = 0; i < 6; i++) row.Add(ready[i] ? latest[i] : double.NaN);
            row.AddRange(new object[] { slope5m, latestSlope5m, slope15m, rising5m, falling5m, AllMAsReady() ? (object)CurrentAlignment() : null,
                CurrentBars[0] >= ATRPeriod - 1 ? atr[0] : double.NaN,
                researchATRCache, CurrentBars[0] >= RSIEntryPeriod ? researchRSI[0] : double.NaN,
                researchPPOTime == DateTime.MinValue ? null : (object)researchPPOTime });
            foreach (double value in researchPPO) row.Add(value);
            ResearchWrite("MarketData", row.ToArray());
        }
        protected double researchATRCache = double.NaN;
        protected void ResearchFill(Execution execution, string executionId, double price, int quantity, MarketPosition position, string orderId, DateTime time)
        {
            OrderAction action = execution.Order.OrderAction;
            int delta = (action == OrderAction.Buy || action == OrderAction.BuyToCover) ? quantity : -quantity;
            if (researchNetQuantity == 0) { researchTradeId++; if (researchRegimeState != int.MinValue) researchEntries++; }
            researchNetQuantity += delta;
            ResearchWrite("Trades", researchTradeId, time, TrendSwedishTime(time), ResearchId(), marketRegime, ResearchAge(time), executionId, orderId,
                execution.Order.Name, execution.Order.FromEntrySignal, action, price, quantity, researchNetQuantity, position, ++researchEventSequence);
        }

        // Research only: sequence numbers preserve callback ordering across files.
        protected long researchEventSequence;

        protected void ResearchMinute()
        {
            DateTime stamp = Times[5][0];
            int net = researchNetQuantity;
            double avg = net == 0 ? double.NaN : Position.AveragePrice;
            double points = net == 0 ? double.NaN : Math.Sign(net) * (Closes[5][0] - avg);
            ResearchWrite("MinuteData", ++researchEventSequence, stamp, TrendSwedishTime(stamp), ResearchId(), marketRegime,
                Opens[5][0], Highs[5][0], Lows[5][0], Closes[5][0], Volumes[5][0],
                net == 0 ? null : (object)researchTradeId, net, avg, points,
                points * Math.Abs(net) * Instrument.MasterInstrument.PointValue,
                net == 0 ? double.NaN : stopPrice, net == 0 ? double.NaN : bestClose,
                entryPending, exitPending, net == 0 ? null : activeSignal);
        }

        protected void ResearchRiskRequest(string reason, string mode, double value, object auxiliary)
        {
            DateTime stamp = Times[BarsInProgress][0];
            ResearchWrite("RiskRequests", ++researchEventSequence, stamp, TrendSwedishTime(stamp),
                researchNetQuantity == 0 ? researchTradeId + 1 : researchTradeId, activeSignal, reason, mode, value, auxiliary,
                researchNetQuantity, researchNetQuantity == 0 ? double.NaN : Position.AveragePrice,
                stopPrice, bestClose, CurrentBars[0] >= ATRPeriod - 1 ? atr[0] : double.NaN);
        }

        protected void ResearchOrder(Order order, double limit, double stop, int quantity, int filled,
            double averageFill, OrderState state, DateTime time, ErrorCode error, string comment)
        {
            // ID is a hint: callbacks can precede the corresponding execution callback.
            // Join authoritative execution rows using order_id and event sequence.
            bool entry = order.OrderAction == OrderAction.Buy || order.OrderAction == OrderAction.SellShort;
            long hint = researchNetQuantity == 0 && entry && state != OrderState.Cancelled && state != OrderState.Rejected
                ? researchTradeId + 1 : researchTradeId;
            ResearchWrite("OrderUpdates", ++researchEventSequence, time, TrendSwedishTime(time), hint,
                order.OrderId, order.Name, order.FromEntrySignal, order.OrderAction, order.OrderType, state,
                quantity, filled, averageFill, limit, stop, error, comment);
        }

        protected void ResearchClose()
        {
            if (researchWriters == null) return;
            try { ResearchEndRegime(researchLast, "end_of_observation", false); } catch { }
            foreach (StreamWriter writer in researchWriters.Values) { try { writer.Dispose(); } catch { } }
            researchWriters = null;
        }

        [NinjaScriptProperty]
        [Display(Name = "Enable research data export", GroupName = "24 - Research and data export", Order = 0)]
        public bool EnableResearchMode { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Research export directory", GroupName = "24 - Research and data export", Order = 1)]
        public string ResearchExportDirectory { get; set; }
    }
}
