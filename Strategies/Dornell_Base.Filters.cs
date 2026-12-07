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
    // Shared entry filters: no-trade windows (Swedish time) and the RSI filter.
    public abstract partial class Dornell_Base
    {
        // Entry-only restriction. No effect on protective orders or trailing stops.
        protected bool PassEntryTime()
        {
            string reason;
            return CheckEntryTime(out reason);
        }

        // Accept Swedish clock times in either HH:mm or HHmm notation.
        protected bool TryParseEntryClock(string value, out TimeSpan result)
        {
            result = TimeSpan.Zero;
            if (string.IsNullOrWhiteSpace(value)) return false;
            value = value.Trim();
            if (value.Length == 4 && value.IndexOf(':') < 0)
                value = value.Insert(2, ":");
            return TimeSpan.TryParseExact(value, @"hh\:mm", System.Globalization.CultureInfo.InvariantCulture, out result)
                && result >= TimeSpan.Zero && result < TimeSpan.FromDays(1);
        }

        protected bool CheckEntryTime(out string reason)
        {
            reason = "";
            bool windows = EnableNoTradeWindow1 || EnableNoTradeWindow2;
            if (!windows && !EnableSessionFlatten) return true;
            DateTime stamp = DateTime.SpecifyKind(Times[BarsInProgress][0], DateTimeKind.Unspecified);
            if (platformEntryZone.IsInvalidTime(stamp))
            { reason = "Invalid platform timestamp"; return false; }
            // No new entries in the window where open positions are flattened.
            if (EnableSessionFlatten)
            {
                double left = MinutesToSessionHalt(stamp);
                if (left <= SessionFlattenMinutes)
                { reason = string.Format("Session close in {0:0} min (no entries in last {1})", Math.Max(0, left), SessionFlattenMinutes); return false; }
                if (!windows) { reason = string.Format("Session close in {0:0} min", left); return true; }
            }
            DateTime swedish = TimeZoneInfo.ConvertTime(stamp, platformEntryZone, swedishEntryZone);
            TimeSpan now = swedish.TimeOfDay;
            reason = "Swedish time " + swedish.ToString("HH:mm");
            for (int i = 1; i <= 2; i++)
            {
                if (!(i == 1 ? EnableNoTradeWindow1 : EnableNoTradeWindow2)) continue;
                TimeSpan start, end;
                if (!TryParseEntryClock(i == 1 ? NoTradeStart1 : NoTradeStart2, out start)
                    || !TryParseEntryClock(i == 1 ? NoTradeEnd1 : NoTradeEnd2, out end)
                    || start == end)
                { reason += " - invalid window " + i + " (use distinct HH:mm or HHmm values)"; return false; }
                bool blocked = start < end ? now >= start && now < end : now >= start || now < end;
                if (blocked) { reason += " - blocked by window " + i; return false; }
            }
            return true;
        }

        protected void AddEntryTimeDiagnostic(List<DiagLine> lines)
        {
            if (!EnableNoTradeWindow1 && !EnableNoTradeWindow2 && !EnableSessionFlatten) return;
            string reason;
            bool pass = CheckEntryTime(out reason);
            AddDiagLine(lines, reason, pass);
        }

        [NinjaScriptProperty]
        [Display(Name = "Enable no-trade window 1", GroupName = "01 - Trading hours (Swedish time)", Order = 0)]
        public bool EnableNoTradeWindow1 { get; set; }
        [NinjaScriptProperty]
        [Display(Name = "Window 1 start (HH:mm or HHmm)", GroupName = "01 - Trading hours (Swedish time)", Order = 1)]
        public string NoTradeStart1 { get; set; }
        [NinjaScriptProperty]
        [Display(Name = "Window 1 end (HH:mm or HHmm)", GroupName = "01 - Trading hours (Swedish time)", Order = 2)]
        public string NoTradeEnd1 { get; set; }
        [NinjaScriptProperty]
        [Display(Name = "Enable no-trade window 2", GroupName = "01 - Trading hours (Swedish time)", Order = 3)]
        public bool EnableNoTradeWindow2 { get; set; }
        [NinjaScriptProperty]
        [Display(Name = "Window 2 start (HH:mm or HHmm)", GroupName = "01 - Trading hours (Swedish time)", Order = 4)]
        public string NoTradeStart2 { get; set; }
        [NinjaScriptProperty]
        [Display(Name = "Window 2 end (HH:mm or HHmm)", GroupName = "01 - Trading hours (Swedish time)", Order = 5)]
        public string NoTradeEnd2 { get; set; }

        protected bool PassEntryRSI(int direction)
        {
            if (!EnableRSIEntryFilter) return true;
            double min = direction > 0 ? LongRSIMin : ShortRSIMin;
            double max = direction > 0 ? LongRSIMax : ShortRSIMax;
            return min <= max && !double.IsNaN(cachedEntryRSI) && !double.IsInfinity(cachedEntryRSI)
                && cachedEntryRSI >= min && cachedEntryRSI <= max;
        }

        protected void AddEntryRSIDiagnostic(List<DiagLine> lines, int direction)
        {
            if (!EnableRSIEntryFilter) return;
            double min = direction > 0 ? LongRSIMin : ShortRSIMin;
            double max = direction > 0 ? LongRSIMax : ShortRSIMax;
            string reason = min > max ? "RSI: invalid range (min > max)" :
                double.IsNaN(cachedEntryRSI) || double.IsInfinity(cachedEntryRSI) ? "RSI: insufficient history / invalid data" :
                string.Format("5m RSI: {0:0.00} (allowed {1:0.00} - {2:0.00})", cachedEntryRSI, min, max);
            AddDiagLine(lines, reason, PassEntryRSI(direction));
        }

        [NinjaScriptProperty]
        [Display(Name = "Enable RSI entry filter", GroupName = "13 - Shared RSI filter", Order = 0)]
        public bool EnableRSIEntryFilter { get; set; }

        [NinjaScriptProperty]
        [Range(2, 500)]
        [Display(Name = "RSI period (5m)", GroupName = "13 - Shared RSI filter", Order = 1)]
        public int RSIEntryPeriod { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Long minimum RSI", GroupName = "13 - Shared RSI filter", Order = 2)]
        public double LongRSIMin { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Long maximum RSI", GroupName = "13 - Shared RSI filter", Order = 3)]
        public double LongRSIMax { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Short minimum RSI", GroupName = "13 - Shared RSI filter", Order = 4)]
        public double ShortRSIMin { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Short maximum RSI", GroupName = "13 - Shared RSI filter", Order = 5)]
        public double ShortRSIMax { get; set; }
    }
}
