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
    // Shared trend logic: session clock, MA slopes, alignment and the market regime.
    public abstract partial class Dornell_Base
    {
        // Independent sideways definition; does not change trend strategy state.
        protected bool IsSlopeSideways()
        {
            return trendSessionActive && !double.IsNaN(slope5m) && !double.IsInfinity(slope5m)
                && SidewaysMinSlope <= SidewaysMaxSlope
                && slope5m >= SidewaysMinSlope && slope5m <= SidewaysMaxSlope;
        }

        protected bool TrendStartQualified(int direction, int order)
        {
            return order == direction && direction * slope5m > TrendMinSlope5m
                && direction * latestSlope5m >= -TrendMaxOpposingSlope5m
                && (!EnableTrendSlope15m || direction * slope15m > 0);
        }

        protected bool TrendEndQualified(int direction, int order)
        {
            return order != direction || direction * latestSlope5m < -TrendMaxOpposingSlope5m
                || (EnableTrendSlope15m && direction * slope15m < 0)
                || (direction > 0 ? falling5m : rising5m) >= TrendOpposingBars5m;
        }

        // Trend state and slope samples must belong to the same Swedish trading session.
        // NinjaTrader minute bars are end-stamped: the first complete bar after 23:00
        // has a timestamp strictly later than 23:00.
        protected DateTime TrendSwedishTime(DateTime time)
        {
            return TimeZoneInfo.ConvertTime(DateTime.SpecifyKind(time, DateTimeKind.Unspecified),
                platformEntryZone, swedishEntryZone);
        }

        protected void ResetTrendSession()
        {
            marketRegime = 0;
            slope5m = latestSlope5m = slope15m = double.NaN;
            rising5m = falling5m = 0;
            lastCounted5m = -1;
        }

        protected void UpdateTrendSession(int b)
        {
            DateTime stamp = DateTime.SpecifyKind(Times[b][0], DateTimeKind.Unspecified);
            if (platformEntryZone.IsInvalidTime(stamp))
            {
                trendSessionActive = false;
                ResetTrendSession();
                return;
            }
            DateTime now = SessionTime(stamp);
            DateTime open = now.Date.AddHours(sessionOpenHour);
            if (now < open) open = open.AddDays(-1);
            // The hour before the open is the daily halt.
            bool active = now.Hour != sessionOpenHour - 1 && now > open;
            if (open != trendSessionOpen || !active)
                ResetTrendSession();
            trendSessionOpen = open;
            trendSessionActive = active;
        }

        protected bool TrendWindowReady(int b, int barsAgo)
        {
            if (!trendSessionActive || CurrentBars[b] < barsAgo) return false;
            DateTime oldest = SessionTime(Times[b][barsAgo]);
            DateTime newest = SessionTime(Times[b][0]);
            return oldest > trendSessionOpen && newest < trendSessionOpen.AddHours(23);
        }

        // Platform time in the session clock (Chicago or Swedish, see UseCmeSessionClock).
        protected DateTime SessionTime(DateTime time)
        {
            return TimeZoneInfo.ConvertTime(DateTime.SpecifyKind(time, DateTimeKind.Unspecified),
                platformEntryZone, sessionZone);
        }

        // Minutes from a platform timestamp to the end of its session (the daily halt).
        // Zero or negative at/after the halt.
        protected double MinutesToSessionHalt(DateTime time)
        {
            DateTime now = SessionTime(time);
            DateTime open = now.Date.AddHours(sessionOpenHour);
            if (now < open) open = open.AddDays(-1);
            return (open.AddHours(23) - now).TotalMinutes;
        }

        protected void UpdateMarketRegime()
        {
            if (!trendSessionActive) { marketRegime = 0; return; }
            if (!AllMAsReady() || double.IsNaN(slope5m) || double.IsInfinity(slope5m)
                || double.IsNaN(latestSlope5m) || double.IsInfinity(latestSlope5m)
                || (EnableTrendSlope15m && (double.IsNaN(slope15m) || double.IsInfinity(slope15m)))) return;
            int order = CurrentAlignment();
            // A newly qualified opposite trend has priority over termination.
            if (marketRegime != 1 && TrendStartQualified(1, order) && !TrendEndQualified(1, order))
                marketRegime = 1;
            else if (marketRegime != -1 && TrendStartQualified(-1, order) && !TrendEndQualified(-1, order))
                marketRegime = -1;
            else if (marketRegime != 0 && TrendEndQualified(marketRegime, order))
                marketRegime = 0;
        }

        protected void AddRegimeDiagnostics(List<DiagLine> lines, int expected)
        {
            AddDiagLine(lines, "Regime: " + (marketRegime > 0 ? "Uptrend" : marketRegime < 0 ? "Downtrend" : "Sideways"), marketRegime == expected);
            lines.Add(new DiagLine { Text = string.Format("5m average slope: {0:+0.000;-0.000;0.000} (start min {1:0.000})", slope5m, TrendMinSlope5m), Informational = true });
            lines.Add(new DiagLine { Text = string.Format("5m latest slope: {0:+0.000;-0.000;0.000} (max opposing {1:0.000})", latestSlope5m, TrendMaxOpposingSlope5m), Informational = true });
            lines.Add(new DiagLine { Text = EnableTrendSlope15m ? string.Format("15m slope ({0} bars): {1:+0.000;-0.000;0.000}", TrendSlope15mLookback, slope15m) : "15m slope filter disabled", Informational = true });
            lines.Add(new DiagLine { Text = string.Format("5m rising/falling streak: {0}/{1} (end at {2})", rising5m, falling5m, TrendOpposingBars5m), Informational = true });
            lines.Add(new DiagLine { Text = "MA order: " + (CurrentAlignment() > 0 ? "Bullish" : CurrentAlignment() < 0 ? "Bearish" : "Mixed"), Informational = true });
        }

        protected bool AllMAsReady()
        {
            for (int i=0;i<5;i++) if (!ready[i]) return false;
            return true;
        }

        protected int CurrentAlignment()
        {
            bool up = true, down = true, anyPair = false;
            CheckAlignment(AlignMA1MA2, 0, 1, ref up, ref down, ref anyPair);
            CheckAlignment(AlignMA1MA3, 0, 2, ref up, ref down, ref anyPair);
            CheckAlignment(AlignMA1MA4, 0, 3, ref up, ref down, ref anyPair);
            CheckAlignment(AlignMA1MA5, 0, 4, ref up, ref down, ref anyPair);
            CheckAlignment(AlignMA2MA3, 1, 2, ref up, ref down, ref anyPair);
            CheckAlignment(AlignMA2MA4, 1, 3, ref up, ref down, ref anyPair);
            CheckAlignment(AlignMA2MA5, 1, 4, ref up, ref down, ref anyPair);
            CheckAlignment(AlignMA3MA4, 2, 3, ref up, ref down, ref anyPair);
            CheckAlignment(AlignMA3MA5, 2, 4, ref up, ref down, ref anyPair);
            CheckAlignment(AlignMA4MA5, 3, 4, ref up, ref down, ref anyPair);
            CheckAlignment(AlignMA6MA1, 5, 0, ref up, ref down, ref anyPair);
            CheckAlignment(AlignMA6MA2, 5, 1, ref up, ref down, ref anyPair);
            CheckAlignment(AlignMA6MA3, 5, 2, ref up, ref down, ref anyPair);
            CheckAlignment(AlignMA6MA4, 5, 3, ref up, ref down, ref anyPair);
            CheckAlignment(AlignMA6MA5, 5, 4, ref up, ref down, ref anyPair);
            // Require at least one enabled comparison to define a direction.
            up &= anyPair;
            down &= anyPair;
            return up ? 1 : down ? -1 : 0;
        }

        protected void CheckAlignment(bool enabled, int faster, int slower, ref bool up, ref bool down, ref bool anyPair)
        {
            if (!enabled) return;
            anyPair = true;
            if (!ready[faster] || !ready[slower]) { up = down = false; return; }
            up &= latest[faster] > latest[slower];
            down &= latest[faster] < latest[slower];
        }

        [NinjaScriptProperty]
        [Display(Name = "5m vs 15m", GroupName = "04 - Trend MA alignment", Order = 0)]
        public bool AlignMA1MA2 { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "5m vs 1h", GroupName = "04 - Trend MA alignment", Order = 1)]
        public bool AlignMA1MA3 { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "5m vs 4h", GroupName = "04 - Trend MA alignment", Order = 2)]
        public bool AlignMA1MA4 { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "5m vs Daily", GroupName = "04 - Trend MA alignment", Order = 3)]
        public bool AlignMA1MA5 { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "15m vs 1h", GroupName = "04 - Trend MA alignment", Order = 4)]
        public bool AlignMA2MA3 { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "15m vs 4h", GroupName = "04 - Trend MA alignment", Order = 5)]
        public bool AlignMA2MA4 { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "15m vs Daily", GroupName = "04 - Trend MA alignment", Order = 6)]
        public bool AlignMA2MA5 { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "1h vs 4h", GroupName = "04 - Trend MA alignment", Order = 7)]
        public bool AlignMA3MA4 { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "1h vs Daily", GroupName = "04 - Trend MA alignment", Order = 8)]
        public bool AlignMA3MA5 { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "4h vs Daily", GroupName = "04 - Trend MA alignment", Order = 9)]
        public bool AlignMA4MA5 { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "3m vs 5m", GroupName = "04 - Trend MA alignment", Order = 10)]
        public bool AlignMA6MA1 { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "3m vs 15m", GroupName = "04 - Trend MA alignment", Order = 11)]
        public bool AlignMA6MA2 { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "3m vs 1h", GroupName = "04 - Trend MA alignment", Order = 12)]
        public bool AlignMA6MA3 { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "3m vs 4h", GroupName = "04 - Trend MA alignment", Order = 13)]
        public bool AlignMA6MA4 { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "3m vs Daily", GroupName = "04 - Trend MA alignment", Order = 14)]
        public bool AlignMA6MA5 { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "3m Period", GroupName = "02 - Trend moving averages", Order = 0)]
        public int MA6Period { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "3m Use EMA (unchecked = SMA)", GroupName = "02 - Trend moving averages", Order = 1)]
        public bool MA6UseEMA { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "5m Period", GroupName = "02 - Trend moving averages", Order = 2)]
        public int MA1Period { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "5m Use EMA (unchecked = SMA)", GroupName = "02 - Trend moving averages", Order = 3)]
        public bool MA1UseEMA { get; set; }

        [NinjaScriptProperty]
        [Range(2, 200)]
        [Display(Name = "5m slope window size (native bars)", GroupName = "03 - Trend regime and slopes", Order = 5)]
        public int MA1Window { get; set; }

        [NinjaScriptProperty]
        [Range(1, 100)]
        [Display(Name = "5m slope number of windows", GroupName = "03 - Trend regime and slopes", Order = 6)]
        public int MA1Windows { get; set; }

        [NinjaScriptProperty]
        [Range(1, 200)]
        [Display(Name = "5m slope window spacing (native bars)", GroupName = "03 - Trend regime and slopes", Order = 7)]
        public int MA1Spacing { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "15m Period", GroupName = "02 - Trend moving averages", Order = 4)]
        public int MA2Period { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "15m Use EMA (unchecked = SMA)", GroupName = "02 - Trend moving averages", Order = 5)]
        public bool MA2UseEMA { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, double.MaxValue)]
        [Display(Name = "Minimum average 5m slope (points/bar)", GroupName = "03 - Trend regime and slopes", Order = 0)]
        public double TrendMinSlope5m { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, double.MaxValue)]
        [Display(Name = "Maximum opposing latest 5m window slope", GroupName = "03 - Trend regime and slopes", Order = 1)]
        public double TrendMaxOpposingSlope5m { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable 15m slope requirement", GroupName = "03 - Trend regime and slopes", Order = 2)]
        public bool EnableTrendSlope15m { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "15m slope lookback bars", GroupName = "03 - Trend regime and slopes", Order = 3)]
        public int TrendSlope15mLookback { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "Consecutive opposing 5m MA bars to end trend", GroupName = "03 - Trend regime and slopes", Order = 4)]
        public int TrendOpposingBars5m { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Session clock: CME Chicago time", Description = "On: session 17:00-16:00 Chicago time, correct all year. Off: previous 23:00 Swedish open, one hour off for about three weeks a year.", GroupName = "03 - Trend regime and slopes", Order = 9)]
        public bool UseCmeSessionClock { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "1h Period", GroupName = "02 - Trend moving averages", Order = 6)]
        public int MA3Period { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "1h Use EMA (unchecked = SMA)", GroupName = "02 - Trend moving averages", Order = 7)]
        public bool MA3UseEMA { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "4h Period", GroupName = "02 - Trend moving averages", Order = 8)]
        public int MA4Period { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "4h Use EMA (unchecked = SMA)", GroupName = "02 - Trend moving averages", Order = 9)]
        public bool MA4UseEMA { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "Daily Period", GroupName = "02 - Trend moving averages", Order = 10)]
        public int MA5Period { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Daily Use EMA (unchecked = SMA)", GroupName = "02 - Trend moving averages", Order = 11)]
        public bool MA5UseEMA { get; set; }
    }
}
