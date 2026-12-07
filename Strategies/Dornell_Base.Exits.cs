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
    // Shared position management: session flatten, quick/progress/partial exits,
    // ATR trailing stop with stepped profit protection, risk and target parameters.
    public abstract partial class Dornell_Base
    {
        // Close any position SessionFlattenMinutes before the daily halt (also before
        // weekends). The market exit is sent on a 1m close and fills on the next 1m bar,
        // which is why the window must be at least 2 minutes.
        protected bool TrySessionFlatten()
        {
            if (!EnableSessionFlatten || exitPending || Position.MarketPosition == MarketPosition.Flat) return false;
            if (MinutesToSessionHalt(Times[5][0]) > SessionFlattenMinutes) return false;
            exitPending = true;
            string from = activeSignal ?? "";
            if (researchWriters != null) ResearchSafe(() => ResearchRiskRequest("session_flatten", "Price", Closes[5][0], SessionFlattenMinutes));
            if (Position.MarketPosition == MarketPosition.Long) ExitLong(5, Position.Quantity, "SessionFlatten", from);
            else ExitShort(5, Position.Quantity, "SessionFlatten", from);
            return true;
        }

        // One-time minimum-progress check at the first completed 1m close
        // at or after the configured elapsed time since the first entry fill.
        protected bool TryProgressExit(double minuteClose)
        {
            if (!EnableProgressExit || progressExitChecked
                || quickExitEntryTime == DateTime.MinValue || string.IsNullOrEmpty(activeSignal)
                || entryPending || exitPending || Position.MarketPosition == MarketPosition.Flat) return false;
            double elapsed = (Times[5][0] - quickExitEntryTime).TotalMinutes;
            if (elapsed < ProgressExitMinutes) return false;
            bool isLong = Position.MarketPosition == MarketPosition.Long;
            double profit = (isLong ? 1.0 : -1.0) * (minuteClose - Position.AveragePrice);
            if (double.IsNaN(profit) || double.IsInfinity(profit)) return false;
            progressExitChecked = true;
            if (profit >= ProgressExitMinPoints) return false;
            exitPending = true;
            if (researchWriters != null) ResearchSafe(() => ResearchRiskRequest("minimum_progress_exit", "Price", minuteClose, profit));
            if (isLong) ExitLong(5, Position.Quantity, "ProgressExit", activeSignal);
            else ExitShort(5, Position.Quantity, "ProgressExit", activeSignal);
            return true;
        }

        protected bool TryQuickExit(double minuteClose)
        {
            if (!EnableQuickExit || quickExitEntryTime == DateTime.MinValue
                || Position.MarketPosition == MarketPosition.Flat || string.IsNullOrEmpty(activeSignal)) return false;
            // Count only completed 1m bars strictly after the first entry fill.
            if (Times[5][0] <= quickExitEntryTime || quickExitBarsSeen >= QuickExitBars) return false;
            quickExitBarsSeen++;
            // Avoid competing with an outstanding entry or full exit.
            if (entryPending || exitPending) return false;
            bool isLong = Position.MarketPosition == MarketPosition.Long;
            double adverse = isLong ? Position.AveragePrice - minuteClose : minuteClose - Position.AveragePrice;
            if (adverse < QuickExitPoints) return false;
            exitPending = true;
            if (researchWriters != null) ResearchSafe(() => ResearchRiskRequest("quick_exit", "Price", minuteClose, adverse));
            if (isLong) ExitLong(5, Position.Quantity, "QuickExit", activeSignal);
            else ExitShort(5, Position.Quantity, "QuickExit", activeSignal);
            return true;
        }

        protected bool TryPartialProfitTaking(double minuteClose)
        {
            if (!EnablePartialProfitTaking || partialProfitSubmitted || entryPending || exitPending
                || Position.MarketPosition == MarketPosition.Flat || string.IsNullOrEmpty(activeSignal)) return false;
            int quantity = Position.Quantity;
            if (quantity < 2) return false;
            bool isLong = Position.MarketPosition == MarketPosition.Long;
            double profit = (isLong ? 1.0 : -1.0) * (minuteClose - Position.AveragePrice);
            if (profit < PartialProfitTarget) return false;
            int exitQuantity = Math.Min(quantity - 1, (int)Math.Floor(quantity * PartialProfitPercent / 100.0));
            if (exitQuantity < 1) return false;
            partialProfitSubmitted = true;
            if (researchWriters != null) ResearchSafe(() => ResearchRiskRequest("partial_profit_exit", "Price", minuteClose, exitQuantity));
            if (isLong) ExitLong(5, exitQuantity, "PartialProfitExit", activeSignal);
            else ExitShort(5, exitQuantity, "PartialProfitExit", activeSignal);
            return true;
        }

        protected void UpdateTrailingStop(double distance, double minuteClose)
        {
            if (string.IsNullOrEmpty(activeSignal)) return;
            bool isLong = Position.MarketPosition == MarketPosition.Long;
            if (double.IsNaN(stopPrice))
            {
                bestClose = Position.AveragePrice;
                stopPrice = !double.IsNaN(initialStructuralStop) ? initialStructuralStop : Instrument.MasterInstrument.RoundToTickSize(Position.AveragePrice + (isLong ? -1 : 1) * initialStopTicks * TickSize);
            }
            bestClose = isLong ? Math.Max(bestClose, minuteClose) : Math.Min(bestClose, minuteClose);
            // ATR remains continuous; profit protection advances only at profit milestones.
            double rawCandidate = isLong ? bestClose - distance : bestClose + distance;
            bool researchStepDominates = false;
            if (EnableSteppedProfitProtection)
            {
                double direction = isLong ? 1.0 : -1.0;
                double peakProfit = direction * (bestClose - Position.AveragePrice);
                if (peakProfit >= ProfitProtectionStart && ProfitProtectionSpacing > 0)
                {
                    double steps = Math.Floor((peakProfit - ProfitProtectionStart) / ProfitProtectionSpacing);
                    double milestone = ProfitProtectionStart + steps * ProfitProtectionSpacing;
                    // Points mode allows a fixed giveback from each attained milestone.
                    // Percentage mode retains the original calculation exactly.
                    double protectedPrice = ProfitProtectionUsePoints
                        ? Position.AveragePrice + direction * (milestone - ProfitProtectionGivebackPoints)
                        : Position.AveragePrice + direction * milestone * ProfitProtectionPercent / 100.0;
                    researchStepDominates = isLong ? protectedPrice > rawCandidate : protectedPrice < rawCandidate;
                    rawCandidate = isLong ? Math.Max(rawCandidate, protectedPrice) : Math.Min(rawCandidate, protectedPrice);
                }
            }
            double candidate = Instrument.MasterInstrument.RoundToTickSize(
                (isLong ? Math.Floor(rawCandidate / TickSize) : Math.Ceiling(rawCandidate / TickSize)) * TickSize);
            if (isLong ? candidate <= stopPrice : candidate >= stopPrice) return;
            double reference = State == State.Realtime
                ? (isLong ? Math.Min(minuteClose, GetCurrentBid()) : Math.Max(minuteClose, GetCurrentAsk())) : minuteClose;
            if (isLong ? candidate >= reference : candidate <= reference)
            {
                exitPending = true;
                if (researchWriters != null) ResearchSafe(() => ResearchRiskRequest(researchStepDominates ? "stepped_market_exit" : "atr_trail_market_exit", "Price", candidate, distance));
                if (isLong) ExitLong(5, Position.Quantity, "ATRTrailExit", activeSignal);
                else ExitShort(5, Position.Quantity, "ATRTrailExit", activeSignal);
                return;
            }
            if (researchWriters != null) ResearchSafe(() => ResearchRiskRequest(researchStepDominates ? "stepped_profit_protection" : "atr_trail_adjustment", "Price", candidate, distance));
            SetStopLoss(activeSignal, CalculationMode.Price, candidate, false);
            stopPrice = candidate;
        }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "ATR period (5m)", GroupName = "17 - Risk and position sizing", Order = 1)]
        public int ATRPeriod { get; set; }

        [NinjaScriptProperty]
        [Range(0.01, 100.0)]
        [Display(Name = "ATR multiplier", GroupName = "17 - Risk and position sizing", Order = 2)]
        public double ATRMultiplier { get; set; }

        [NinjaScriptProperty]
        [Range(1, int.MaxValue)]
        [Display(Name = "Trade quantity", GroupName = "17 - Risk and position sizing", Order = 0)]
        public int TradeQuantity { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable full profit target (all entries)", GroupName = "25 - Global full profit target", Order = 0)]
        public bool EnableGlobalProfitTarget { get; set; }

        [NinjaScriptProperty]
        [Range(0.01, 100000.0)]
        [Display(Name = "Full profit target (points)", GroupName = "25 - Global full profit target", Order = 1)]
        public double GlobalProfitTargetPoints { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Flatten before session close", Description = "Close open positions and block new entries shortly before the daily CME halt (also before weekends).", GroupName = "28 - Session close", Order = 0)]
        public bool EnableSessionFlatten { get; set; }

        [NinjaScriptProperty]
        [Range(2, 600)]
        [Display(Name = "Minutes before session close", GroupName = "28 - Session close", Order = 1)]
        public int SessionFlattenMinutes { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable stepped profit protection", GroupName = "19 - Stepped profit protection", Order = 0)]
        public bool EnableSteppedProfitProtection { get; set; }

        [NinjaScriptProperty]
        [Range(0.01, 100000.0)]
        [Display(Name = "Activation profit (points)", GroupName = "19 - Stepped profit protection", Order = 1)]
        public double ProfitProtectionStart { get; set; }

        [NinjaScriptProperty]
        [Range(0.01, 100000.0)]
        [Display(Name = "Profit update spacing (points)", GroupName = "19 - Stepped profit protection", Order = 2)]
        public double ProfitProtectionSpacing { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Profit protected (%)", GroupName = "19 - Stepped profit protection", Order = 3)]
        public double ProfitProtectionPercent { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Use fixed points giveback (unchecked = percent)", GroupName = "19 - Stepped profit protection", Order = 4)]
        public bool ProfitProtectionUsePoints { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100000.0)]
        [Display(Name = "Allowed profit giveback (points)", GroupName = "19 - Stepped profit protection", Order = 5)]
        public double ProfitProtectionGivebackPoints { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable partial profit taking", GroupName = "18 - Partial profit taking", Order = 0)]
        public bool EnablePartialProfitTaking { get; set; }

        [NinjaScriptProperty]
        [Range(0.01, 100000.0)]
        [Display(Name = "Activation profit (points)", GroupName = "18 - Partial profit taking", Order = 1)]
        public double PartialProfitTarget { get; set; }

        [NinjaScriptProperty]
        [Range(0.01, 99.99)]
        [Display(Name = "Position to close (%)", GroupName = "18 - Partial profit taking", Order = 2)]
        public double PartialProfitPercent { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable quick exit", GroupName = "23 - Quick adverse-movement exit", Order = 0)]
        public bool EnableQuickExit { get; set; }

        [NinjaScriptProperty]
        [Range(0.01, 100000.0)]
        [Display(Name = "Adverse movement (points)", GroupName = "23 - Quick adverse-movement exit", Order = 1)]
        public double QuickExitPoints { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "Window after entry (1m bars)", GroupName = "23 - Quick adverse-movement exit", Order = 2)]
        public int QuickExitBars { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable minimum progress exit", GroupName = "27 - Minimum progress exit", Order = 0)]
        public bool EnableProgressExit { get; set; }

        [NinjaScriptProperty]
        [Range(1, 100000)]
        [Display(Name = "Elapsed minutes after entry", GroupName = "27 - Minimum progress exit", Order = 1)]
        public int ProgressExitMinutes { get; set; }

        [NinjaScriptProperty]
        [Range(-100000.0, 100000.0)]
        [Display(Name = "Minimum unrealized profit (points)", GroupName = "27 - Minimum progress exit", Order = 2)]
        public double ProgressExitMinPoints { get; set; }
    }
}
