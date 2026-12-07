using System;
using System.ComponentModel.DataAnnotations;
using NinjaTrader.Cbi;
using NinjaTrader.Data;
using NinjaTrader.NinjaScript;
using NinjaTrader.NinjaScript.Indicators;

namespace NinjaTrader.NinjaScript.Strategies
{
    // Dornell_Momentum
    //  - Signal: 15m MACD histogram (Diff) crosses zero. Up-cross = long, down-cross = short.
    //  - Filter: 15m ATR must be between min and max (each can be turned off).
    //  - Strategy off: random long/short entries instead (baseline for comparison).
    //  - Exit: catastrophic stop at N x ATR from fill, otherwise time exit after N minutes.
    //  - Only enters when flat; signals while in a position are ignored.
    //
    // Series: BIP 0 = chart, BIP 1 = 15m (signal + ATR), BIP 2 = 1m (order routing + timed exit).
    public class Dornell_Momentum : Strategy
    {
        private const string LongName = "MomLong";
        private const string ShortName = "MomShort";
        private const int Bip15 = 1, Bip1 = 2;

        private MACD macd15;
        private ATR atr15;
        private Random rng;

        private bool entryPending, exitPending;
        private string activeSignal;
        private double entryATR;
        private DateTime entryTime = DateTime.MinValue;

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Name = "Dornell_Momentum";
                Description = "15m MACD histogram zero-cross entries, ATR band filter, N x ATR catastrophic stop, timed exit. Random entries when strategy is off.";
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
                MaxATR = 100;

                StopATRMultiplier = 3.0;
                HoldMinutes = 60;

                RandomEntryChancePercent = 10;
                RandomSeed = 0;
                RandomUseATRFilter = true;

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
            int warmup = Math.Max(Math.Max(MACDSlow, MACDFast) + MACDSignal, ATRPeriod) + 1;
            if (CurrentBars[Bip15] < warmup || CurrentBars[Bip1] < 1) return;
            if (Position.MarketPosition != MarketPosition.Flat || entryPending || exitPending) return;

            double atr = atr15[0];
            int direction = 0;

            if (StrategyEnabled)
            {
                double hist = macd15.Diff[0], prev = macd15.Diff[1];
                if (prev <= 0 && hist > 0) direction = 1;
                else if (prev >= 0 && hist < 0) direction = -1;
                if (direction == 0) return;
                if (!ATRPasses(atr)) { Log("Signal " + Dir(direction) + " blocked by ATR filter, ATR=" + atr.ToString("F2")); return; }
            }
            else
            {
                if (rng.NextDouble() * 100.0 >= RandomEntryChancePercent) return;
                direction = rng.Next(2) == 0 ? 1 : -1;
                if (RandomUseATRFilter && !ATRPasses(atr)) return;
            }

            if (direction > 0 && !AllowLongs) return;
            if (direction < 0 && !AllowShorts) return;

            Enter(direction, atr);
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
            double stopDistance = StopATRMultiplier * atr;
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
            // Bar closing at entry + hold submits the exit, which fills at the open of the next bar (= entry + hold).
            if (Times[Bip1][0] < entryTime.AddMinutes(HoldMinutes)) return;

            exitPending = true;
            Log("Time exit after " + HoldMinutes + " min");
            if (Position.MarketPosition == MarketPosition.Long) ExitLong(Bip1, Position.Quantity, "TimeExit", activeSignal);
            else ExitShort(Bip1, Position.Quantity, "TimeExit", activeSignal);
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
                double stopDistance = StopATRMultiplier * entryATR;
                double fill = order.AverageFillPrice;
                double stop = Instrument.MasterInstrument.RoundToTickSize(order.OrderAction == OrderAction.Buy ? fill - stopDistance : fill + stopDistance);
                SetStopLoss(order.Name, CalculationMode.Price, stop, false);
                Log("Filled " + order.Name + " @ " + fill + ", catastrophic stop " + stop);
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
            if (order.Name == "TimeExit") exitPending = false;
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
        [Range(0.1, 100)]
        [Display(Name = "Catastrophic stop (x ATR)", GroupName = "04 - Exits", Order = 0)]
        public double StopATRMultiplier { get; set; }

        [NinjaScriptProperty]
        [Range(1, 100000)]
        [Display(Name = "Hold time (minutes)", GroupName = "04 - Exits", Order = 1)]
        public int HoldMinutes { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Random entry chance per 15m bar (%)", GroupName = "05 - Random mode (strategy off)", Order = 0)]
        public double RandomEntryChancePercent { get; set; }

        [NinjaScriptProperty]
        [Range(0, int.MaxValue)]
        [Display(Name = "Random seed (0 = different every run)", GroupName = "05 - Random mode (strategy off)", Order = 1)]
        public int RandomSeed { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Apply ATR filter to random entries", GroupName = "05 - Random mode (strategy off)", Order = 2)]
        public bool RandomUseATRFilter { get; set; }

        #endregion
    }
}
