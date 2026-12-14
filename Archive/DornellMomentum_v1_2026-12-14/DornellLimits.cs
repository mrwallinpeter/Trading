// Optimizer fitness for DornellMomentumStrategy: ranks by net profit or profit factor
// (setting "Rank by"), but only combinations that pass the limits in the strategy's
// settings group "16 - Optimizer limits": R squared at least OptMinR2, probability at most
// OptMaxProbability % (NinjaTrader's Probability: lower = the result is less likely chance)
// and at least OptMinTrades trades. A combination that fails gets -1,000,000 + its value,
// so it sorts below every passing one. With another strategy it uses the default limits.
namespace NinjaTrader.NinjaScript.OptimizationFitnesses
{
    public class DornellLimits : OptimizationFitness
    {
        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
                Name = "Dornell: best within limits";
        }

        protected override void OnCalculatePerformanceValue(StrategyBase strategy)
        {
            var p = strategy.SystemPerformance.AllTrades.TradesPerformance;
            var dornell = strategy as NinjaTrader.NinjaScript.Strategies.DornellMomentumStrategy;
            bool byProfit = dornell == null || dornell.OptTarget == NinjaTrader.NinjaScript.Strategies.DornellOptimizeTarget.NetProfit;
            double minR2 = dornell != null ? dornell.OptMinR2 : 0.8;
            double maxProbability = dornell != null ? dornell.OptMaxProbability : 5;
            int minTrades = dornell != null ? dornell.OptMinTrades : 50;

            double target = byProfit ? p.GrossProfit + p.GrossLoss : p.ProfitFactor;
            if (double.IsNaN(target)) target = 0;
            if (double.IsInfinity(target)) target = 1000;   // no losing trades
            bool passes = p.TradesCount >= minTrades
                && (minR2 <= 0 || p.RSquared >= minR2)
                && (maxProbability >= 100 || p.Probability * 100 <= maxProbability);
            Value = passes ? target : -1000000 + target;
        }
    }
}
