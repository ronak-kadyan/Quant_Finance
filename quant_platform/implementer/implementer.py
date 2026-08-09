"""
Implementer module
===================
Role: the event-driven simulation engine. Walks through historical price
bars, applies target weights from the Risk Constructor, and models
realistic transaction costs and slippage (Phase 4 & 5 of the blueprint).

Reads  <- stage="risk"
Writes -> stage="implementer"   payload: {daily_returns, final_value, ...}
"""

from __future__ import annotations

import backtrader as bt
import pandas as pd

from quant_platform.common.research_log_db import (
    read_latest_stage_output,
    write_stage_output,
)
from quant_platform.common.wandb_logger import track_experiment


class IndianEquityCommission(bt.CommInfoBase):
    """
    Custom CommissionInfo modeling the exhaustive Indian equity delivery
    cost stack described in Phase 5: brokerage, STT, exchange txn charges,
    SEBI turnover fee, stamp duty, GST, and DP charges.
    """
    params = (
        ("commission", 0.0003),   # ~0.03% brokerage
        ("stt_rate", 0.001),      # 0.1% delivery, both sides
        ("exch_txn_rate", 0.0000345),
        ("sebi_rate", 0.000001),  # ₹10 per crore = 0.0001%... expressed as fraction
        ("stamp_duty_buy", 0.00015),
        ("gst_rate", 0.18),
        ("dp_charge", 15.0),      # flat per sell, per ISIN per day
        ("stocklike", True),
        ("commtype", bt.CommInfoBase.COMM_PERC),
    )

    def _getcommission(self, size, price, pseudoexec):
        turnover = abs(size) * price
        brokerage = turnover * self.p.commission
        exch_txn = turnover * self.p.exch_txn_rate
        sebi_fee = turnover * self.p.sebi_rate
        gst = (brokerage + exch_txn + sebi_fee) * self.p.gst_rate

        stt = turnover * self.p.stt_rate  # applied both buy & sell (delivery)
        stamp = turnover * self.p.stamp_duty_buy if size > 0 else 0.0
        dp = self.p.dp_charge if size < 0 else 0.0  # DP charge only on sell/delivery-out

        return brokerage + exch_txn + sebi_fee + gst + stt + stamp + dp


class TargetWeightStrategy(bt.Strategy):
    """Rebalances toward the Risk Constructor's target weights each period."""
    params = (("target_weights", {}), ("rebalance_days", 21))

    def __init__(self):
        self.day_count = 0

    def next(self):
        self.day_count += 1
        if self.day_count % self.p.rebalance_days != 0:
            return
        # Sell overweight positions first to free cash, then buy underweight.
        for data in self.datas:
            target = self.p.target_weights.get(data._name, 0.0)
            current = self.getposition(data).size * data.close[0]
            port_value = self.broker.getvalue()
            if current / max(port_value, 1e-9) > target:
                self.order_target_percent(data, target=target)
        for data in self.datas:
            target = self.p.target_weights.get(data._name, 0.0)
            current = self.getposition(data).size * data.close[0]
            port_value = self.broker.getvalue()
            if current / max(port_value, 1e-9) <= target:
                self.order_target_percent(data, target=target)


@track_experiment(stage="implementer", dataset_version="2026-08-01")
def run_backtest(
    run_id: str,
    price_data: pd.DataFrame,
    starting_cash: float = 1_000_000.0,
    slippage_perc: float = 0.0005,
) -> dict:
    risk_output = read_latest_stage_output(run_id, "risk")
    if risk_output is None:
        raise RuntimeError("No Risk Constructor output found -- run that stage first.")
    target_weights = risk_output["weights"]

    cerebro = bt.Cerebro()
    for ticker in price_data.columns:
        # bt.feeds.PandasData expects open/high/low/close/volume/openinterest.
        # We only have close prices, so synthesize the rest from close --
        # sufficient for close-based rebalancing logic used here.
        ticker_df = pd.DataFrame({
            "open": price_data[ticker],
            "high": price_data[ticker],
            "low": price_data[ticker],
            "close": price_data[ticker],
            "volume": 0,
            "openinterest": 0,
        })
        feed = bt.feeds.PandasData(dataname=ticker_df, name=ticker)
        cerebro.adddata(feed, name=ticker)

    cerebro.broker.setcash(starting_cash)
    cerebro.broker.set_slippage_perc(perc=slippage_perc, slip_open=True, slip_limit=True)
    cerebro.broker.addcommissioninfo(IndianEquityCommission())
    cerebro.addstrategy(TargetWeightStrategy, target_weights=target_weights)
    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name="time_return")

    results = cerebro.run()
    strat = results[0]
    daily_returns = pd.Series(strat.analyzers.time_return.get_analysis())

    payload = {
        "final_value": cerebro.broker.getvalue(),
        "daily_returns": {str(k): v for k, v in daily_returns.to_dict().items()},
    }
    write_stage_output(run_id, stage="implementer", payload=payload)

    return {
        "metrics": {
            "final_value": payload["final_value"],
            "n_bars": len(daily_returns),
        },
        "artifacts": {},
        "payload": payload,
    }
