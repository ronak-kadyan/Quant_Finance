"""
dsr_sweep.py
============
Runs several genuinely different strategy variants under the SAME
strategy_family and shows the Critic's Deflated Sharpe Ratio (DSR) actually
deflate as n_trials climbs -- the multiple-testing correction Lopez de
Prado's framework is designed to apply.

The idea: a researcher trying model A, then model B, then a different
universe, then a different risk method, etc. -- all in search of a Sharpe
ratio worth reporting -- is implicitly running a multiple-comparisons
search. PSR (which only looks at the single trial in front of you) won't
catch this. DSR will, because the Critic counts every prior run tagged
with the same strategy_family (across the whole research-log DB, not just
this sweep) and inflates the bar a "skilled" result has to clear.

Run:
    python -m quant_platform.dsr_sweep --n-trials 12
    python -m quant_platform.dsr_sweep --n-trials 12 --family my_sweep_2026_08_23
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from quant_platform.common.research_log_db import init_db, read_latest_stage_output
from quant_platform.pipeline import run_pipeline

CANDIDATE_TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "JPM", "XOM"]
MODEL_CHOICES = ["ridge", "xgboost", "xgboost"]  # weighted toward xgboost, still varied
RISK_METHOD_CHOICES = ["hrp", "mvo"]
LOOKBACK_CHOICES = [126, 189, 252]
HORIZON_CHOICES = [3, 5, 10]

OUTPUT_DIR = Path(__file__).resolve().parent / "data" / "test_outputs"


def _random_variant(rng: random.Random) -> dict:
    universe = rng.sample(CANDIDATE_TICKERS, k=5)
    return {
        "tickers": universe,
        "model": rng.choice(MODEL_CHOICES),
        "risk_method": rng.choice(RISK_METHOD_CHOICES),
        "lookback": rng.choice(LOOKBACK_CHOICES),
        "horizon": rng.choice(HORIZON_CHOICES),
    }


def run_sweep(
    n_trials: int = 10,
    strategy_family: str = "dsr_sweep_demo",
    data_source: str = "yfinance",
    seed: int = 42,
    weak_signal: bool = False,
) -> list[dict]:
    init_db()
    rng = random.Random(seed)
    results = []

    print(f"Running {n_trials} variants under strategy_family='{strategy_family}'.")
    print("(DSR's n_trials count is cumulative across ALL prior runs with this family "
          "name in the research-log DB, not just this sweep -- rerunning with the same "
          "--family will keep deflating further.)")
    if weak_signal:
        print("--weak-signal: using zero-drift synthetic random walks (no genuine edge) "
              "so PSR/DSR stay away from saturating at 1.0 and the deflation is visible "
              "as n_trials climbs -- this is the 'many random hypotheses, one gets lucky' "
              "scenario DSR exists to catch.")
    print()

    for i in range(1, n_trials + 1):
        variant = _random_variant(rng)
        try:
            run_id = run_pipeline(
                strategy_family=strategy_family,
                data_source=data_source,
                tickers=variant["tickers"],
                model=variant["model"],
                risk_method=variant["risk_method"],
                lookback=variant["lookback"],
                horizon=variant["horizon"],
                use_synthetic=weak_signal,
                synthetic_seed=rng.randint(0, 1_000_000),
                synthetic_drift_scale=0.0,
            )
            critic = read_latest_stage_output(run_id, "critic")
        except Exception as exc:
            print(f"[trial {i:>2}] model={variant['model']:<8} risk={variant['risk_method']:<3} "
                  f"FAILED ({exc}) -- skipping, not counted as a trial")
            continue
        row = {
            "trial": i,
            "run_id": run_id,
            "universe": ",".join(variant["tickers"]),
            "model": variant["model"],
            "risk_method": variant["risk_method"],
            "lookback": variant["lookback"],
            "horizon": variant["horizon"],
            "sr_hat": critic["sr_hat"],
            "psr": critic["psr"],
            "dsr": critic["dsr"],
            "n_trials": critic["n_trials"],
            "passed": critic["passed"],
        }
        results.append(row)
        print(
            f"[trial {i:>2}] model={variant['model']:<8} risk={variant['risk_method']:<3} "
            f"SR_hat={row['sr_hat']:+.3f}  PSR={row['psr']:.3f}  DSR={row['dsr']:.3f}  "
            f"(n_trials={row['n_trials']})  -> {'PASS' if row['passed'] else 'reject'}"
        )

    if not results:
        print("\nAll trials failed -- nothing to write.")
        return results

    _write_csv(results, strategy_family)
    _plot(results, strategy_family)
    return results


def _write_csv(results: list[dict], strategy_family: str) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"dsr_sweep_{strategy_family}.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nWrote trial log to {path}")
    return path


def _plot(results: list[dict], strategy_family: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed -- skipping chart.")
        return

    n_trials = [r["n_trials"] for r in results]
    psr = [r["psr"] for r in results]
    dsr = [r["dsr"] for r in results]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(n_trials, psr, marker="o", label="PSR (single-trial, no multiple-testing correction)")
    ax.plot(n_trials, dsr, marker="o", label="DSR (deflated for n_trials searched)")
    ax.axhline(0.95, color="red", linestyle="--", linewidth=1, label="pass threshold (0.95)")
    ax.set_xlabel("cumulative n_trials for this strategy_family")
    ax.set_ylabel("probability true SR > 0")
    ax.set_title(f"DSR deflation under repeated search -- '{strategy_family}'")
    ax.legend()
    fig.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"dsr_sweep_{strategy_family}.png"
    fig.savefig(path, dpi=120)
    print(f"Wrote chart to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep strategy variants and watch DSR deflate.")
    parser.add_argument("--n-trials", type=int, default=10)
    parser.add_argument("--family", type=str, default="dsr_sweep_demo")
    parser.add_argument("--data-source", type=str, default="yfinance")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--weak-signal", action="store_true",
        help="Use zero-drift synthetic random-walk data instead of real tickers, so PSR/DSR "
             "don't saturate at 1.0 and the deflation from repeated searching is visible.",
    )
    args = parser.parse_args()

    run_sweep(
        n_trials=args.n_trials,
        strategy_family=args.family,
        data_source=args.data_source,
        seed=args.seed,
        weak_signal=args.weak_signal,
    )


if __name__ == "__main__":
    main()
