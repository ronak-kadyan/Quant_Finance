
# Quant Research Platform

An institutional-style quantitative research pipeline: signal generation →
portfolio construction → backtesting → performance evaluation → statistical
falsification, plus a real-data ingestion layer, ML training with leakage-safe
cross-validation, a RAG knowledge base, a web UI, and a standalone
rule-based discretionary strategy engine.

This README reflects everything built and **actually tested end-to-end**
as of this point in the project.

---

## 1. Project layout

quant_platform/
├── common/
│   ├── research_log_db.py     # SQLite research-log DB -- the ONLY channel modules use to talk to each other
│   ├── wandb_logger.py        # W&B experiment tracking wrapper (@track_experiment decorator)
│   └── purged_kfold.py        # Purged + embargoed K-Fold CV (prevents look-ahead leakage)
│
├── proposer/                  # Signal generation
│   ├── proposer.py            # Entry point: generate_signals(model="xgboost"|"xgboost_cached"|"ridge")
│   └── ml_models.py           # XGBoost feature engineering, training, cached inference
│
├── risk_constructor/
│   └── risk_constructor.py    # Entry point: construct_portfolio(method="hrp"|"mvo")
│                               # HRP via Riskfolio-Lib, MVO via PyPortfolioOpt
│
├── implementer/
│   └── implementer.py         # Entry point: run_backtest() -- Backtrader engine,
│                               # custom Indian-equity commission stack, slippage modeling
│
├── evaluator/
│   └── evaluator.py           # Entry point: evaluate() -- QuantStats tear sheets + summary metrics
│
├── critic/
│   └── critic.py              # Entry point: falsify() -- Probabilistic & Deflated Sharpe Ratio,
│                               # Minimum Track Record Length (Lopez de Prado)
│
├── data_engineering/
│   └── ingestion.py           # Real price data via yfinance / OpenBB, with validation + fallback
│
├── training/                  # Decoupled model training (separate from per-run inference)
│   ├── hyperparameter_search.py   # Small grid search, validated via PurgedKFold
│   ├── model_registry.py          # Versioned save/load of trained per-ticker models
│   └── train_models.py            # CLI: trains + persists models for the Proposer to load
│
├── rag/                       # Retrieval-augmented context (Phase 8: strategy sourcing)
│   ├── vector_store.py        # ChromaDB + local sentence-transformers embeddings (no API key)
│   ├── ingest_strategy_docs.py    # Seeds academic/strategy write-ups (Quantpedia/arXiv-style)
│   ├── ingest_research_log.py     # Auto-indexes past pipeline runs for retrieval
│   ├── retriever.py           # query() / query_both() / format_context()
│   └── sample_docs/strategy_library.json
│
├── strategies/                # Standalone rule-based discretionary strategy engine
│   ├── regime_detector.py     # ADX + Bollinger-Band-width based regime classification
│   ├── price_action.py        # Pin bar / engulfing candlestick pattern detection
│   ├── discretionary_engine.py    # Combines regime + pattern + 3 sub-strategies + ATR risk sizing
│   └── synthetic_ohlc.py      # Engineered trend/range/breakout OHLCV generator, for testing
│
├── tests/
│   └── test_discretionary_strategy.py  # Runs the engine, prints a trading journal, saves a chart
│
├── ui/
│   └── app.py                 # Streamlit dashboard: launch runs, browse history, RAG search
│
├── pipeline.py                 # Orchestrates Proposer -> Risk -> Implementer -> Evaluator -> Critic
├── requirements.txt
├── Dockerfile
├── docker-compose.yml          # 3 services: chroma (vector DB), app (pipeline), ui (dashboard)
├── HOW_TO_DOCKERIZE.md         # Standalone Docker setup + troubleshooting guide
└── data/                       # Generated at runtime (gitignored) -- DB, tear sheets, models, charts
```

---

## 2. The core research pipeline (Phases 1, 4-7)

Five isolated modules communicate **only** through the SQLite research-log
DB (`common/research_log_db.py`) -- no module imports another's internals or
passes Python objects directly. Each module reads its upstream input via
`read_latest_stage_output(run_id, stage)` and writes its own output via
`write_stage_output(run_id, stage, payload)`.

| Stage | Module | What it does |
|---|---|---|
| Proposer | `proposer/proposer.py` | Generates predictive signals per ticker |
| Risk Constructor | `risk_constructor/risk_constructor.py` | Turns signals into target portfolio weights |
| Implementer | `implementer/implementer.py` | Event-driven backtest (Backtrader), realistic costs |
| Evaluator | `evaluator/evaluator.py` | QuantStats tear sheet + Sharpe/Sortino/CAGR/drawdown |
| Critic | `critic/critic.py` | Statistical falsification: PSR, DSR, MinTRL |

Run the full chain:
```bash
python -m quant_platform.pipeline
```

### Realistic execution costs (Implementer)
`IndianEquityCommission` in `implementer.py` models the full NSE/BSE equity
delivery cost stack: brokerage, STT, exchange transaction charges, SEBI
turnover fee, stamp duty, GST, and DP charges -- plus percentage-based
slippage on market/limit orders via Backtrader's `set_slippage_perc`.

### Statistical falsification (Critic)
Rather than trusting a raw Sharpe ratio, `critic.py` computes:
- **PSR** (Probabilistic Sharpe Ratio) -- adjusts for skew/kurtosis in returns
- **DSR** (Deflated Sharpe Ratio) -- penalizes for the number of strategy
  variants tried (multiple-testing correction), tracked per `strategy_family`
  across every run in the DB
- **MinTRL** (Minimum Track Record Length) -- how long a backtest must run to
  be statistically meaningful given its skew/kurtosis

**Verified behavior:** run against pure synthetic random-walk data (no real
signal), the Critic correctly returned `passed: False` with DSR ~ 0 -- the
falsification logic isn't a rubber stamp.

---

## 3. Real data ingestion (Phase 2)

`data_engineering/ingestion.py` fetches real adjusted-close prices via
`yfinance` (default, no API key) or the OpenBB Platform (~100 data
providers, institutional-scale). `validate_price_data()` drops tickers with
excessive missing data and forward-fills small gaps.

`pipeline.py`'s `_load_price_data()` wraps this with a **synthetic-data
fallback**: if the real fetch fails (no network, bad ticker, rate limit),
it prints why and continues with synthetic data rather than crashing.

```python
from quant_platform.pipeline import run_pipeline
run_pipeline(tickers=["AAPL", "MSFT", "GOOGL"], data_source="yfinance")
```

---

## 4. Machine learning (Phase 3)

### Signal model
`proposer/ml_models.py` replaces the toy momentum baseline with a real
per-ticker **XGBoost regressor** predicting N-bar forward returns, built on
engineered features (multi-window momentum, rolling volatility, RSI).

### Leakage-safe validation
`common/purged_kfold.py` implements **Purged & Embargoed K-Fold CV**
(Lopez de Prado): training samples whose label window overlaps the test
fold -- or immediately follows it -- are removed, preventing the model from
implicitly seeing the future via overlapping, serially-correlated labels.

### Decoupled training vs. inference
- `training/train_models.py` -- run periodically. Does a purged-CV
  hyperparameter grid search (`training/hyperparameter_search.py`) per
  ticker, fits a final model on full history, and persists it via
  `training/model_registry.py` (versioned, on disk).
- `proposer.py`'s `model="xgboost_cached"` loads the latest persisted model
  for fast inference on every pipeline run -- falling back to on-the-fly
  training only for tickers with no saved model yet.

```bash
python -m quant_platform.training.train_models --tickers AAPL,MSFT,GOOGL,AMZN,META
python -m quant_platform.pipeline   # now uses xgboost_cached if configured
```

**Verified:** trained 5 tickers (18-combo grid x 5 purged folds each),
confirmed models + metadata persist correctly, confirmed cached inference
correctly loads 3 pre-trained models and falls back on-the-fly for a 4th
untrained ticker, and confirmed the full chain (cached Proposer -> HRP ->
Backtrader -> QuantStats -> Critic) runs end-to-end.

---

## 5. RAG -- strategy sourcing & research history (Phase 8)

Two ChromaDB collections, embedded locally via `sentence-transformers`
(`all-MiniLM-L6-v2`, no API key, no external calls once cached):

- **`strategy_docs`** -- academic/open-source strategy write-ups
  (Quantpedia, arXiv, GitHub-style), seeded from
  `rag/sample_docs/strategy_library.json`.
- **`research_history`** -- auto-generated summaries of past pipeline runs
  (Proposer config, Risk method, Evaluator metrics, Critic verdict),
  indexed automatically at the end of every `run_pipeline()` call.

```bash
python -m quant_platform.rag.ingest_strategy_docs
python -m quant_platform.rag.retriever "hierarchical risk parity"
```

The Proposer also calls `retrieve_strategy_context()` internally so every
run stores which prior art was surfaced alongside its signals.

**Note:** `vector_store.py` does a fast connectivity probe to
huggingface.co and forces offline mode if unreachable, so a blocked/slow
network fails in ~seconds instead of retrying for a minute+.

---

## 6. Web UI

`ui/app.py` -- a Streamlit dashboard:
- **Sidebar**: launch a new pipeline run (tickers, Proposer model, risk
  method, data source)
- **Research Runs tab**: browse past runs, see Proposer/Risk/Critic
  summaries at a glance, view the QuantStats tear sheet inline
- **RAG / Strategy Search tab**: query both RAG collections from the browser

```bash
streamlit run quant_platform/ui/app.py
```

**Verified:** booted the actual Streamlit server headlessly and confirmed
a clean HTTP 200 with no runtime errors.

---

## 7. Docker

Three services in `docker-compose.yml`:
- `chroma` -- persistent vector store
- `app` -- the pipeline (`python -m quant_platform.pipeline`)
- `ui` -- the Streamlit dashboard, port 8501

See **`HOW_TO_DOCKERIZE.md`** for the full step-by-step setup and a
troubleshooting section covering every issue we actually hit (missing
config file, Chroma healthcheck failures on the stripped-down image, slow
native-extension builds, etc).

```bash
cd quant_platform
docker compose up --build chroma
docker compose up --build ui        # http://localhost:8501
docker compose run --rm app python -m quant_platform.pipeline
```

---

## 8. Discretionary strategy engine (standalone)

A separate, rule-based approximation of a discretionary trader's mechanical
checklist -- **not** part of the Proposer/Risk/Implementer pipeline, but a
standalone module + test script for exploring buy/sell logic under named
strategy types (Trend Following, Mean Reversion, Breakout Trading).

### What it mechanizes
| Strategy | Trigger |
|---|---|
| **Trend Following** | ADX-confirmed uptrend/downtrend + a bullish/bearish pin bar or engulfing bar on a pullback/rally |
| **Mean Reversion** | Ranging regime (ADX below threshold) + price >=2 sigma from its rolling mean in the last few bars + a reversal candle pattern |
| **Breakout Trading** | Price breaks a prior consolidation's N-bar high/low **with volume >=1.5x average** -- the volume filter is the mechanical stand-in for "institutional breakout vs. retail fakeout trap" |

### What it deliberately does NOT do
- **Event-Driven trading** -- needs a live news/earnings feed, out of scope.
- **Contextual Veto Power** -- genuinely a human judgment call. The engine
  logs a `"likely fakeout, staying flat (contextual veto)"` message when a
  breakout lacks volume confirmation, but this is a fixed rule, not
  judgment.
- **Meticulous journaling of emotional state** -- the engine logs a
  mechanical `reason` string per signal (regime, ADX, pattern, price
  levels), which is a starting point for a real journal, not a
  replacement for one.

### Dynamic risk management
Stop-loss distance and position size both scale with current **ATR**
(volatility) rather than a fixed percentage -- a tighter stop and larger
position in a quiet market, a wider stop and smaller position in a volatile
one, sized to risk a fixed fraction (default 1%) of account equity per trade.

### Running the test
```bash
python -m quant_platform.tests.test_discretionary_strategy                       # synthetic data
python -m quant_platform.tests.test_discretionary_strategy --mode real --ticker AAPL
```

Outputs:
- A printed **trading journal**: every BUY/SELL with regime, mechanical
  reason, stop-loss, and ATR-sized position -- plus any contextual vetoes.
- A naive single-position backtest summary (sanity check on signal logic,
  **not** a substitute for the full Implementer/Backtrader pipeline).
- A chart (`data/test_outputs/discretionary_test.png`) with regime-shaded
  backgrounds and buy/sell markers.
- `data/test_outputs/trade_log.csv`.

**Verified:** `strategies/synthetic_ohlc.py` generates OHLCV with
deliberately engineered trend/range/consolidation-breakout segments so each
sub-strategy can be exercised on purpose. Debugged and fixed three real
issues found while testing:
1. The synthetic range segment's oscillation was too clean/fast, causing
   the ADX-based regime detector to misread it as trending -- widened the
   noise-to-amplitude ratio.
2. Breakout detection gated on the *current* bar's regime, but the
   breakout candle itself typically flips that bar's own regime to
   trending -- changed the gate to the *prior* bar's regime
   (`was_consolidating`).
3. Breakout Trading was being shadowed by Trend Following in the branch
   order (a trending-regime bar with a pattern would claim the signal
   first) -- reordered so the more specific Breakout check runs first.

After fixes, all three strategies fire correctly on the engineered
synthetic data, and the signal chart visually lines up with the intended
regimes (buys cluster on dips within green/uptrend shading, sells cluster
on rallies within red/downtrend shading).

---

## 9. Setup

```bash
cd quant_platform
python3 -m venv venv && source venv/bin/activate    # recommended over --break-system-packages
pip install -r requirements.txt
```

**macOS + XGBoost:** if you hit `Library not loaded: @rpath/libomp.dylib`,
run `brew install libomp` (XGBoost needs the OpenMP runtime, not bundled
with a standard Python install).

**Always run module commands from the folder *containing* `quant_platform/`**,
using the `-m` dotted-path form:
```bash
cd ..    # parent of quant_platform/
python3 -m quant_platform.pipeline
```
Running from inside `quant_platform/` itself, or via a direct file path
(`python quant_platform/pipeline.py`), will raise
`ModuleNotFoundError: No module named 'quant_platform'`.

---

## 10. Known limitations / next steps

- The Critic's DSR trial-counting only reflects runs in the local research
  log -- a fresh DB means `n_trials=1` even for a well-worn strategy family.
  A dedicated sweep script that runs many variations and watches DSR get
  progressively deflated would exercise this more meaningfully.
- `TargetWeightStrategy` in `implementer.py` rebalances on a fixed
  day-count; calendar-based vs. threshold-based rebalancing (Phase 6) isn't
  implemented yet.
- No meta-labeling secondary classifier between Proposer and Risk
  Constructor yet (Phase 3's other half).
- The discretionary engine's regime detector is a reasonable approximation
  but not perfect (~48% exact-match against engineered ground truth on the
  synthetic test set) -- tune `adx_trend_threshold` /
  `bb_consolidation_pctile` in `regime_detector.py` if adapting to a
  different asset class or timeframe.
```
