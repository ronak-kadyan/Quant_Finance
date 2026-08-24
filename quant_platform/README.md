# Quant Research Platform — Scaffold

Implements Mini-Goals 1–5 from the architectural blueprint.

## Layout

```
quant_platform/
├── common/
│   ├── research_log_db.py   # Mini-Goal 2: shared SQLite research-log DB
│   └── wandb_logger.py      # Mini-Goals 3–5: W&B system of record
├── proposer/proposer.py             # Mini-Goal 1: signal generation
├── risk_constructor/risk_constructor.py  # Mini-Goal 1: position sizing (PyPortfolioOpt / Riskfolio-Lib)
├── implementer/implementer.py       # Mini-Goal 1: Backtrader execution + Indian cost stack
├── evaluator/evaluator.py           # Mini-Goal 1: QuantStats tear sheets
├── critic/critic.py                 # Mini-Goal 1: PSR / DSR / MinTRL falsification
├── pipeline.py               # orchestrates all five stages via the DB
└── requirements.txt
```

## How the mini-goals map to code

- **Mini-Goal 1 (Scaffold modules):** each of the five roles is its own
  package with a single public entry-point function (`generate_signals`,
  `construct_portfolio`, `run_backtest`, `evaluate`, `falsify`). None of
  them import each other's internals.
- **Mini-Goal 2 (DB-driven communication):** every module reads its inputs
  via `read_latest_stage_output(run_id, "<upstream_stage>")` and writes its
  outputs via `write_stage_output(run_id, "<its_stage>", payload)`. No
  module passes Python objects directly to another.
- **Mini-Goal 3 (Init W&B):** `wandb_logger.init_wandb_workspace()` — call
  once at startup (`use_wandb=True` in `pipeline.run_pipeline`).
- **Mini-Goal 4 (Auto-log experiments):** the `@track_experiment(...)`
  decorator on every module's entry-point captures config, dataset version,
  git commit (code reference), hyperparameters, runtime, and artifacts
  automatically — no manual `wandb.log` calls needed inside the modules.
- **Mini-Goal 5 (Advanced metrics):** `wandb_logger.log_alpha_dynamics()`
  is available for the Proposer to call per-retrain with alpha decay /
  feature-importance drift / IC, so dashboards track signal health, not
  just PnL.

## Running

```bash
pip install -r requirements.txt --break-system-packages
python -m quant_platform.pipeline
```

Set `use_wandb=True` in `run_pipeline()` (and `wandb login` beforehand) to
enable full experiment tracking; the pipeline runs fine without it since
`wandb` calls are no-ops when the package isn't installed/configured.

**macOS note:** `quant_platform/__init__.py` sets `OMP_NUM_THREADS=1`,
`KMP_DUPLICATE_LIB_OK=TRUE`, and `TOKENIZERS_PARALLELISM=false` before
anything else imports. Without these, running the `model="xgboost"`
Proposer path (which uses OpenMP internally) in the same process as the
RAG retrieval call right after it (which loads a PyTorch/sentence-transformers
model) reliably deadlocks the process on macOS — it hangs forever with no
error, rather than crashing, so it's easy to mistake for a slow network
call. If you ever see a run hang indefinitely right after an "xgboost"
signal generation step, check these env vars are still being set.

## DSR sweep (watch the Critic deflate the Sharpe ratio)

`python -m quant_platform.dsr_sweep` runs several strategy variants (random
ticker universe, model, risk method, lookback/horizon) under the same
`strategy_family`, and prints how PSR (single-trial significance) and DSR
(deflated for how many trials have been searched under that family, across
the whole research-log DB) diverge as `n_trials` climbs. It writes a CSV
and a chart to `data/test_outputs/`.

```bash
python -m quant_platform.dsr_sweep --n-trials 10 --family my_sweep
```

Real market data over ~750 days tends to have a Sharpe ratio far enough
from zero that both PSR and DSR saturate at 1.0 and the deflation isn't
visible — pass `--weak-signal` to run the sweep against zero-drift
synthetic random walks instead (no genuine edge to find), which is the
"try enough random hypotheses and one looks significant" scenario DSR
exists to catch. If a variant's MVO optimization has nothing to optimize for (e.g. every
asset's signal is flat/negative under `--weak-signal`), `risk_constructor.py`
falls back to `min_volatility` automatically rather than raising — but the
sweep still logs and skips any trial that fails for an unrelated reason,
so one bad variant never kills the whole run.

Note: `n_trials` for a `strategy_family` accumulates in the research-log
DB across every run ever tagged with that name, not just one sweep
invocation — rerunning the same `--family` keeps deflating DSR further.
Use a fresh `--family` name for a clean demo run.

## Swapping in real data

`pipeline._synthetic_price_data` is a placeholder. Replace it with an
OpenBB Platform or `yfinance` ingestion call per Phase 2 of the blueprint —
nothing downstream needs to change since every module only consumes a
`price_data: pd.DataFrame` (dates x tickers, close prices) plus the
research-log DB.

## Running in Docker

```bash
docker compose up --build chroma          # start the vector store first (or omit, `up` starts both)
docker compose run --rm app python -m quant_platform.rag.ingest_strategy_docs
docker compose run --rm app python -m quant_platform.pipeline
```

- `chroma`: the ChromaDB vector-store service, persisted to the `chroma_data`
  volume.
- `app`: the platform container. `PYTHONPATH=/app` so `quant_platform` is
  importable; `CHROMA_HOST=chroma` points the RAG layer at the compose
  service. The SQLite research-log DB and QuantStats tear sheets persist to
  the `platform_data` volume (`/app/quant_platform/data`) across restarts.
- Set `WANDB_API_KEY` in a `.env` file next to `docker-compose.yml` to enable
  experiment tracking inside the container; omit it and the platform
  degrades gracefully to no-op logging.

Run one-off commands (RAG queries, single-stage reruns, a shell) with
`docker compose run --rm app <command>`, e.g.:

```bash
docker compose run --rm app python -m quant_platform.rag.retriever "momentum with volatility scaling"
docker compose run --rm app python -m quant_platform.rag.ingest_research_log
docker compose run --rm app bash
```

## Sharing the container

If you want to hand the environment to a colleague, the simplest path is
to build the image once and either save it to a tarball or push it to a
registry.

Build the image from the project directory:

```bash
cd quant_platform
docker build -t quant-platform:local .
```

Share it as a file:

```bash
docker save quant-platform:local | gzip > quant-platform-image.tar.gz
```

Your colleague can load and run it with:

```bash
docker load < quant-platform-image.tar.gz
cd quant_platform
docker compose up --build
```

If you both use a registry, tag and push instead:

```bash
docker tag quant-platform:local ghcr.io/<your-org>/quant-platform:latest
docker push ghcr.io/<your-org>/quant-platform:latest
```

Notes:

- The image does not include the local `data/` directory because it is
  excluded by `.dockerignore`. That keeps the container small, but it also
  means the colleague will start with an empty research log, model cache,
  and Chroma persistence unless you share those artifacts separately.
- For a shared development setup, also pass along the `WANDB_API_KEY`
  through a `.env` file or environment variable instead of baking it into
  the image.

## RAG pipeline (Phase 8: strategy sourcing + research history)

Two Chroma collections, both embedded locally via `sentence-transformers`
(`all-MiniLM-L6-v2` — no API key, no external calls):

- **`strategy_docs`** — academic/open-source strategy write-ups (Quantpedia,
  arXiv, GitHub READMEs). Seeded from `rag/sample_docs/strategy_library.json`
  via `rag/ingest_strategy_docs.py`; add more with `ingest_text(...)` or by
  pointing `--path` at another JSON file in the same shape.
- **`research_history`** — auto-generated summaries of your own past pipeline
  runs (Proposer config, Risk method, Evaluator metrics, Critic PSR/DSR
  verdict), indexed by `rag/ingest_research_log.py`. `pipeline.py` calls this
  automatically at the end of every run, so the store stays current without
  a manual step.

Query either or both from `rag/retriever.py`:

```python
from quant_platform.rag.retriever import query_both, format_context

results = query_both("low volatility anomaly betting against beta")
print(format_context(results["strategy_docs"]))
print(format_context(results["research_history"]))
```

The Proposer module also calls `retrieve_strategy_context(...)` internally
and stores the retrieved context alongside each run's signals, so you can
later see which prior art was surfaced when a given signal was generated.

## Notes / next steps

- `TargetWeightStrategy` in `implementer.py` is a minimal rebalancer;
  extend with calendar vs. threshold-based rebalancing logic per Phase 6.
- `IndianEquityCommission` implements the Phase 5 cost stack (brokerage,
  STT, exchange charges, SEBI fee, stamp duty, GST, DP charges) — verify
  the flat/percentage rates against current NSE/SEBI circulars before
  using for anything beyond illustration.
- `critic.py`'s DSR uses Lopez de Prado's expected-max-Sharpe-under-null
  approximation; for production use, validate against the reference
  implementation before gating capital allocation.
