# How to Build and Run This Platform in Docker

This is a step-by-step guide, independent of the main README, purely for
getting the container(s) up and running.

## Prerequisites

- Docker Desktop installed and running (Mac/Windows), or Docker Engine +
  Compose plugin (Linux).
- Verify you have Compose v2 (the `docker compose` sub-command, not the old
  standalone `docker-compose` binary):
  ```bash
  docker compose version
  ```

## 1. Navigate into the project folder

`docker-compose.yml` lives at `quant_platform/docker-compose.yml`. You must
run every command below **from inside that `quant_platform/` folder** — if
you run it from the parent folder you'll get `no configuration file
provided: not found`.

```bash
cd path/to/quant_platform
ls docker-compose.yml     # confirm it's here before proceeding
```

## 2. Start the vector store (Chroma) first

Chroma is a separate long-running service the app depends on. Bring it up
on its own first so you can watch it start cleanly:

```bash
docker compose up --build chroma
```

Leave this running in its own terminal tab (or add `-d` to run it detached
in the background: `docker compose up --build -d chroma`). Give it 10-20
seconds after the logs go quiet before moving to the next step.

Check it's actually up:
```bash
docker compose ps
```
You should see `quant_chroma` with a state of `running` (or `Up`).

## 3. Build the app image and seed the strategy-docs collection

Open a new terminal tab, `cd` back into `quant_platform/`, then:

```bash
docker compose run --rm app python -m quant_platform.rag.ingest_strategy_docs
```

`docker compose run` builds the `app` image on first use (this step takes
a while the first time — it installs `riskfolio-lib`, `scipy`, etc. from
source and downloads the local embedding model). Expect output like:

```
Ingested 7 strategy documents from ... into collection 'strategy_docs'
```

## 4. Run the full research pipeline

```bash
docker compose run --rm app python -m quant_platform.pipeline
```

This runs Proposer → Risk Constructor → Implementer → Evaluator → Critic
end-to-end, prints a PASS/REJECT verdict, and indexes the run into the
`research_history` RAG collection.

## 5. Try a retrieval query (optional)

```bash
docker compose run --rm app python -m quant_platform.rag.retriever "momentum with volatility scaling"
```

## 6. Shut everything down

```bash
docker compose down
```

Data persists across restarts because it lives in named Docker volumes
(`chroma_data` for the vector store, `platform_data` for the SQLite
research-log DB and QuantStats tear sheets). To wipe everything and start
fresh:

```bash
docker compose down -v
```

## Common issues

**`no configuration file provided: not found`**
You're not in the `quant_platform/` folder. `cd` into it first.

**`dependency failed to start: container quant_chroma is unhealthy`**
An older version of `docker-compose.yml` had a `healthcheck` that called
`curl`, which isn't present in the official Chroma image. The version in
this package has no healthcheck — `app` just starts after `chroma` starts,
and the app code retries/falls back gracefully if Chroma isn't ready yet.
If you still see this, delete any `healthcheck:` block under the `chroma`
service in your `docker-compose.yml`, and change `app`'s `depends_on` to a
plain list:
```yaml
    depends_on:
      - chroma
```

**Build is very slow / times out**
`riskfolio-lib` and `scipy` compile native code on first build. This is
normal and can take several minutes depending on your machine. Subsequent
builds are cached and much faster unless `requirements.txt` changes.

**`ModuleNotFoundError: No module named 'quant_platform'`**
Make sure you're running commands as `python -m quant_platform.<module>`
(with the `-m` flag and dotted path), not `python quant_platform/pipeline.py`
directly — the Dockerfile sets `PYTHONPATH=/app` and the `-m` form is what
resolves the `quant_platform.` package prefix correctly.

**Yahoo Finance / data fetch fails inside the container**
`pipeline.py`'s `_load_price_data` will automatically fall back to
synthetic price data and print a warning rather than crash — the pipeline
will still run end-to-end so you can verify plumbing, just against
synthetic prices. If you need real data and it's consistently failing,
check the container has outbound internet access (`docker compose run --rm
app curl -I https://query1.finance.yahoo.com` — if `curl` isn't in the
image, `python -c "import urllib.request; urllib.request.urlopen('https://query1.finance.yahoo.com')"`).

**W&B experiment tracking**
Off by default (`use_wandb=False`), so nothing extra is needed to get
started. To enable it: create a `.env` file next to `docker-compose.yml`
containing `WANDB_API_KEY=your_key_here`, and pass `use_wandb=True` when
calling `run_pipeline()` (or edit the default in `pipeline.py`).
