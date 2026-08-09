"""
app.py
======
Streamlit dashboard for the quant research platform. Gives a UI on top of
the research-log DB, tear sheets, Critic verdicts, and the RAG store,
instead of only being usable from the CLI.

Run:
    streamlit run quant_platform/ui/app.py
    (or, in Docker: `docker compose run --rm -p 8501:8501 app streamlit run quant_platform/ui/app.py --server.address=0.0.0.0`)
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pandas as pd

try:
    import streamlit as st  # type: ignore[reportMissingImports]
except ImportError:
    raise ImportError("streamlit is required. Install with: pip install streamlit")

# Make `quant_platform` importable when run as `streamlit run quant_platform/ui/app.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from quant_platform.common.research_log_db import (
    DB_PATH, init_db, create_run, read_latest_stage_output,
)
from quant_platform.pipeline import run_pipeline

st.set_page_config(page_title="Quant Alpha Factory", layout="wide")
init_db()


# --------------------------------------------------------------------------
# Data access helpers
# --------------------------------------------------------------------------
@st.cache_data(ttl=10)
def list_runs() -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql_query(
            "SELECT run_id, created_at, description, tags FROM runs ORDER BY created_at DESC",
            conn,
        )
    finally:
        conn.close()
    return df


def get_run_summary(run_id: str) -> dict:
    return {
        "proposer": read_latest_stage_output(run_id, "proposer"),
        "risk": read_latest_stage_output(run_id, "risk"),
        "implementer": read_latest_stage_output(run_id, "implementer"),
        "evaluator": read_latest_stage_output(run_id, "evaluator"),
        "critic": read_latest_stage_output(run_id, "critic"),
    }


# --------------------------------------------------------------------------
# Sidebar: launch a new run
# --------------------------------------------------------------------------
st.sidebar.title("Quant Alpha Factory")
st.sidebar.markdown("Institutional-grade research pipeline -- Proposer → Risk → Implementer → Evaluator → Critic")

with st.sidebar.form("new_run_form"):
    st.subheader("Launch a new run")
    tickers_input = st.text_input("Tickers (comma-separated)", "AAPL,MSFT,GOOGL,AMZN,META")
    strategy_family = st.text_input("Strategy family (for DSR trial tracking)", "momentum_baseline")
    model = st.selectbox("Proposer model", ["xgboost", "ridge"])
    risk_method = st.selectbox("Risk method", ["hrp", "mvo"])
    data_source = st.selectbox("Data source", ["yfinance", "openbb"])
    submitted = st.form_submit_button("Run pipeline")

if submitted:
    tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
    with st.spinner(f"Running pipeline for {strategy_family}..."):
        try:
            run_id = run_pipeline(
                strategy_family=strategy_family,
                tickers=tickers,
                data_source=data_source,
            )
            st.sidebar.success(f"Run complete: {run_id[:8]}...")
            st.cache_data.clear()
        except Exception as exc:
            st.sidebar.error(f"Run failed: {exc}")


# --------------------------------------------------------------------------
# Main: run browser
# --------------------------------------------------------------------------
tab_runs, tab_rag = st.tabs(["Research Runs", "RAG / Strategy Search"])

with tab_runs:
    runs_df = list_runs()
    if runs_df.empty:
        st.info("No runs yet -- launch one from the sidebar.")
    else:
        st.subheader(f"{len(runs_df)} run(s)")
        selected_run_id = st.selectbox(
            "Select a run",
            options=runs_df["run_id"],
            format_func=lambda rid: f"{rid[:8]}... — {runs_df.set_index('run_id').loc[rid, 'description']}",
        )

        summary = get_run_summary(selected_run_id)
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("### Proposer")
            if summary["proposer"]:
                p = summary["proposer"]
                st.metric("Model", p.get("model"))
                st.metric("Signals generated", len(p.get("signals", {})))
                if p.get("cv_metrics"):
                    avg_rmse = pd.Series(
                        {k: v.get("rmse_mean") for k, v in p["cv_metrics"].items() if v.get("rmse_mean")}
                    ).mean()
                    st.metric("Avg CV RMSE", f"{avg_rmse:.4f}" if pd.notna(avg_rmse) else "n/a")
            else:
                st.write("No data")

        with col2:
            st.markdown("### Risk Constructor")
            if summary["risk"]:
                r = summary["risk"]
                st.metric("Method", r.get("method"))
                weights = pd.Series(r.get("weights", {})).sort_values(ascending=False)
                st.bar_chart(weights)
            else:
                st.write("No data")

        with col3:
            st.markdown("### Critic Verdict")
            if summary["critic"]:
                c = summary["critic"]
                verdict = "✅ PASSED" if c.get("passed") else "❌ REJECTED"
                st.metric("Verdict", verdict)
                st.metric("DSR", f"{c.get('dsr', 0):.3f}")
                st.metric("PSR", f"{c.get('psr', 0):.3f}")
                st.caption(f"n_trials for this strategy family: {c.get('n_trials')}")
            else:
                st.write("No data")

        st.divider()
        st.markdown("### Evaluator -- Performance Summary")
        if summary["evaluator"]:
            e = summary["evaluator"]
            s = e.get("summary", {})
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Sharpe", f"{s.get('sharpe', 0):.3f}")
            m2.metric("Sortino", f"{s.get('sortino', 0):.3f}")
            m3.metric("CAGR", f"{s.get('cagr', 0):.2%}")
            m4.metric("Max Drawdown", f"{s.get('max_drawdown', 0):.2%}")
            m5.metric("Volatility", f"{s.get('volatility', 0):.2%}")

            tearsheet_path = e.get("tearsheet_path")
            if tearsheet_path and Path(tearsheet_path).exists():
                st.markdown("#### Tear Sheet")
                with open(tearsheet_path, "r", encoding="utf-8") as f:
                    st.components.v1.html(f.read(), height=900, scrolling=True)
        else:
            st.write("No data")

with tab_rag:
    st.subheader("Search strategy docs and past-run history")
    query_text = st.text_input("Query", "hierarchical risk parity")
    k = st.slider("Results per collection", 1, 10, 3)

    if st.button("Search"):
        try:
            from quant_platform.rag.retriever import query_both, format_context
            results = query_both(query_text, k=k)
            for coll_name, docs in results.items():
                st.markdown(f"#### {coll_name}")
                if not docs:
                    st.caption("No results (collection may be empty -- run the ingest scripts first).")
                for d in docs:
                    title = d.metadata.get("title") or d.metadata.get("run_id") or d.id
                    with st.expander(f"{title} (distance={d.distance:.3f})"):
                        st.write(d.text)
        except Exception as exc:
            st.error(f"RAG query failed: {exc}. Is the Chroma service reachable?")