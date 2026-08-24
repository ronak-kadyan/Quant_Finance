"""
quant_platform
==============
These env vars must be set before xgboost, torch, or sentence-transformers
get imported anywhere downstream. On macOS, running XGBoost's own
OpenMP/thread-pool training immediately followed by a PyTorch-based RAG
embedding call in the same process (Proposer trains, then calls
retrieve_strategy_context) deadlocks: the two libraries' native thread
pools contend over process state left behind by fork/thread creation, and
the process hangs indefinitely rather than raising an error. Forcing
single-threaded OpenMP and disabling tokenizers' internal parallelism
avoids the contention. This costs some training speed but the models here
are small enough that it's not noticeable.
"""

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
