"""Auto-loaded by Python ONLY when scripts/bench/draft_shim is placed on PYTHONPATH."""
import os

if os.environ.get("SLLM_STANDALONE_DRAFT") == "1":
    from scripts.bench.vllm_draft_shim import install_if_enabled

    install_if_enabled()
