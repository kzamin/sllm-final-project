"""Opt-in vLLM 0.33.0 shim to test standalone Qwen3.5 draft checkpoints with method='draft_model'.

In vLLM 0.33.0, SpeculativeConfig.hf_config_override unconditionally rewrites any draft
checkpoint with model_type in (qwen3_5, qwen3_5_moe, qwen3_5_text, qwen3_5_moe_text) to
model_type='qwen3_5_mtp' / architectures=['Qwen3_5MTP'], causing SpeculativeConfig.__post_init__
to overwrite method='draft_model' -> method='mtp' and crash when loading a smaller standalone
0.8B draft checkpoint into Qwen3_5MTP.

Activated ONLY when env SLLM_STANDALONE_DRAFT=1 is set and scripts/bench/draft_shim is on
PYTHONPATH for the vllm serve subprocess (so both APIServer and spawned EngineCore inherit it).
The wrapper is a top-level module function so functools.partial(SpeculativeConfig.hf_config_override, ...)
remains picklable when EngineCore is spawned.
"""
from __future__ import annotations

import os
import sys
from typing import Any, Callable

QWEN35_MODEL_TYPES = frozenset({"qwen3_5", "qwen3_5_moe", "qwen3_5_text", "qwen3_5_moe_text"})
_ORIG_HF_CONFIG_OVERRIDE: Callable[..., Any] | None = None
_LOGGED_TYPES: set[str] = set()


def patched_hf_config_override(
    hf_config: Any,
    transformers_mtp_overrides: dict[str, Any] | None = None,
) -> Any:
    """Top-level picklable replacement for SpeculativeConfig.hf_config_override."""
    model_type = getattr(hf_config, "model_type", None)
    if (
        os.environ.get("SLLM_STANDALONE_DRAFT") == "1"
        and transformers_mtp_overrides is None
        and model_type in QWEN35_MODEL_TYPES
    ):
        if model_type not in _LOGGED_TYPES:
            _LOGGED_TYPES.add(str(model_type))
            print(
                f"[vllm_draft_shim] SLLM_STANDALONE_DRAFT=1: bypassing {model_type} -> qwen3_5_mtp "
                "rewrite for standalone draft checkpoint",
                file=sys.stderr,
                flush=True,
            )
        return hf_config
    if _ORIG_HF_CONFIG_OVERRIDE is None:
        raise RuntimeError("vllm_draft_shim: original hf_config_override is not bound")
    return _ORIG_HF_CONFIG_OVERRIDE(hf_config, transformers_mtp_overrides)


def install_patch(speculative_cls: Any | None = None) -> bool:
    """Patch SpeculativeConfig.hf_config_override idempotently. Returns True if active."""
    global _ORIG_HF_CONFIG_OVERRIDE
    if speculative_cls is None:
        try:
            from vllm.config.speculative import SpeculativeConfig as speculative_cls
        except ImportError:
            return False
    current = getattr(speculative_cls, "hf_config_override", None)
    if current is patched_hf_config_override:
        return True
    if current is None:
        return False
    _ORIG_HF_CONFIG_OVERRIDE = current
    speculative_cls.hf_config_override = staticmethod(patched_hf_config_override)
    return True


def install_if_enabled() -> bool:
    if os.environ.get("SLLM_STANDALONE_DRAFT") != "1":
        return False
    return install_patch()
