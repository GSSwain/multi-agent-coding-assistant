"""Hardware-aware multi-family local LLM model selector for Ollama.

Supports Google Gemma, Alibaba Qwen (Qwen-Coder), Microsoft Phi, OpenAI gpt-oss,
IBM Granite 4, Meta Llama, DeepSeek, Mistral / Devstral, and any custom Ollama
open-weight model via declarative family profiles and memory tiers.
"""

import argparse
import ctypes
import json
import os
import shlex
import shutil
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

OS_HEADROOM_GB: float = 10.0
MIN_SUPPORTED_MEMORY_GB: float = 6.0
RECOMMENDED_MIN_MEMORY_GB: float = 8.0
DEFAULT_KV_CACHE_TYPE: str = "q8_0"
DEFAULT_FLASH_ATTENTION: bool = True
MIN_NUM_CTX: int = 16384
DEFAULT_OVERRIDE_NUM_CTX: int = 16384
DEFAULT_LOCAL_FAMILY: str = "gemma"

# Gemma 4 default catalog tags (also exported as module constants for compatibility)
MODEL_31B: str = "gemma4:31b-it-q4_K_M"
MODEL_26B: str = "gemma4:26b-a4b-it-q4_K_M"
MODEL_12B: str = "gemma4:12b-it-q4_K_M"
MODEL_E4B: str = "gemma4:e4b-it-q4_K_M"
MODEL_E2B: str = "gemma4:e2b-it-q4_K_M"
# Backwards-compatible aliases
MODEL_Q8_26B: str = "gemma4:26b-a4b-it-q8_0"
MODEL_Q4_26B: str = MODEL_26B

# Qwen MoE & latest open-weight catalog tags (preferring Qwen 4 / Qwen 3 over legacy 2.5)
MODEL_QWEN4_35B: str = "qwen4:35b-a3b"
MODEL_QWEN36_35B: str = "qwen3.6:35b-a3b"
MODEL_QWEN_30B: str = "qwen3-coder:30b"
MODEL_QWEN_32B: str = "qwen2.5-coder:32b"
MODEL_QWEN3_14B: str = "qwen3:14b"
MODEL_QWEN3_8B: str = "qwen3:8b"
MODEL_QWEN3_4B: str = "qwen3:4b"
MODEL_QWEN_14B: str = "qwen2.5-coder:14b"
MODEL_QWEN_7B: str = "qwen2.5-coder:7b"
MODEL_QWEN_3B: str = "qwen2.5-coder:3b"

NAMED_MODEL_OVERRIDES: Tuple[str, ...] = (
    "local",
    "gemma",
    "qwen",
    "phi",
    "gpt-oss",
    "granite",
    "llama",
    "deepseek",
    "mistral",
    "gemini",
    "claude",
)

# Microsoft Phi-4 Q4_K_M catalog tags (verified on registry.ollama.ai)
MODEL_PHI_REASONING_PLUS: str = "phi4-reasoning:14b-plus-q4_K_M"
MODEL_PHI_REASONING_14B: str = "phi4-reasoning:14b-q4_K_M"
MODEL_PHI_14B: str = "phi4:14b-q4_K_M"
MODEL_PHI_MINI_REASONING: str = "phi4-mini-reasoning:3.8b-q4_K_M"
MODEL_PHI_MINI: str = "phi4-mini:3.8b-q4_K_M"

# OpenAI gpt-oss MXFP4 catalog tags (verified on registry.ollama.ai)
MODEL_GPT_OSS_120B: str = "gpt-oss:120b"
MODEL_GPT_OSS_20B: str = "gpt-oss:20b"

# IBM Granite 4 Q4_K_M catalog tags (verified on registry.ollama.ai)
MODEL_GRANITE_SMALL_H: str = "granite4:small-h"
MODEL_GRANITE_TINY_H: str = "granite4:tiny-h"
MODEL_GRANITE_MICRO_H: str = "granite4:micro-h"
MODEL_GRANITE_MICRO: str = "granite4:micro"

# Meta Llama Q4_K_M catalog tags (verified on registry.ollama.ai)
MODEL_LLAMA4_SCOUT: str = "llama4:scout"
MODEL_LLAMA33_70B: str = "llama3.3:70b"
MODEL_LLAMA31_8B: str = "llama3.1:8b"
MODEL_LLAMA32_3B: str = "llama3.2:3b"

# DeepSeek R1 / Coder catalog tags (verified on registry.ollama.ai)
MODEL_DEEPSEEK_R1_70B: str = "deepseek-r1:70b"
MODEL_DEEPSEEK_R1_32B: str = "deepseek-r1:32b"
MODEL_DEEPSEEK_R1_14B: str = "deepseek-r1:14b"
MODEL_DEEPSEEK_R1_8B: str = "deepseek-r1:8b"
MODEL_DEEPSEEK_R1_1_5B: str = "deepseek-r1:1.5b"
MODEL_DEEPSEEK_CODER_V2_16B: str = "deepseek-coder-v2:16b"

# Mistral / Devstral / Ministral catalog tags (verified on registry.ollama.ai)
MODEL_DEVSTRAL_2_123B: str = "devstral-2:123b"
MODEL_DEVSTRAL_SMALL_2_24B: str = "devstral-small-2:24b"
MODEL_MINISTRAL_3_14B: str = "ministral-3:14b"
MODEL_MINISTRAL_3_8B: str = "ministral-3:8b"
MODEL_MINISTRAL_3_3B: str = "ministral-3:3b"
MODEL_MISTRAL_7B: str = "mistral:7b"

SUPPORTED_LOCAL_FAMILIES: Tuple[str, ...] = (
    "auto",
    "gemma",
    "qwen",
    "phi",
    "gpt-oss",
    "granite",
    "llama",
    "deepseek",
    "mistral",
)

BYTES_PER_GIB: float = float(1024**3)


@dataclass(frozen=True)
class LocalModelProfile:
    """Capability & runtime profile for a local open-weight model family/variant."""

    family: str
    display_name: str
    tag_prefixes: Tuple[str, ...]
    supports_think: bool = True
    think_mode: str = "any"
    think_levels: Tuple[str, ...] = ()
    min_think_level: Optional[str] = None
    default_repeat_penalty: Optional[float] = None
    min_temperature: Optional[float] = None
    default_kv_cache_type: str = DEFAULT_KV_CACHE_TYPE
    default_flash_attention: bool = DEFAULT_FLASH_ATTENTION


@dataclass(frozen=True)
class LocalModelTier:
    """Single hardware memory tier entry in the multi-family local model catalog."""

    family: str
    tier: str
    min_effective_gb: float
    strict_greater: bool
    model: str
    num_ctx: int
    quality_rank: int
    match_prefixes: Tuple[str, ...] = ()

    def fits(self, effective_total_gb: float) -> bool:
        if self.strict_greater:
            return effective_total_gb > self.min_effective_gb
        return effective_total_gb >= self.min_effective_gb


# Ordered from most specific prefix to least specific prefix for accurate matching.
LOCAL_MODEL_PROFILES: Tuple[LocalModelProfile, ...] = (
    LocalModelProfile(
        family="gemma",
        display_name="Google Gemma 4",
        tag_prefixes=("gemma4",),
        supports_think=True,
    ),
    LocalModelProfile(
        family="gemma",
        display_name="Google Gemma",
        tag_prefixes=("gemma3", "gemma2", "gemma"),
        supports_think=False,
    ),
    LocalModelProfile(
        family="qwen",
        display_name="Alibaba Qwen 4",
        tag_prefixes=("qwen4",),
        supports_think=True,
    ),
    LocalModelProfile(
        family="qwen",
        display_name="Alibaba Qwen 3",
        tag_prefixes=("qwen3.8", "qwen3.6", "qwen3.5", "qwen3-coder", "qwen3"),
        supports_think=True,
    ),
    LocalModelProfile(
        family="qwen",
        display_name="Alibaba Qwen 2.5",
        tag_prefixes=("qwen2.5-coder", "qwen2.5", "qwen"),
        supports_think=False,
    ),
    LocalModelProfile(
        family="phi",
        display_name="Microsoft Phi Reasoning",
        tag_prefixes=(
            "phi4-reasoning",
            "phi-4-reasoning",
            "phi4-mini-reasoning",
            "phi-4-mini-reasoning",
        ),
        supports_think=True,
    ),
    LocalModelProfile(
        family="phi",
        display_name="Microsoft Phi",
        tag_prefixes=("phi4-mini", "phi4", "phi-4", "phi3", "phi"),
        supports_think=False,
        think_mode="none",
    ),
    LocalModelProfile(
        family="gpt-oss",
        display_name="OpenAI gpt-oss",
        tag_prefixes=("gpt-oss",),
        supports_think=True,
        think_mode="levels",
        think_levels=("low", "medium", "high"),
        min_think_level="low",
    ),
    LocalModelProfile(
        family="granite",
        display_name="IBM Granite 4",
        tag_prefixes=(
            "granite4",
            "granite3.3",
            "granite3.2",
            "granite3.1",
            "granite3",
            "granite-code",
            "granite",
        ),
        supports_think=False,
        think_mode="none",
    ),
    LocalModelProfile(
        family="llama",
        display_name="Meta Llama",
        tag_prefixes=(
            "llama4",
            "llama3.3",
            "llama3.2",
            "llama3.1",
            "llama3",
            "llama2",
            "codellama",
            "llama",
        ),
        supports_think=False,
        think_mode="none",
    ),
    LocalModelProfile(
        family="deepseek",
        display_name="DeepSeek R1",
        tag_prefixes=("deepseek-r1",),
        supports_think=True,
        think_mode="bool",
        default_repeat_penalty=1.1,
        min_temperature=0.5,
    ),
    LocalModelProfile(
        family="deepseek",
        display_name="DeepSeek",
        tag_prefixes=(
            "deepseek-coder-v2",
            "deepseek-coder",
            "deepseek-v3",
            "deepseek-v2",
            "deepseek",
        ),
        supports_think=False,
        think_mode="none",
    ),
    LocalModelProfile(
        family="mistral",
        display_name="Mistral Magistral",
        tag_prefixes=("magistral",),
        supports_think=True,
        think_mode="bool",
    ),
    LocalModelProfile(
        family="mistral",
        display_name="Mistral / Devstral",
        tag_prefixes=(
            "devstral-small-2",
            "devstral-2",
            "devstral",
            "ministral-3",
            "ministral",
            "mistral-small3.2",
            "mistral-small3.1",
            "mistral-small",
            "mistral-large",
            "mistral-nemo",
            "codestral",
            "mistral",
        ),
        supports_think=False,
        think_mode="none",
    ),
    LocalModelProfile(
        family="generic",
        display_name="Local Ollama Model",
        tag_prefixes=(),
        supports_think=False,
        think_mode="none",
    ),
)

_GENERIC_PROFILE = LOCAL_MODEL_PROFILES[-1]


def is_valid_ollama_model_tag(value: str) -> bool:
    """Return True if ``value`` looks like an explicit Ollama model tag (e.g. ``qwen4:35b-a3b``)."""
    raw = (value or "").strip()
    if ":" not in raw or any(ch.isspace() for ch in raw):
        return False
    name, tag = raw.split(":", 1)
    if not name or not tag:
        return False
    allowed_name = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._/-")
    allowed_tag = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
    return all(c in allowed_name for c in name) and all(c in allowed_tag for c in tag)


def is_valid_model_override(value: str) -> bool:
    """Return True for supported backend/family names or explicit Ollama ``<model>:<tag>`` specs."""
    raw = (value or "").strip()
    if not raw:
        return False
    return raw.lower() in NAMED_MODEL_OVERRIDES or is_valid_ollama_model_tag(raw)


def resolve_local_model_profile(model_tag: str) -> LocalModelProfile:
    """Resolve the family and capability profile for any Ollama model tag."""
    norm = (model_tag or "").strip().lower()
    if not norm:
        return LOCAL_MODEL_PROFILES[0]
    base = norm.split(":", 1)[0]
    for profile in LOCAL_MODEL_PROFILES:
        for prefix in profile.tag_prefixes:
            if base == prefix or base.startswith(f"{prefix}-") or norm.startswith(f"{prefix}:"):
                return profile
    return _GENERIC_PROFILE


LOCAL_MODEL_CATALOG: Dict[str, Tuple[LocalModelTier, ...]] = {
    "gemma": (
        LocalModelTier(
            family="gemma",
            tier=">36GB",
            min_effective_gb=36.0,
            strict_greater=True,
            model=MODEL_31B,
            num_ctx=131072,
            quality_rank=100,
            match_prefixes=("gemma4:31b",),
        ),
        LocalModelTier(
            family="gemma",
            tier="24-36GB",
            min_effective_gb=24.0,
            strict_greater=True,
            model=MODEL_26B,
            num_ctx=65536,
            quality_rank=90,
            match_prefixes=("gemma4:26b",),
        ),
        LocalModelTier(
            family="gemma",
            tier="10-24GB",
            min_effective_gb=10.0,
            strict_greater=True,
            model=MODEL_12B,
            num_ctx=32768,
            quality_rank=70,
            match_prefixes=("gemma4:12b",),
        ),
        LocalModelTier(
            family="gemma",
            tier="8-10GB",
            min_effective_gb=8.0,
            strict_greater=False,
            model=MODEL_E4B,
            num_ctx=MIN_NUM_CTX,
            quality_rank=50,
            match_prefixes=("gemma4:e4b",),
        ),
        LocalModelTier(
            family="gemma",
            tier="6-8GB",
            min_effective_gb=MIN_SUPPORTED_MEMORY_GB,
            strict_greater=False,
            model=MODEL_E2B,
            num_ctx=MIN_NUM_CTX,
            quality_rank=35,
            match_prefixes=("gemma4:e2b",),
        ),
    ),
    "qwen": (
        LocalModelTier(
            family="qwen",
            tier=">36GB",
            min_effective_gb=36.0,
            strict_greater=True,
            model=MODEL_QWEN4_35B,
            num_ctx=131072,
            quality_rank=99,
            match_prefixes=(
                "qwen4:35b",
                "qwen4:latest",
                "qwen3.8:27b",
                "qwen3.8:",
                "qwen3.6:35b",
                "qwen3.5:35b",
                "qwen3-coder:30b",
                "qwen3-coder:32b",
            ),
        ),
        LocalModelTier(
            family="qwen",
            tier="24-36GB",
            min_effective_gb=24.0,
            strict_greater=True,
            model=MODEL_QWEN4_35B,
            num_ctx=65536,
            quality_rank=91,
            match_prefixes=(
                "qwen4:35b",
                "qwen3.8:27b",
                "qwen3.8:",
                "qwen3.6:35b",
                "qwen3.5:35b",
                "qwen3-coder:30b",
                "qwen2.5-coder:32b",
                "qwen3:30b",
                "qwen3:32b",
            ),
        ),
        LocalModelTier(
            family="qwen",
            tier="10-24GB",
            min_effective_gb=10.0,
            strict_greater=True,
            model=MODEL_QWEN3_14B,
            num_ctx=32768,
            quality_rank=72,
            match_prefixes=("qwen3:14b", "qwen2.5-coder:14b"),
        ),
        LocalModelTier(
            family="qwen",
            tier="8-10GB",
            min_effective_gb=8.0,
            strict_greater=False,
            model=MODEL_QWEN3_8B,
            num_ctx=MIN_NUM_CTX,
            quality_rank=52,
            match_prefixes=("qwen3:8b", "qwen2.5-coder:7b"),
        ),
        LocalModelTier(
            family="qwen",
            tier="6-8GB",
            min_effective_gb=MIN_SUPPORTED_MEMORY_GB,
            strict_greater=False,
            model=MODEL_QWEN3_4B,
            num_ctx=MIN_NUM_CTX,
            quality_rank=36,
            match_prefixes=("qwen3:4b", "qwen2.5-coder:3b"),
        ),
    ),
    "phi": (
        LocalModelTier(
            family="phi",
            tier=">36GB",
            min_effective_gb=36.0,
            strict_greater=True,
            model=MODEL_PHI_REASONING_PLUS,
            num_ctx=65536,
            quality_rank=84,
            match_prefixes=("phi4-reasoning:plus", "phi4-reasoning", "phi-4-reasoning"),
        ),
        LocalModelTier(
            family="phi",
            tier="24-36GB",
            min_effective_gb=24.0,
            strict_greater=True,
            model=MODEL_PHI_REASONING_14B,
            num_ctx=32768,
            quality_rank=80,
            match_prefixes=("phi4-reasoning", "phi-4-reasoning"),
        ),
        LocalModelTier(
            family="phi",
            tier="10-24GB",
            min_effective_gb=10.0,
            strict_greater=True,
            model=MODEL_PHI_14B,
            num_ctx=MIN_NUM_CTX,
            quality_rank=65,
            match_prefixes=("phi4:14b", "phi4:latest", "phi4-reasoning"),
        ),
        LocalModelTier(
            family="phi",
            tier="8-10GB",
            min_effective_gb=8.0,
            strict_greater=False,
            model=MODEL_PHI_MINI_REASONING,
            num_ctx=MIN_NUM_CTX,
            quality_rank=46,
            match_prefixes=("phi4-mini-reasoning", "phi4-mini"),
        ),
        LocalModelTier(
            family="phi",
            tier="6-8GB",
            min_effective_gb=MIN_SUPPORTED_MEMORY_GB,
            strict_greater=False,
            model=MODEL_PHI_MINI,
            num_ctx=MIN_NUM_CTX,
            quality_rank=30,
            match_prefixes=("phi4-mini", "phi4-mini-reasoning"),
        ),
    ),
    "gpt-oss": (
        LocalModelTier(
            family="gpt-oss",
            tier=">80GB",
            min_effective_gb=80.0,
            strict_greater=True,
            model=MODEL_GPT_OSS_120B,
            num_ctx=131072,
            quality_rank=98,
            match_prefixes=("gpt-oss:120b",),
        ),
        LocalModelTier(
            family="gpt-oss",
            tier=">36GB",
            min_effective_gb=36.0,
            strict_greater=True,
            model=MODEL_GPT_OSS_20B,
            num_ctx=131072,
            quality_rank=88,
            match_prefixes=("gpt-oss:20b", "gpt-oss:latest"),
        ),
        LocalModelTier(
            family="gpt-oss",
            tier="24-36GB",
            min_effective_gb=24.0,
            strict_greater=True,
            model=MODEL_GPT_OSS_20B,
            num_ctx=65536,
            quality_rank=84,
            match_prefixes=("gpt-oss:20b", "gpt-oss:latest"),
        ),
        LocalModelTier(
            family="gpt-oss",
            tier="16-24GB",
            min_effective_gb=16.0,
            strict_greater=False,
            model=MODEL_GPT_OSS_20B,
            num_ctx=MIN_NUM_CTX,
            quality_rank=76,
            match_prefixes=("gpt-oss:20b", "gpt-oss:latest"),
        ),
    ),
    "granite": (
        LocalModelTier(
            family="granite",
            tier=">36GB",
            min_effective_gb=36.0,
            strict_greater=True,
            model=MODEL_GRANITE_SMALL_H,
            num_ctx=131072,
            quality_rank=86,
            match_prefixes=("granite4:small-h", "granite4:32b-a9b-h"),
        ),
        LocalModelTier(
            family="granite",
            tier="24-36GB",
            min_effective_gb=24.0,
            strict_greater=True,
            model=MODEL_GRANITE_SMALL_H,
            num_ctx=65536,
            quality_rank=82,
            match_prefixes=("granite4:small-h", "granite4:32b-a9b-h"),
        ),
        LocalModelTier(
            family="granite",
            tier="10-24GB",
            min_effective_gb=10.0,
            strict_greater=True,
            model=MODEL_GRANITE_TINY_H,
            num_ctx=32768,
            quality_rank=62,
            match_prefixes=("granite4:tiny-h", "granite4:7b-a1b-h"),
        ),
        LocalModelTier(
            family="granite",
            tier="8-10GB",
            min_effective_gb=8.0,
            strict_greater=False,
            model=MODEL_GRANITE_MICRO_H,
            num_ctx=MIN_NUM_CTX,
            quality_rank=44,
            match_prefixes=("granite4:micro-h", "granite4:3b-h", "granite4:micro", "granite4:3b"),
        ),
        LocalModelTier(
            family="granite",
            tier="6-8GB",
            min_effective_gb=MIN_SUPPORTED_MEMORY_GB,
            strict_greater=False,
            model=MODEL_GRANITE_MICRO_H,
            num_ctx=MIN_NUM_CTX,
            quality_rank=32,
            match_prefixes=("granite4:micro-h", "granite4:3b-h", "granite4:1b-h", "granite4:micro"),
        ),
    ),
    "llama": (
        LocalModelTier(
            family="llama",
            tier=">80GB",
            min_effective_gb=80.0,
            strict_greater=True,
            model=MODEL_LLAMA4_SCOUT,
            num_ctx=131072,
            quality_rank=97,
            match_prefixes=("llama4:scout", "llama4:16x17b", "llama4:17b-scout", "llama4:latest"),
        ),
        LocalModelTier(
            family="llama",
            tier=">52GB",
            min_effective_gb=52.0,
            strict_greater=True,
            model=MODEL_LLAMA33_70B,
            num_ctx=32768,
            quality_rank=92,
            match_prefixes=("llama3.3:70b", "llama3.3:latest", "llama3.1:70b"),
        ),
        LocalModelTier(
            family="llama",
            tier=">36GB",
            min_effective_gb=36.0,
            strict_greater=True,
            model=MODEL_LLAMA31_8B,
            num_ctx=131072,
            quality_rank=68,
            match_prefixes=("llama3.1:8b", "llama3.1:latest"),
        ),
        LocalModelTier(
            family="llama",
            tier="24-36GB",
            min_effective_gb=24.0,
            strict_greater=True,
            model=MODEL_LLAMA31_8B,
            num_ctx=65536,
            quality_rank=64,
            match_prefixes=("llama3.1:8b", "llama3.1:latest"),
        ),
        LocalModelTier(
            family="llama",
            tier="10-24GB",
            min_effective_gb=10.0,
            strict_greater=True,
            model=MODEL_LLAMA31_8B,
            num_ctx=32768,
            quality_rank=60,
            match_prefixes=("llama3.1:8b", "llama3.1:latest"),
        ),
        LocalModelTier(
            family="llama",
            tier="8-10GB",
            min_effective_gb=8.0,
            strict_greater=False,
            model=MODEL_LLAMA32_3B,
            num_ctx=MIN_NUM_CTX,
            quality_rank=42,
            match_prefixes=("llama3.2:3b", "llama3.2:latest"),
        ),
        LocalModelTier(
            family="llama",
            tier="6-8GB",
            min_effective_gb=MIN_SUPPORTED_MEMORY_GB,
            strict_greater=False,
            model=MODEL_LLAMA32_3B,
            num_ctx=MIN_NUM_CTX,
            quality_rank=30,
            match_prefixes=("llama3.2:3b", "llama3.2:1b"),
        ),
    ),
    "deepseek": (
        LocalModelTier(
            family="deepseek",
            tier=">52GB",
            min_effective_gb=52.0,
            strict_greater=True,
            model=MODEL_DEEPSEEK_R1_70B,
            num_ctx=32768,
            quality_rank=94,
            match_prefixes=("deepseek-r1:70b",),
        ),
        LocalModelTier(
            family="deepseek",
            tier=">36GB",
            min_effective_gb=36.0,
            strict_greater=True,
            model=MODEL_DEEPSEEK_R1_32B,
            num_ctx=131072,
            quality_rank=91,
            match_prefixes=("deepseek-r1:32b",),
        ),
        LocalModelTier(
            family="deepseek",
            tier="24-36GB",
            min_effective_gb=24.0,
            strict_greater=True,
            model=MODEL_DEEPSEEK_R1_32B,
            num_ctx=65536,
            quality_rank=87,
            match_prefixes=("deepseek-r1:32b",),
        ),
        LocalModelTier(
            family="deepseek",
            tier="10-24GB",
            min_effective_gb=10.0,
            strict_greater=True,
            model=MODEL_DEEPSEEK_R1_14B,
            num_ctx=32768,
            quality_rank=71,
            match_prefixes=("deepseek-r1:14b", "deepseek-coder-v2:16b"),
        ),
        LocalModelTier(
            family="deepseek",
            tier="8-10GB",
            min_effective_gb=8.0,
            strict_greater=False,
            model=MODEL_DEEPSEEK_R1_8B,
            num_ctx=MIN_NUM_CTX,
            quality_rank=51,
            match_prefixes=("deepseek-r1:8b", "deepseek-r1:7b", "deepseek-r1:latest"),
        ),
        LocalModelTier(
            family="deepseek",
            tier="6-8GB",
            min_effective_gb=MIN_SUPPORTED_MEMORY_GB,
            strict_greater=False,
            model=MODEL_DEEPSEEK_R1_1_5B,
            num_ctx=MIN_NUM_CTX,
            quality_rank=31,
            match_prefixes=("deepseek-r1:1.5b",),
        ),
    ),
    "mistral": (
        LocalModelTier(
            family="mistral",
            tier=">96GB",
            min_effective_gb=96.0,
            strict_greater=True,
            model=MODEL_DEVSTRAL_2_123B,
            num_ctx=131072,
            quality_rank=98,
            match_prefixes=("devstral-2:123b", "devstral-2:latest"),
        ),
        LocalModelTier(
            family="mistral",
            tier=">36GB",
            min_effective_gb=36.0,
            strict_greater=True,
            model=MODEL_DEVSTRAL_SMALL_2_24B,
            num_ctx=131072,
            quality_rank=93,
            match_prefixes=(
                "devstral-small-2:24b",
                "devstral-small-2:latest",
                "devstral:24b",
                "devstral:latest",
                "mistral-small3.2:24b",
                "mistral-small3.2:latest",
                "magistral:24b",
            ),
        ),
        LocalModelTier(
            family="mistral",
            tier="24-36GB",
            min_effective_gb=24.0,
            strict_greater=True,
            model=MODEL_DEVSTRAL_SMALL_2_24B,
            num_ctx=65536,
            quality_rank=89,
            match_prefixes=(
                "devstral-small-2:24b",
                "devstral-small-2:latest",
                "devstral:24b",
                "devstral:latest",
                "mistral-small3.2:24b",
                "mistral-small3.2:latest",
                "magistral:24b",
            ),
        ),
        LocalModelTier(
            family="mistral",
            tier="10-24GB",
            min_effective_gb=10.0,
            strict_greater=True,
            model=MODEL_MINISTRAL_3_14B,
            num_ctx=32768,
            quality_rank=70,
            match_prefixes=("ministral-3:14b",),
        ),
        LocalModelTier(
            family="mistral",
            tier="8-10GB",
            min_effective_gb=8.0,
            strict_greater=False,
            model=MODEL_MINISTRAL_3_8B,
            num_ctx=MIN_NUM_CTX,
            quality_rank=50,
            match_prefixes=("ministral-3:8b", "ministral-3:latest", "mistral:7b", "mistral:latest"),
        ),
        LocalModelTier(
            family="mistral",
            tier="6-8GB",
            min_effective_gb=MIN_SUPPORTED_MEMORY_GB,
            strict_greater=False,
            model=MODEL_MINISTRAL_3_3B,
            num_ctx=MIN_NUM_CTX,
            quality_rank=34,
            match_prefixes=("ministral-3:3b",),
        ),
    ),
}


@dataclass(frozen=True)
class LocalModelSelection:
    """Resolved local Ollama model and runtime tuning configuration."""

    total_memory_gb: Optional[float]
    os_headroom_gb: float
    model_budget_gb: float
    model: str
    num_ctx: int
    kv_cache_type: str
    flash_attention: bool
    tier: str
    reason: str
    overridden: bool = False
    supported: bool = True
    family: str = DEFAULT_LOCAL_FAMILY

    def to_dict(self) -> Dict[str, Any]:
        """Serialize selection details to a plain JSON-compatible dictionary."""
        return {
            "total_memory_gb": self.total_memory_gb,
            "os_headroom_gb": self.os_headroom_gb,
            "model_budget_gb": self.model_budget_gb,
            "model": self.model,
            "family": self.family,
            "num_ctx": self.num_ctx,
            "kv_cache_type": self.kv_cache_type,
            "flash_attention": self.flash_attention,
            "tier": self.tier,
            "reason": self.reason,
            "overridden": self.overridden,
            "supported": self.supported,
        }


class _MemoryStatusEx(ctypes.Structure):
    """Win32 MEMORYSTATUSEX structure for GlobalMemoryStatusEx."""

    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _detect_windows_memory_bytes() -> Optional[int]:
    """Detect total physical RAM on Windows via GlobalMemoryStatusEx."""
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return None
    try:
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            total = int(status.ullTotalPhys)
            return total if total > 0 else None
    except Exception:
        return None
    return None


def _detect_proc_meminfo_bytes(proc_meminfo: Path = Path("/proc/meminfo")) -> Optional[int]:
    """Detect total physical RAM on Linux by reading /proc/meminfo."""
    try:
        if not proc_meminfo.is_file():
            return None
        with open(proc_meminfo, "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        kb_val = int(parts[1])
                        return kb_val * 1024 if kb_val > 0 else None
    except Exception:
        return None
    return None


def _detect_sysconf_memory_bytes() -> Optional[int]:
    """Detect total physical RAM on POSIX systems via os.sysconf."""
    sysconf = getattr(os, "sysconf", None)
    if not callable(sysconf):
        return None
    try:
        page_size = int(sysconf("SC_PAGE_SIZE"))
        phys_pages = int(sysconf("SC_PHYS_PAGES"))
        if page_size > 0 and phys_pages > 0:
            return page_size * phys_pages
    except Exception:
        return None
    return None


def _detect_sysctl_memory_bytes() -> Optional[int]:
    """Fallback physical RAM detection via sysctl hw.memsize on Unix systems."""
    sysctl_exe = shutil.which("sysctl")
    if not sysctl_exe:
        return None
    try:
        res = subprocess.run(
            [sysctl_exe, "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=2,
        )
        if res.returncode == 0 and res.stdout.strip():
            mem_bytes = int(res.stdout.strip())
            return mem_bytes if mem_bytes > 0 else None
    except Exception:
        return None
    return None


def detect_total_memory_gb() -> Optional[float]:
    """Detect total system physical memory in GiB across Windows, Linux, and Unix."""
    mem_bytes: Optional[int] = None
    if os.name == "nt" or sys.platform == "win32":
        mem_bytes = _detect_windows_memory_bytes()
    else:
        mem_bytes = _detect_proc_meminfo_bytes()
        if mem_bytes is None:
            mem_bytes = _detect_sysconf_memory_bytes()
        if mem_bytes is None:
            mem_bytes = _detect_sysctl_memory_bytes()

    if mem_bytes is None or mem_bytes <= 0:
        return None
    return round(mem_bytes / BYTES_PER_GIB, 2)


def _normalize_family(family: Optional[str]) -> str:
    raw = (family or os.environ.get("SWAINITI_LOCAL_MODEL_FAMILY", "") or "auto").strip().lower()
    if raw in SUPPORTED_LOCAL_FAMILIES:
        return raw
    return "auto"


def list_installed_ollama_models(
    api_url: Optional[str] = None,
    timeout: float = 2.0,
) -> List[str]:
    """Return installed model tags from local Ollama ``/api/tags`` (empty list on error)."""
    base_url = (api_url or os.environ.get("OLLAMA_API_URL", "http://localhost:11434")).rstrip("/")
    try:
        req = urllib.request.Request(f"{base_url}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            return []
        tags: List[str] = []
        for entry in models:
            if isinstance(entry, dict):
                name = str(entry.get("name") or entry.get("model") or "").strip()
                if name and name not in tags:
                    tags.append(name)
        return tags
    except Exception:
        return []


def _match_installed_tier(
    installed_models: Sequence[str],
    effective_total: float,
    requested_family: str,
) -> Optional[Tuple[LocalModelTier, str]]:
    """Pick the highest-ranked already-installed catalog model fitting ``effective_total``."""
    families_to_search = (
        tuple(LOCAL_MODEL_CATALOG.keys())
        if requested_family == "auto"
        else (requested_family,)
        if requested_family in LOCAL_MODEL_CATALOG
        else (DEFAULT_LOCAL_FAMILY,)
    )
    best: Optional[Tuple[int, LocalModelTier, str]] = None
    for fam in families_to_search:
        for tier_entry in LOCAL_MODEL_CATALOG[fam]:
            if not tier_entry.fits(effective_total):
                continue
            for installed in installed_models:
                clean = (installed or "").strip()
                if not clean:
                    continue
                low = clean.lower()
                matched = low == tier_entry.model.lower() or any(
                    low.startswith(pref) for pref in tier_entry.match_prefixes
                )
                if matched:
                    if best is None or tier_entry.quality_rank > best[0]:
                        best = (tier_entry.quality_rank, tier_entry, clean)
    if best is None:
        return None
    return best[1], best[2]


def _select_tier(
    total_memory_gb: Optional[float],
    headroom_gb: float,
    *,
    family: str = DEFAULT_LOCAL_FAMILY,
    installed_models: Optional[Sequence[str]] = None,
) -> LocalModelSelection:
    """Select the optimal local model tier and context window for host RAM & family."""
    requested_family = _normalize_family(family)
    effective_family = DEFAULT_LOCAL_FAMILY if requested_family == "auto" else requested_family
    catalog_tiers = LOCAL_MODEL_CATALOG.get(
        effective_family, LOCAL_MODEL_CATALOG[DEFAULT_LOCAL_FAMILY]
    )
    smallest_tier = catalog_tiers[-1]

    if total_memory_gb is None:
        return LocalModelSelection(
            total_memory_gb=None,
            os_headroom_gb=headroom_gb,
            model_budget_gb=0.0,
            model=smallest_tier.model,
            num_ctx=smallest_tier.num_ctx,
            kv_cache_type=DEFAULT_KV_CACHE_TYPE,
            flash_attention=DEFAULT_FLASH_ATTENTION,
            tier="unknown_fallback",
            reason=(
                f"Unable to detect system memory; defaulting to {smallest_tier.model} "
                f"({effective_family}) with {smallest_tier.num_ctx // 1024}K context."
            ),
            overridden=False,
            supported=True,
            family=effective_family,
        )

    total_rounded = round(float(total_memory_gb), 2)
    budget_gb = round(max(0.0, total_rounded - headroom_gb), 2)
    effective_total = total_rounded - (headroom_gb - OS_HEADROOM_GB)

    if effective_total < MIN_SUPPORTED_MEMORY_GB:
        return LocalModelSelection(
            total_memory_gb=total_rounded,
            os_headroom_gb=headroom_gb,
            model_budget_gb=budget_gb,
            model="",
            num_ctx=0,
            kv_cache_type=DEFAULT_KV_CACHE_TYPE,
            flash_attention=DEFAULT_FLASH_ATTENTION,
            tier="<6GB_unsupported",
            reason=(
                f"Insufficient system memory ({total_rounded:.1f} GB < 6 GB): do not run a local "
                "LLM on this machine. Please use a machine with at least 8 GB RAM."
            ),
            overridden=False,
            supported=False,
            family=effective_family,
        )

    if installed_models:
        installed_match = _match_installed_tier(installed_models, effective_total, requested_family)
        if installed_match is not None:
            matched_tier, matched_tag = installed_match
            return LocalModelSelection(
                total_memory_gb=total_rounded,
                os_headroom_gb=headroom_gb,
                model_budget_gb=budget_gb,
                model=matched_tag,
                num_ctx=matched_tier.num_ctx,
                kv_cache_type=DEFAULT_KV_CACHE_TYPE,
                flash_attention=DEFAULT_FLASH_ATTENTION,
                tier=matched_tier.tier,
                reason=(
                    f"{matched_tier.tier} tier: selected installed local model {matched_tag} "
                    f"({matched_tier.family}) with {matched_tier.num_ctx // 1024}K ({matched_tier.num_ctx}) context."
                ),
                overridden=False,
                supported=True,
                family=matched_tier.family,
            )

    chosen_tier: Optional[LocalModelTier] = None
    for candidate in catalog_tiers:
        if candidate.fits(effective_total):
            chosen_tier = candidate
            break

    if chosen_tier is None:
        min_req_gb = int(smallest_tier.min_effective_gb)
        return LocalModelSelection(
            total_memory_gb=total_rounded,
            os_headroom_gb=headroom_gb,
            model_budget_gb=budget_gb,
            model="",
            num_ctx=0,
            kv_cache_type=DEFAULT_KV_CACHE_TYPE,
            flash_attention=DEFAULT_FLASH_ATTENTION,
            tier=f"<{min_req_gb}GB_unsupported",
            reason=(
                f"Insufficient system memory ({total_rounded:.1f} GB < {min_req_gb} GB) for "
                f"family '{effective_family}': smallest tier ({smallest_tier.model}) requires "
                f"at least {min_req_gb} GB RAM."
            ),
            overridden=False,
            supported=False,
            family=effective_family,
        )

    return LocalModelSelection(
        total_memory_gb=total_rounded,
        os_headroom_gb=headroom_gb,
        model_budget_gb=budget_gb,
        model=chosen_tier.model,
        num_ctx=chosen_tier.num_ctx,
        kv_cache_type=DEFAULT_KV_CACHE_TYPE,
        flash_attention=DEFAULT_FLASH_ATTENTION,
        tier=chosen_tier.tier,
        reason=(
            f"{chosen_tier.tier} tier: selects {chosen_tier.model} "
            f"with {chosen_tier.num_ctx // 1024}K ({chosen_tier.num_ctx}) context."
        ),
        overridden=False,
        supported=True,
        family=chosen_tier.family,
    )


def select_local_model(
    total_memory_gb: Optional[float] = None,
    headroom_gb: float = OS_HEADROOM_GB,
    override_model: Optional[str] = None,
    *,
    family: Optional[str] = None,
    installed_models: Optional[Sequence[str]] = None,
    probe_installed: bool = False,
) -> LocalModelSelection:
    """Choose the best local Ollama model across supported open families for available RAM."""
    effective_headroom = round(max(0.0, float(headroom_gb)), 2)
    if total_memory_gb is None:
        detected_memory = detect_total_memory_gb()
    else:
        detected_memory = float(total_memory_gb)

    resolved_family = _normalize_family(family)
    should_probe = probe_installed or os.environ.get(
        "SWAINITI_PROBE_INSTALLED_MODELS", ""
    ).strip().lower() in ("1", "true", "yes", "on")
    discovered_installed = installed_models
    if should_probe and discovered_installed is None:
        discovered_installed = list_installed_ollama_models()

    tier_selection = _select_tier(
        detected_memory,
        effective_headroom,
        family=resolved_family,
        installed_models=discovered_installed,
    )

    override_clean = (override_model or "").strip()
    if override_clean:
        override_ctx = (
            max(MIN_NUM_CTX, tier_selection.num_ctx)
            if tier_selection.total_memory_gb is not None
            else DEFAULT_OVERRIDE_NUM_CTX
        )
        profile = resolve_local_model_profile(override_clean)
        return LocalModelSelection(
            total_memory_gb=tier_selection.total_memory_gb,
            os_headroom_gb=tier_selection.os_headroom_gb,
            model_budget_gb=tier_selection.model_budget_gb,
            model=override_clean,
            num_ctx=override_ctx,
            kv_cache_type=profile.default_kv_cache_type,
            flash_attention=profile.default_flash_attention,
            tier="override",
            reason=f"Explicit model override requested: {override_clean}.",
            overridden=True,
            supported=True,
            family=profile.family,
        )

    return tier_selection


def select_gemma_model(
    total_memory_gb: Optional[float] = None,
    headroom_gb: float = OS_HEADROOM_GB,
    override_model: Optional[str] = None,
) -> LocalModelSelection:
    """Backwards-compatible wrapper selecting the best local Gemma 4 model on Ollama."""
    return select_local_model(
        total_memory_gb=total_memory_gb,
        headroom_gb=headroom_gb,
        override_model=override_model,
        family="gemma",
    )


def default_local_model_config_path() -> Path:
    """Return the path to the persisted local model env config file."""
    override_path = os.environ.get("SWAINITI_LOCAL_MODEL_CONFIG", "").strip()
    if override_path:
        return Path(override_path).expanduser()
    return Path.home() / ".swainiti" / "local_model.env"


def write_local_model_config(
    selection: LocalModelSelection,
    path: Optional[Union[str, Path]] = None,
) -> Path:
    """Persist the selected local Ollama model and tuning settings as UTF-8 KEY=VALUE."""
    target = Path(path).expanduser() if path is not None else default_local_model_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    total_str = (
        f"{selection.total_memory_gb:.2f}" if selection.total_memory_gb is not None else "unknown"
    )
    lines = [
        "# Auto-generated by swainiti.local_model_selector",
        f"OLLAMA_MODEL={selection.model}",
        f"SWAINITI_LOCAL_MODEL_FAMILY={selection.family}",
        f"OLLAMA_NUM_CTX={selection.num_ctx}",
        f"OLLAMA_KV_CACHE_TYPE={selection.kv_cache_type}",
        f"OLLAMA_FLASH_ATTENTION={'1' if selection.flash_attention else '0'}",
        f"SWAINITI_TOTAL_MEMORY_GB={total_str}",
        f"SWAINITI_OS_HEADROOM_GB={selection.os_headroom_gb:.2f}",
        f"SWAINITI_MODEL_BUDGET_GB={selection.model_budget_gb:.2f}",
    ]
    with open(target, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return target


def load_local_model_config(path: Optional[Union[str, Path]] = None) -> Dict[str, str]:
    """Load persisted UTF-8 KEY=VALUE local model settings, returning {} if absent."""
    target = Path(path).expanduser() if path is not None else default_local_model_config_path()
    if not target.is_file():
        return {}
    values: Dict[str, str] = {}
    try:
        with open(target, "r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                    val = val[1:-1]
                if key:
                    values[key] = val
    except OSError:
        return {}
    return values


def format_selection_shell(selection: LocalModelSelection) -> str:
    """Format a selection as safe POSIX shell variable assignments."""
    total_str = (
        f"{selection.total_memory_gb:.1f}" if selection.total_memory_gb is not None else "unknown"
    )
    pairs = [
        ("SELECTED_OLLAMA_MODEL", selection.model),
        ("SELECTED_LOCAL_FAMILY", selection.family),
        ("SELECTED_OLLAMA_NUM_CTX", str(selection.num_ctx)),
        ("SELECTED_OLLAMA_KV_CACHE_TYPE", selection.kv_cache_type),
        ("SELECTED_OLLAMA_FLASH_ATTENTION", "1" if selection.flash_attention else "0"),
        ("SELECTED_TOTAL_MEM_GB", total_str),
        ("SELECTED_OS_HEADROOM_GB", f"{selection.os_headroom_gb:.1f}"),
        ("SELECTED_MODEL_BUDGET_GB", f"{selection.model_budget_gb:.1f}"),
        ("SELECTED_SUPPORTED", "1" if selection.supported else "0"),
        ("SELECTED_REASON", selection.reason),
    ]
    return "\n".join(f"{k}={shlex.quote(v)}" for k, v in pairs)


def format_selection_human(selection: LocalModelSelection) -> str:
    """Format a selection as a concise human-readable summary."""
    total_str = (
        f"{selection.total_memory_gb:.1f} GB"
        if selection.total_memory_gb is not None
        else "unknown"
    )
    model_display = selection.model if selection.supported and selection.model else "UNSUPPORTED"
    return "\n".join(
        [
            f"Detected Total Memory : {total_str}",
            f"Reserved OS Headroom  : {selection.os_headroom_gb:.1f} GB",
            f"Model Memory Budget   : {selection.model_budget_gb:.1f} GB",
            f"Selected Tier         : {selection.tier}",
            f"Supported             : {'yes' if selection.supported else 'no'}",
            f"Model Family          : {selection.family}",
            f"Selected Local Model  : {model_display}",
            f"Context Length        : {selection.num_ctx}",
            f"KV Cache Type         : {selection.kv_cache_type}",
            f"Flash Attention       : {'enabled' if selection.flash_attention else 'disabled'}",
            f"Reason                : {selection.reason}",
        ]
    )


def _parse_headroom_default() -> float:
    raw = os.environ.get("SWAINITI_OS_HEADROOM_GB", "").strip()
    if raw:
        try:
            return float(raw)
        except ValueError:
            pass
    return OS_HEADROOM_GB


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint for hardware memory detection and local Ollama model selection."""
    parser = argparse.ArgumentParser(
        description="Select the optimal local Ollama model based on system memory and family."
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Explicit Ollama model override (also respects OLLAMA_MODEL env var).",
    )
    parser.add_argument(
        "--family",
        choices=list(SUPPORTED_LOCAL_FAMILIES),
        default=None,
        help=(f"Preferred open-weight local model family ({', '.join(SUPPORTED_LOCAL_FAMILIES)})."),
    )
    parser.add_argument(
        "--probe-installed",
        action="store_true",
        help="Query local Ollama /api/tags and prefer the best fitting already-installed model.",
    )
    parser.add_argument(
        "--memory-gb",
        "--ram-gb",
        dest="memory_gb",
        type=float,
        default=None,
        help="Override detected total system memory in GB.",
    )
    parser.add_argument(
        "--headroom-gb",
        type=float,
        default=_parse_headroom_default(),
        help="Memory in GB reserved for the OS and other applications (default: 10.0).",
    )
    parser.add_argument(
        "--format",
        choices=["json", "shell", "human"],
        default="human",
        help="Output format (default: human).",
    )
    parser.add_argument(
        "--json",
        action="store_const",
        const="json",
        dest="format",
        help="Shorthand for --format json.",
    )
    parser.add_argument(
        "--write-config",
        action="store_true",
        help="Persist selected model settings to the local model config file.",
    )
    parser.add_argument(
        "--config-path",
        default=None,
        help="Custom path for persisting local model config when --write-config is set.",
    )
    args = parser.parse_args(argv)

    override_model = args.model
    if not override_model:
        override_model = os.environ.get("OLLAMA_MODEL", "").strip() or None

    selection = select_local_model(
        total_memory_gb=args.memory_gb,
        headroom_gb=args.headroom_gb,
        override_model=override_model,
        family=args.family,
        probe_installed=args.probe_installed,
    )

    if args.write_config and selection.supported:
        write_local_model_config(selection, path=args.config_path)

    if args.format == "json":
        print(json.dumps(selection.to_dict(), indent=2))
    elif args.format == "shell":
        print(format_selection_shell(selection))
    else:
        print(format_selection_human(selection))

    if not selection.supported:
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
