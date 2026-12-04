"""Official QwenCloud configuration, pricing, and sampling presets for Qwen4-35B-A3B.

All endpoints, pricing, and sampling defaults are verified against:
- https://huggingface.co/Qwen/Qwen4-35B-A3B (README.md)
- https://docs.qwencloud.com/models/qwen4-35b-a3b.md
- https://docs.qwencloud.com/developer-guides/getting-started/regions.md
- https://docs.qwencloud.com/openapi-openai-chat.json
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class RegionPricing:
    region_id: str
    display_name: str
    base_url: str
    input_per_1m_usd: Decimal
    output_per_1m_usd: Decimal
    cache_read_per_1m_usd: Decimal


REGION_CONFIGS: dict[str, RegionPricing] = {
    "ap-southeast-1": RegionPricing(
        region_id="ap-southeast-1",
        display_name="Singapore",
        base_url="https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1",
        input_per_1m_usd=Decimal("0.06"),
        output_per_1m_usd=Decimal("0.36"),
        cache_read_per_1m_usd=Decimal("0.003"),
    ),
    "ap-northeast-1": RegionPricing(
        region_id="ap-northeast-1",
        display_name="Japan (Tokyo)",
        base_url="https://ap-northeast-1.maas.qwencloudapi.com/compatible-mode/v1",
        input_per_1m_usd=Decimal("0.057"),
        output_per_1m_usd=Decimal("0.339"),
        cache_read_per_1m_usd=Decimal("0.003"),
    ),
    "eu-central-1": RegionPricing(
        region_id="eu-central-1",
        display_name="Germany (Frankfurt)",
        base_url="https://eu-central-1.maas.qwencloudapi.com/compatible-mode/v1",
        input_per_1m_usd=Decimal("0.057"),
        output_per_1m_usd=Decimal("0.339"),
        cache_read_per_1m_usd=Decimal("0.003"),
    ),
    "cn-hongkong": RegionPricing(
        region_id="cn-hongkong",
        display_name="China (Hong Kong)",
        base_url="https://cn-hongkong.maas.qwencloudapi.com/compatible-mode/v1",
        input_per_1m_usd=Decimal("0.057"),
        output_per_1m_usd=Decimal("0.339"),
        cache_read_per_1m_usd=Decimal("0.003"),
    ),
    "us-east-1": RegionPricing(
        region_id="us-east-1",
        display_name="US (Virginia)",
        base_url="https://us-east-1.maas.qwencloudapi.com/compatible-mode/v1",
        input_per_1m_usd=Decimal("0.057"),
        output_per_1m_usd=Decimal("0.339"),
        cache_read_per_1m_usd=Decimal("0.003"),
    ),
    "cn-beijing": RegionPricing(
        region_id="cn-beijing",
        display_name="China North 2 (Beijing)",
        base_url="https://cn-beijing.maas.qwencloudapi.com/compatible-mode/v1",
        input_per_1m_usd=Decimal("0.057"),
        output_per_1m_usd=Decimal("0.339"),
        cache_read_per_1m_usd=Decimal("0.003"),
    ),
    "token-plan": RegionPricing(
        region_id="token-plan",
        display_name="Singapore (Token Plan)",
        base_url="https://token-plan.maas.qwencloudapi.com/compatible-mode/v1",
        input_per_1m_usd=Decimal("0.06"),
        output_per_1m_usd=Decimal("0.36"),
        cache_read_per_1m_usd=Decimal("0.003"),
    ),
}

EFFORT_LEVELS: tuple[str, ...] = ("off", "low", "high", "xhigh")

# Official Qwen4-35B-A3B README sampling presets:
# - Thinking Mode: temperature=1.0, top_p=0.95, top_k=20, presence_penalty=0.0
# - Non-thinking Mode: temperature=0.7, top_p=0.80, top_k=20, presence_penalty=1.5
THINKING_SAMPLING: dict[str, Any] = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "presence_penalty": 0.0,
}

NON_THINKING_SAMPLING: dict[str, Any] = {
    "temperature": 0.7,
    "top_p": 0.80,
    "top_k": 20,
    "presence_penalty": 1.5,
}


def load_runtime_config() -> dict[str, Any]:
    """Load .env (if present) and resolve API key, region, base_url, and model."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    raw_region = os.getenv("QWENCLOUD_REGION", "auto").strip()
    api_key = (
        os.getenv("DASHSCOPE_API_KEY", "").strip()
        or os.getenv("QWENCLOUD_API_KEY", "").strip()
    )
    if raw_region == "auto":
        default_key = "token-plan" if api_key.startswith("sk-sp-") else "ap-southeast-1"
        region_cfg = REGION_CONFIGS[default_key]
    else:
        region_cfg = REGION_CONFIGS.get(raw_region, REGION_CONFIGS["ap-southeast-1"])
    base_url = os.getenv("QWENCLOUD_BASE_URL", "").strip() or region_cfg.base_url
    model = os.getenv("QWEN_MODEL", "qwen4-35b-a3b").strip()
    return {
        "api_key": api_key,
        "region": region_cfg.region_id,
        "region_requested": raw_region,
        "region_display": region_cfg.display_name,
        "base_url": base_url.rstrip("/"),
        "model": model,
        "pricing": region_cfg,
    }


def build_chat_payload(
    *,
    model: str,
    messages: list[dict[str, Any]],
    effort: str,
    max_tokens: int = 8192,
    use_recommended_sampling: bool = True,
    seed: int | None = 42,
    stream: bool = True,
) -> dict[str, Any]:
    """Build a QwenCloud OpenAI-compatible Chat Completions request body.

    Per https://docs.qwencloud.com/openapi-openai-chat.json:
    - Top-level HTTP JSON fields: enable_thinking, reasoning_effort, top_k
    - For `off`, set enable_thinking=False (omitting reasoning_effort so it works
      uniformly across both strict QwenCloud OpenAPI validation and OpenAI gateways).
    - For `low`/`high`/`xhigh`, set enable_thinking=True and reasoning_effort=<effort>.
    - Do not pass thinking_budget alongside reasoning_effort (mutually exclusive).
    """
    if effort not in EFFORT_LEVELS:
        raise ValueError(f"Unsupported effort '{effort}'. Must be one of {EFFORT_LEVELS}.")

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": stream,
        "max_tokens": max_tokens,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if seed is not None:
        payload["seed"] = seed

    if effort == "off":
        payload["enable_thinking"] = False
        if use_recommended_sampling:
            payload.update(NON_THINKING_SAMPLING)
    else:
        payload["enable_thinking"] = True
        payload["reasoning_effort"] = effort
        if use_recommended_sampling:
            payload.update(THINKING_SAMPLING)

    return payload


def calculate_cost_usd(
    *,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int,
    pricing: RegionPricing,
) -> Decimal:
    """Calculate exact request cost in USD using Decimal arithmetic."""
    uncached_prompt = max(0, prompt_tokens - cached_tokens)
    million = Decimal("1000000")
    cost = (
        (Decimal(uncached_prompt) * pricing.input_per_1m_usd) / million
        + (Decimal(cached_tokens) * pricing.cache_read_per_1m_usd) / million
        + (Decimal(completion_tokens) * pricing.output_per_1m_usd) / million
    )
    return cost
