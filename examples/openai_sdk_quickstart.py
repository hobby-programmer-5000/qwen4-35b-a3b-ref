"""Minimal copy-pasteable OpenAI Python SDK quickstart for Qwen4-35B-A3B on QwenCloud.

Requires:
    pip install -U openai python-dotenv
    export DASHSCOPE_API_KEY="sk-..."

Demonstrates:
    1. Calling Qwen4-35B-A3B across reasoning_effort levels (off / low / high / xhigh)
    2. Streaming reasoning_content separately from final answer content
    3. Multi-turn preserve_thinking (passing reasoning_content back in assistant history)
"""

from __future__ import annotations

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

REGION = os.getenv("QWENCLOUD_REGION", "ap-southeast-1")
BASE_URL = os.getenv(
    "QWENCLOUD_BASE_URL",
    f"https://{REGION}.maas.qwencloudapi.com/compatible-mode/v1",
)

client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=BASE_URL,
)


def ask_qwen4(
    messages: list[dict],
    effort: str = "high",
    preserve_thinking: bool = True,
) -> tuple[str, str]:
    """Call qwen4-35b-a3b with streaming and return (reasoning_content, answer_content)."""
    if effort == "off":
        extra_body = {
            "enable_thinking": False,
            "top_k": 20,
        }
        sampling = {"temperature": 0.7, "top_p": 0.80, "presence_penalty": 1.5}
    else:
        extra_body = {
            "enable_thinking": True,
            "reasoning_effort": effort,  # "low" | "high" | "xhigh"
            "preserve_thinking": preserve_thinking,
            "top_k": 20,
        }
        sampling = {"temperature": 1.0, "top_p": 0.95, "presence_penalty": 0.0}

    stream = client.chat.completions.create(
        model=os.getenv("QWEN_MODEL", "qwen4-35b-a3b"),
        messages=messages,
        stream=True,
        stream_options={"include_usage": True},
        extra_body=extra_body,
        **sampling,
    )

    reasoning_parts: list[str] = []
    answer_parts: list[str] = []
    in_answer = False

    print(f"\n=== [effort={effort}] Reasoning ===")
    for chunk in stream:
        if not chunk.choices:
            if chunk.usage:
                print(f"\n\nUsage: {chunk.usage}")
            continue
        delta = chunk.choices[0].delta
        rc = getattr(delta, "reasoning_content", None)
        if rc:
            print(rc, end="", flush=True)
            reasoning_parts.append(rc)
        if delta.content:
            if not in_answer:
                print(f"\n\n=== [effort={effort}] Answer ===")
                in_answer = True
            print(delta.content, end="", flush=True)
            answer_parts.append(delta.content)

    print()
    return "".join(reasoning_parts), "".join(answer_parts)


if __name__ == "__main__":
    history = [
        {
            "role": "user",
            "content": "길이가 N인 배열에서 인접한 두 원소를 동시에 고르지 않으면서 합을 최대화하는 동적 계획법 핵심 점화식을 3줄로 요약해줘.",
        }
    ]
    reasoning, answer = ask_qwen4(history, effort="low")

    # Multi-turn: pass reasoning_content back to preserve chain-of-thought context
    history.append(
        {
            "role": "assistant",
            "content": answer,
            "reasoning_content": reasoning,
        }
    )
    history.append(
        {
            "role": "user",
            "content": "이제 원형 배열(첫 원소와 마지막 원소도 인접)일 때 어떻게 수정해야 하는지 Python 코드로 보여줘.",
        }
    )
    ask_qwen4(history, effort="high")
