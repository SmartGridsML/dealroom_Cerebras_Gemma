"""Thin ADK model wrapper for Cerebras inference via the OpenAI SDK.

Adapted for DealRoom — supports configurable temperature and max_tokens
for structured JSON output from specialist agents.
"""

from __future__ import annotations

import asyncio
from typing import AsyncGenerator

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from openai import OpenAI


class CerebrasLlm(BaseLlm):
    """Calls Cerebras via the OpenAI-compatible API.

    Text-in / text-out only — no tool use, no streaming.
    """

    model: str = "gemma-4-31b"
    api_key: str = ""
    base_url: str = "https://api.cerebras.ai/v1"
    temperature: float = 0.1
    max_tokens: int = 800

    @classmethod
    def supported_models(cls) -> list[str]:
        return [r"gemma-.*"]

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        messages = _request_to_openai_messages(llm_request)
        response = await asyncio.to_thread(self._call, messages)
        text = response.choices[0].message.content or ""
        yield LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part.from_text(text=text)],
            ),
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=response.usage.prompt_tokens if response.usage else 0,
                candidates_token_count=response.usage.completion_tokens if response.usage else 0,
            ),
        )

    def _call(self, messages: list[dict]) -> object:
        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )


def _request_to_openai_messages(llm_request: LlmRequest) -> list[dict]:
    """Convert ADK LlmRequest to OpenAI-style messages list."""
    messages: list[dict] = []

    # System instruction
    if llm_request.config and llm_request.config.system_instruction:
        si = llm_request.config.system_instruction
        if isinstance(si, str):
            messages.append({"role": "system", "content": si})
        elif isinstance(si, types.Content) and si.parts:
            text = " ".join(p.text for p in si.parts if p.text)
            if text:
                messages.append({"role": "system", "content": text})

    # Conversation contents
    for content in llm_request.contents:
        role = "assistant" if content.role == "model" else "user"
        text_parts = []
        for part in (content.parts or []):
            if part.text:
                text_parts.append(part.text)
        if text_parts:
            messages.append({"role": role, "content": " ".join(text_parts)})

    return messages
