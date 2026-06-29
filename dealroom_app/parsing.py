from __future__ import annotations

import json
from typing import Any

from .schemas import JSONDict


def parse_agent_json(raw: str, agent_name: str) -> JSONDict:
    """Safely parse agent JSON output, stripping markdown fences."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        end = len(lines) - 1
        while end > 0 and not lines[end].strip().startswith("```"):
            end -= 1
        cleaned = "\n".join(lines[1:end])

    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else _fallback(agent_name, raw)
    except json.JSONDecodeError:
        return _fallback(agent_name, raw)


def parse_json_object(raw: str) -> JSONDict | None:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        end = len(lines) - 1
        while end > 0 and not lines[end].strip().startswith("```"):
            end -= 1
        cleaned = "\n".join(lines[1:end])

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def extract_text(parts: list[Any]) -> str:
    return " ".join(part.text for part in parts if getattr(part, "text", None))


def serialise_history(history: list[JSONDict]) -> str:
    if not history:
        return "No prior conversation."

    lines: list[str] = []
    for item in history[-8:]:
        role = str(item.get("role", "unknown")).upper()
        content = str(item.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "No prior conversation."


def _fallback(agent_name: str, raw: str) -> JSONDict:
    return {
        "agent": agent_name,
        "findings": [],
        "summary": f"Parse error - raw output: {raw[:300]}",
        "data_quality": "poor",
    }
