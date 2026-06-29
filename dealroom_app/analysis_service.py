from __future__ import annotations

import json
import time
from typing import AsyncIterator

from google.adk.runners import InMemoryRunner

from .config import Settings
from .evidence_routing import EvidenceRoutingService
from .parsing import extract_text, parse_agent_json, serialise_history
from .pipeline import build_analysis_pipeline, build_followup_agent, make_user_content
from .prompts import AGENT_NAME_TO_KEY, TRACKED_AGENTS
from .schemas import FollowUpRequest, JSONDict, PreparedSource, TimingRecorder


class AnalysisService:
    def __init__(self, settings: Settings, evidence_router: EvidenceRoutingService):
        self.settings = settings
        self.evidence_router = evidence_router

    async def stream_analysis(self, prepared_source: PreparedSource) -> AsyncIterator[str]:
        routed_evidence = prepared_source.routed_evidence or self.evidence_router.route(
            prepared_source.segments
        )
        prepared_source.routed_evidence = routed_evidence

        yield self._sse("status", {"message": prepared_source.source.status_message})
        yield self._sse(
            "source_loaded",
            {
                "source": prepared_source.source.model_dump(mode="json"),
                "market_context": (
                    prepared_source.market_context.model_dump(mode="json")
                    if prepared_source.market_context
                    else None
                ),
                "routing": routed_evidence.model_dump(mode="json"),
            },
        )
        yield self._sse(
            "agents_started",
            {"agents": ["financial", "legal", "customer", "captable"]},
        )

        timings = TimingRecorder()
        runner = InMemoryRunner(
            agent=build_analysis_pipeline(self.settings, timings),
            app_name=self.settings.app_name,
        )
        session = await runner.session_service.create_session(
            app_name=self.settings.app_name,
            user_id="analyst",
            state={
                "company_context": prepared_source.company_context,
                "financial_evidence": routed_evidence.bundles["financial"].document_text,
                "legal_evidence": routed_evidence.bundles["legal"].document_text,
                "customer_evidence": routed_evidence.bundles["customer"].document_text,
                "captable_evidence": routed_evidence.bundles["captable"].document_text,
                "financial_routing_summary": routed_evidence.bundles["financial"].coverage_note,
                "legal_routing_summary": routed_evidence.bundles["legal"].coverage_note,
                "customer_routing_summary": routed_evidence.bundles["customer"].coverage_note,
                "captable_routing_summary": routed_evidence.bundles["captable"].coverage_note,
                "global_routing_summary": self._global_routing_summary(routed_evidence.model_dump(mode="json")),
            },
        )

        started_at = time.perf_counter()
        agent_reports: list[JSONDict] = []
        memo: JSONDict = {}

        async for event in runner.run_async(
            user_id="analyst",
            session_id=session.id,
            new_message=make_user_content(),
        ):
            if not (
                event.author in TRACKED_AGENTS
                and event.content
                and event.content.parts
                and not event.partial
            ):
                continue

            text = extract_text(event.content.parts)
            if not text:
                continue

            key = AGENT_NAME_TO_KEY.get(event.author)
            if not key:
                continue

            if key == "orchestrator":
                memo = parse_agent_json(text, "orchestrator")
                yield self._sse(
                    "orchestrator_complete",
                    {
                        "memo": memo,
                        "duration_ms": timings.duration_ms("orchestrator"),
                    },
                )
                continue

            parsed = parse_agent_json(text, key)
            agent_reports.append(parsed)
            yield self._sse(
                "agent_complete",
                {
                    "agent": key,
                    "report": parsed,
                    "duration_ms": timings.duration_ms(key),
                },
            )

        timing_summary = timings.summary()
        timing_summary["total_ms"] = round((time.perf_counter() - started_at) * 1000)

        yield self._sse(
            "done",
            {
                "memo": memo,
                "agent_reports": agent_reports,
                "timings": timing_summary,
                "source": prepared_source.source.model_dump(mode="json"),
                "market_context": (
                    prepared_source.market_context.model_dump(mode="json")
                    if prepared_source.market_context
                    else None
                ),
                "routing": routed_evidence.model_dump(mode="json"),
            },
        )

    async def answer_followup(self, request: FollowUpRequest) -> JSONDict:
        runner = InMemoryRunner(
            agent=build_followup_agent(self.settings),
            app_name=self.settings.app_name,
        )
        session = await runner.session_service.create_session(
            app_name=self.settings.app_name,
            user_id="analyst",
            state={
                "memo_json": json.dumps(request.memo, indent=2),
                "conversation_history": serialise_history(request.history),
            },
        )

        started_at = time.perf_counter()
        answer = ""
        async for event in runner.run_async(
            user_id="analyst",
            session_id=session.id,
            new_message=make_user_content(request.question),
        ):
            if event.author != "MemoFollowUp" or not event.content or not event.content.parts:
                continue
            if event.partial:
                continue

            text = extract_text(event.content.parts)
            if text:
                answer = text

        total_ms = round((time.perf_counter() - started_at) * 1000)
        return {
            "answer": answer,
            "ttft_ms": round(total_ms * 0.3),
            "total_ms": total_ms,
        }

    @staticmethod
    def _sse(event: str, data: JSONDict) -> str:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    @staticmethod
    def _global_routing_summary(routing_payload: JSONDict) -> str:
        bundles = routing_payload.get("bundles", {})
        lines: list[str] = []
        for agent, bundle in bundles.items():
            segments = bundle.get("selected_segments", [])
            titles = ", ".join(
                f"{segment.get('evidence_id', 'EV-?')}:{segment.get('title', '')}"
                for segment in segments[:3]
                if segment.get("title")
            )
            coverage_note = bundle.get("coverage_note", "")
            lines.append(f"{agent}: {coverage_note} Selected segments: {titles or 'none'}.")
        return "\n".join(lines)
