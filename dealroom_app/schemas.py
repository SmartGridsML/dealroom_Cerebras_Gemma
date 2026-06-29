from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

JSONDict = dict[str, Any]


class FollowUpRequest(BaseModel):
    question: str
    memo: JSONDict
    history: list[JSONDict] = Field(default_factory=list)


class PublicCompanyRequest(BaseModel):
    ticker: str
    form: str = "10-K"
    include_live_data: bool = True


class AnalysisSourceMetadata(BaseModel):
    mode: str
    title: str
    subtitle: str
    status_message: str
    live_context: str
    pages: int | None = None
    ticker: str | None = None
    company_name: str | None = None
    form: str | None = None
    filing_date: str | None = None
    filing_url: str | None = None
    excerpt_labels: list[str] = Field(default_factory=list)


class MarketQuote(BaseModel):
    current: float | None = None
    change: float | None = None
    percent_change: float | None = None
    high: float | None = None
    low: float | None = None
    open: float | None = None
    previous_close: float | None = None


class MarketProfile(BaseModel):
    name: str | None = None
    exchange: str | None = None
    industry: str | None = None
    market_cap_m: float | None = None
    country: str | None = None
    weburl: str | None = None


class MarketHeadline(BaseModel):
    headline: str = ""
    source: str = ""
    url: str = ""
    summary: str = ""
    datetime: int | None = None


class MarketContext(BaseModel):
    provider: str
    quote: MarketQuote
    profile: MarketProfile
    news: list[MarketHeadline] = Field(default_factory=list)


class EvidenceProvenance(BaseModel):
    source_type: str
    label: str
    pages: list[int] = Field(default_factory=list)
    section: str | None = None
    char_range: str | None = None


class SourceSegment(BaseModel):
    title: str
    text: str
    ordinal: int
    provenance: EvidenceProvenance


class RoutedSegment(BaseModel):
    evidence_id: str
    title: str
    score: int
    matched_terms: list[str] = Field(default_factory=list)
    provenance: EvidenceProvenance
    excerpt: str = ""


class AgentEvidenceBundle(BaseModel):
    agent: str
    document_text: str
    selected_segments: list[RoutedSegment] = Field(default_factory=list)
    coverage_note: str = ""
    fallback_used: bool = False


class RoutedEvidenceSet(BaseModel):
    bundles: dict[str, AgentEvidenceBundle]


@dataclass(slots=True)
class PreparedSource:
    document_text: str
    source: AnalysisSourceMetadata
    company_context: str
    segments: list[SourceSegment] = field(default_factory=list)
    market_context: MarketContext | None = None
    routed_evidence: RoutedEvidenceSet | None = None


@dataclass(slots=True)
class TimingRecorder:
    measurements: dict[str, float | int] = field(default_factory=dict)

    def before_callback(self, name: str):
        def callback(**kwargs):
            self.measurements[f"{name}_start"] = time.perf_counter()
            return None

        return callback

    def after_callback(self, name: str):
        def callback(**kwargs):
            start = self.measurements.get(f"{name}_start", time.perf_counter())
            self.measurements[f"{name}_ms"] = round((time.perf_counter() - start) * 1000)
            return None

        return callback

    def duration_ms(self, name: str) -> int:
        value = self.measurements.get(f"{name}_ms", 0)
        return int(value) if isinstance(value, (int, float)) else 0

    def summary(self) -> JSONDict:
        return {
            "parallel_agents_ms": max(
                self.duration_ms("financial"),
                self.duration_ms("legal"),
                self.duration_ms("customer"),
                self.duration_ms("captable"),
            ),
            "orchestrator_ms": self.duration_ms("orchestrator"),
            "per_agent_ttft_ms": {
                "financial": self.duration_ms("financial"),
                "legal": self.duration_ms("legal"),
                "customer": self.duration_ms("customer"),
                "captable": self.duration_ms("captable"),
            },
        }
