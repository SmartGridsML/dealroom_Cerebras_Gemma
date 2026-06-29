from __future__ import annotations

import re
from dataclasses import dataclass

from .schemas import AgentEvidenceBundle, RoutedEvidenceSet, RoutedSegment, SourceSegment


@dataclass(frozen=True, slots=True)
class PatternRule:
    label: str
    pattern: str
    weight: int


ROUTING_RULES: dict[str, list[PatternRule]] = {
    "financial": [
        PatternRule("revenue", r"\brevenue\b|\barr\b|\bmrr\b", 4),
        PatternRule("margin", r"\bgross margin\b|\bgross profit\b", 4),
        PatternRule("profitability", r"\bebitda\b|\boperating loss\b|\bnet loss\b", 4),
        PatternRule("cash", r"\bburn\b|\brunway\b|\bcash\b|\bcash flow\b", 3),
        PatternRule("auditor", r"\baudit\b|\bqualified opinion\b|\brestatement\b", 5),
        PatternRule("deferred revenue", r"\bdeferred revenue\b|\brevenue recognition\b", 4),
    ],
    "legal": [
        PatternRule("ip", r"\bip assignment\b|\bintellectual property\b|\bpatent\b|\btrademark\b", 5),
        PatternRule("litigation", r"\blitigation\b|\blegal proceedings\b|\bclaim\b|\bdispute\b", 5),
        PatternRule("change of control", r"\bchange[- ]of[- ]control\b|\bacquisition\b", 4),
        PatternRule("employment", r"\bemployment agreement\b|\bnon-compete\b|\bconfidentiality\b", 4),
        PatternRule("privacy", r"\bgdpr\b|\bccpa\b|\bprivacy\b|\bdata protection\b", 3),
        PatternRule("contract", r"\btermination\b|\bmaterial agreement\b|\brepresentation\b|\bwarranty\b", 3),
    ],
    "customer": [
        PatternRule("concentration", r"\bcustomer concentration\b|\btop customer\b|\bmajor customers?\b", 5),
        PatternRule("retention", r"\bnrr\b|\bnet revenue retention\b|\bretention\b", 4),
        PatternRule("churn", r"\bchurn\b|\bcancel(?:led|ation)?\b", 4),
        PatternRule("contracts", r"\bcontract length\b|\brenewal\b|\bbookings\b", 3),
        PatternRule("payments", r"\boverdue\b|\bar aging\b|\bpayment plan\b", 3),
        PatternRule("channel", r"\bchannel partner\b|\bdistribution\b|\breseller\b", 3),
    ],
    "captable": [
        PatternRule("preferred", r"\bpreferred stock\b|\bparticipating preferred\b|\bliquidation preference\b", 5),
        PatternRule("anti-dilution", r"\banti-dilution\b|\bfull ratchet\b|\bweighted average\b", 5),
        PatternRule("founders", r"\bfounder vesting\b|\bvesting\b|\bcliff\b", 4),
        PatternRule("options", r"\boption pool\b|\bstock option\b|\boption grant\b", 4),
        PatternRule("safe", r"\bsafe\b|\bconvertible note\b|\bvaluation cap\b|\bdiscount\b", 5),
        PatternRule("control", r"\bsupervoting\b|\bblocking rights\b|\bdown round\b", 4),
    ],
}

DEFAULT_SEGMENT_LIMIT = 5
DEFAULT_SEGMENT_CHARS = 3500


class EvidenceRoutingService:
    def route(self, segments: list[SourceSegment]) -> RoutedEvidenceSet:
        bundles = {
            agent: self._build_bundle(agent, segments)
            for agent in ROUTING_RULES
        }
        return RoutedEvidenceSet(bundles=bundles)

    def _build_bundle(self, agent: str, segments: list[SourceSegment]) -> AgentEvidenceBundle:
        scored_segments: list[tuple[int, int, SourceSegment, list[str]]] = []
        rules = ROUTING_RULES[agent]

        for segment in segments:
            score, matched_terms = self._score_segment(segment, rules)
            scored_segments.append((score, segment.ordinal, segment, matched_terms))

        positive_segments = [item for item in scored_segments if item[0] > 0]
        positive_segments.sort(key=lambda item: (-item[0], item[1]))

        fallback_used = False
        selected = positive_segments[:DEFAULT_SEGMENT_LIMIT]
        if not selected:
            fallback_used = True
            selected = scored_segments[: min(DEFAULT_SEGMENT_LIMIT, len(scored_segments))]

        selected.sort(key=lambda item: item[1])
        bundle_segments = [
            RoutedSegment(
                evidence_id=self._evidence_id(agent, index),
                title=segment.title,
                score=score,
                matched_terms=matched_terms,
                provenance=segment.provenance,
                excerpt=segment.text[:320].strip(),
            )
            for index, (score, _, segment, matched_terms) in enumerate(selected, start=1)
        ]

        coverage_note = self._coverage_note(agent, bundle_segments, fallback_used)
        document_text = self._render_bundle_text(agent, selected, bundle_segments, coverage_note)

        return AgentEvidenceBundle(
            agent=agent,
            document_text=document_text,
            selected_segments=bundle_segments,
            coverage_note=coverage_note,
            fallback_used=fallback_used,
        )

    def _score_segment(
        self,
        segment: SourceSegment,
        rules: list[PatternRule],
    ) -> tuple[int, list[str]]:
        title_text = f"{segment.title}\n{segment.text}"
        total = 0
        matched_terms: list[str] = []

        for rule in rules:
            if re.search(rule.pattern, title_text, flags=re.IGNORECASE):
                occurrences = len(re.findall(rule.pattern, title_text, flags=re.IGNORECASE))
                total += rule.weight * min(occurrences, 3)
                matched_terms.append(rule.label)

        if segment.ordinal == 0:
            total += 1
        return total, matched_terms

    def _render_bundle_text(
        self,
        agent: str,
        selected: list[tuple[int, int, SourceSegment, list[str]]],
        bundle_segments: list[RoutedSegment],
        coverage_note: str,
    ) -> str:
        parts = [
            f"Routed evidence bundle for {agent} agent.",
            coverage_note,
            "",
        ]
        for routed_segment, (score, _, segment, matched_terms) in zip(bundle_segments, selected, strict=False):
            provenance_text = self._provenance_text(routed_segment)
            parts.append(
                f"--- EVIDENCE {routed_segment.evidence_id} | {segment.title} | "
                f"score={score} | matched={', '.join(matched_terms) if matched_terms else 'fallback'} | "
                f"provenance={provenance_text} ---"
            )
            parts.append(segment.text[:DEFAULT_SEGMENT_CHARS].strip())
            parts.append("")
        return "\n".join(parts).strip()

    def _coverage_note(
        self,
        agent: str,
        segments: list[RoutedSegment],
        fallback_used: bool,
    ) -> str:
        if fallback_used:
            return (
                f"No strong {agent} evidence markers were found. "
                "Fallback segments were selected from the overall document."
            )
        labels = ", ".join(segment.title for segment in segments[:3])
        return f"Selected the highest-signal segments for {agent}: {labels}."

    def _evidence_id(self, agent: str, ordinal: int) -> str:
        return f"{agent[:3].upper()}-{ordinal}"

    def _provenance_text(self, segment: RoutedSegment) -> str:
        provenance = segment.provenance
        parts = [provenance.label]
        if provenance.pages:
            parts.append("pages " + ",".join(str(page) for page in provenance.pages))
        if provenance.section:
            parts.append("section " + provenance.section)
        if provenance.char_range:
            parts.append("chars " + provenance.char_range)
        return " | ".join(parts)
