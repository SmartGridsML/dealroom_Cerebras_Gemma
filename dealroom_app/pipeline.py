from __future__ import annotations

from google.adk.agents import Agent, ParallelAgent, SequentialAgent
from google.genai.types import Content, Part

from cerebras_llm import CerebrasLlm

from .config import Settings
from .prompts import (
    ANALYSIS_USER_PROMPT,
    CAPTABLE_PROMPT,
    CUSTOMER_PROMPT,
    FINANCIAL_PROMPT,
    FOLLOWUP_PROMPT,
    LEGAL_PROMPT,
    ORCHESTRATOR_PROMPT,
    ROUTING_SUMMARY_PROMPT,
)
from .schemas import TimingRecorder


def make_llm(
    settings: Settings,
    *,
    temperature: float = 0.1,
    max_tokens: int = 800,
) -> CerebrasLlm:
    return CerebrasLlm(
        model=settings.model,
        api_key=settings.cerebras_api_key,
        base_url=settings.cerebras_base_url,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def build_analysis_pipeline(
    settings: Settings,
    timings: TimingRecorder,
) -> SequentialAgent:
    llm = make_llm(settings, temperature=0.1, max_tokens=800)
    orchestrator_llm = make_llm(settings, temperature=0.1, max_tokens=1200)

    evidence_suffix = (
        "\n\nSupplemental company context:\n{company_context}\n\n"
        "Routed evidence bundle:\n{routed_evidence}\n\n"
        "Routing summary:\n{routing_summary}"
    )

    financial = Agent(
        name="FinancialAnalyst",
        model=llm,
        instruction=FINANCIAL_PROMPT + "\n\n" + ROUTING_SUMMARY_PROMPT + evidence_suffix.format(
            company_context="{company_context}",
            routed_evidence="{financial_evidence}",
            routing_summary="{financial_routing_summary}",
        ),
        output_key="financial_report",
        before_agent_callback=timings.before_callback("financial"),
        after_agent_callback=timings.after_callback("financial"),
    )
    legal = Agent(
        name="LegalRisk",
        model=llm,
        instruction=LEGAL_PROMPT + "\n\n" + ROUTING_SUMMARY_PROMPT + evidence_suffix.format(
            company_context="{company_context}",
            routed_evidence="{legal_evidence}",
            routing_summary="{legal_routing_summary}",
        ),
        output_key="legal_report",
        before_agent_callback=timings.before_callback("legal"),
        after_agent_callback=timings.after_callback("legal"),
    )
    customer = Agent(
        name="CustomerConcentration",
        model=llm,
        instruction=CUSTOMER_PROMPT + "\n\n" + ROUTING_SUMMARY_PROMPT + evidence_suffix.format(
            company_context="{company_context}",
            routed_evidence="{customer_evidence}",
            routing_summary="{customer_routing_summary}",
        ),
        output_key="customer_report",
        before_agent_callback=timings.before_callback("customer"),
        after_agent_callback=timings.after_callback("customer"),
    )
    captable = Agent(
        name="CapTable",
        model=llm,
        instruction=CAPTABLE_PROMPT + "\n\n" + ROUTING_SUMMARY_PROMPT + evidence_suffix.format(
            company_context="{company_context}",
            routed_evidence="{captable_evidence}",
            routing_summary="{captable_routing_summary}",
        ),
        output_key="captable_report",
        before_agent_callback=timings.before_callback("captable"),
        after_agent_callback=timings.after_callback("captable"),
    )
    orchestrator = Agent(
        name="Orchestrator",
        model=orchestrator_llm,
        instruction=(
            ORCHESTRATOR_PROMPT
            + "\n\nSupplemental company context:\n{company_context}\n\n"
            + "Evidence routing summary:\n{global_routing_summary}\n\n"
            + "Financial analyst report:\n{financial_report}\n\n"
            + "Legal risk report:\n{legal_report}\n\n"
            + "Customer concentration report:\n{customer_report}\n\n"
            + "Cap table report:\n{captable_report}"
        ),
        output_key="final_memo",
        before_agent_callback=timings.before_callback("orchestrator"),
        after_agent_callback=timings.after_callback("orchestrator"),
    )

    parallel = ParallelAgent(
        name="ParallelDueDiligence",
        sub_agents=[financial, legal, customer, captable],
    )
    return SequentialAgent(name="DealRoomPipeline", sub_agents=[parallel, orchestrator])


def build_followup_agent(settings: Settings) -> Agent:
    return Agent(
        name="MemoFollowUp",
        model=make_llm(settings, temperature=0.2, max_tokens=500),
        instruction=FOLLOWUP_PROMPT,
        output_key="followup_answer",
    )


def make_user_content(text: str = ANALYSIS_USER_PROMPT) -> Content:
    return Content(role="user", parts=[Part.from_text(text=text)])
