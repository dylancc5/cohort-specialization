"""Baseline 1: Standard RAG — vector retrieval + single GPT-4 generation."""

from __future__ import annotations

import time

from src.mh_research.config.models import PipelineConfig
from src.mh_research.config.types import (
    AgentDraft,
    AgentVote,
    ChatMessage,
    ConsensusResult,
    DomainCase,
    PipelineOutput,
)
from src.mh_research.models import BaseLLMClient
from src.mh_research.rag import VectorStore


class RAGOnlyBaseline:
    """Baseline 1: Standard RAG — vector retrieval + single GPT-4 generation.

    No fine-tuning, no multi-agent, no graph RAG.
    Uses only vector similarity search from the same ChromaDB collection.
    """

    name = "rag_only"

    def __init__(self, config: PipelineConfig, vector_store: VectorStore, llm_client: BaseLLMClient):
        self._config = config
        self._vs = vector_store
        self._llm = llm_client

    async def run_case(self, case: DomainCase) -> PipelineOutput:
        """Run the RAG-only baseline on a single case.

        1. Query vector store for top-5 relevant chunks
        2. Build prompt: system=domain_expert, user=retrieved_context + case
        3. Single LLM call to generate report
        4. Wrap in PipelineOutput with stub ConsensusResult (agreement=1.0, rounds=1)
        """
        start = time.monotonic()

        # Retrieve top-5 chunks
        docs, doc_ids, _ = self._vs.query(
            domain=case.domain,
            query_text=case.raw_input,
            top_k=self._config.rag.top_k,
        )

        messages = self._build_prompt(case, docs)
        response = await self._llm.complete(messages)

        elapsed_ms = (time.monotonic() - start) * 1000.0

        draft = AgentDraft(
            agent_id=self._llm.model_name,
            agent_role="rag_only_baseline",
            round_number=1,
            content=response.content,
            reasoning_trace=["Retrieved context from vector store", "Generated report with single LLM call"],
            confidence=0.7,
        )
        vote = AgentVote(
            agent_id=self._llm.model_name,
            vote_weight=1.0,
            position=response.content[:200],
            confidence=0.7,
            supporting_arguments=["RAG context provided"],
            dissenting_arguments=[],
        )
        consensus = ConsensusResult(
            reached=True,
            agreement_score=1.0,
            rounds_taken=1,
            stability_score=1.0,
            final_draft=draft,
            all_votes=[vote],
            requires_escalation=False,
        )

        report = _parse_report_sections(response.content)

        return PipelineOutput(
            case_id=case.case_id,
            domain=case.domain,
            report=report,
            consensus=consensus,
            confidence=0.7,
            processing_time_ms=elapsed_ms,
        )

    def _build_prompt(self, case: DomainCase, retrieved_chunks: list[str]) -> list[ChatMessage]:
        """Build the RAG prompt with retrieved context."""
        context_text = "\n\n---\n\n".join(retrieved_chunks) if retrieved_chunks else "No relevant context found."
        return [
            ChatMessage(
                role="system",
                content=(
                    "You are an expert neuropsychologist. Using the retrieved clinical guidelines and "
                    "reference cases below, provide a complete neuropsychological evaluation report.\n\n"
                    "Retrieved Context:\n" + context_text
                ),
            ),
            ChatMessage(
                role="user",
                content=(
                    "Please analyze the following case and generate a complete 11-section "
                    "neuropsychological evaluation report:\n\n" + case.raw_input
                ),
            ),
        ]


def _parse_report_sections(text: str) -> dict:
    """Best-effort parse of LLM-generated report into standard sections."""
    import re

    section_map = {
        "referral_reason": ["reason for referral", "referral reason"],
        "background_history": ["background", "history", "background history"],
        "behavioral_observations": ["behavioral observation", "behavioural observation"],
        "tests_administered": ["tests administered", "assessment instruments"],
        "cognitive_functioning": ["cognitive functioning", "cognitive performance"],
        "memory_functioning": ["memory functioning", "memory performance"],
        "language_functioning": ["language functioning", "language performance"],
        "attention_executive": ["attention", "executive functioning"],
        "emotional_behavioral": ["emotional", "behavioral functioning"],
        "diagnostic_impressions": ["diagnostic impression", "diagnosis"],
        "recommendations": ["recommendation"],
    }

    report: dict = {
        "primary_diagnosis": "",
        "dsm5_codes": [],
    }

    # Extract DSM-5 codes from full text
    codes = re.findall(r"\b[A-Z]?\d{2,3}\.\d{1,2}\b", text)
    report["dsm5_codes"] = list(dict.fromkeys(codes))  # deduplicate preserving order

    # Split text into lines to find section headers
    lines = text.split("\n")
    current_section = None
    section_content: dict[str, list[str]] = {}

    for line in lines:
        line_lower = line.lower().strip()
        matched = None
        for section_key, keywords in section_map.items():
            if any(kw in line_lower for kw in keywords):
                matched = section_key
                break
        if matched:
            current_section = matched
            section_content[current_section] = []
        elif current_section:
            section_content[current_section].append(line)

    for key, content_lines in section_content.items():
        content = "\n".join(content_lines).strip()
        report[key] = {"content": content, "citations": [], "confidence": 0.7}

    # Fill missing sections with empty content
    for key in section_map:
        if key not in report:
            report[key] = {"content": "", "citations": [], "confidence": 0.5}

    # Extract primary diagnosis from diagnostic impressions
    diag = report.get("diagnostic_impressions", {})
    if isinstance(diag, dict):
        diag_text = diag.get("content", "")
        if diag_text:
            # Use first sentence as primary diagnosis
            first_sentence = diag_text.split(".")[0].strip()
            report["primary_diagnosis"] = first_sentence

    return report
