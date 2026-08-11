"""Multi-agent RAG seeding system using a searcher-evaluator-curator loop."""

from __future__ import annotations

from dataclasses import dataclass, field

import structlog

from src.mh_research.rag import KnowledgeGraph, VectorStore

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Synthetic documents for demo/mock seeding
# ---------------------------------------------------------------------------

_SYNTHETIC_NEUROPSYCHOLOGY_DOCS = [
    (
        "neuro_doc_001",
        "tbi_cognitive_profiles",
        "Traumatic Brain Injury (TBI) Cognitive Profiles: "
        "Mild TBI typically presents with working memory deficits and slowed processing speed. "
        "Post-concussive cognitive changes commonly affect attention, memory consolidation, and "
        "executive function. Verbal abilities (crystallized intelligence) are often preserved, "
        "which helps distinguish TBI sequelae from neurodegenerative dementia.",
    ),
    (
        "neuro_doc_002",
        "mild_ncd_criteria",
        "DSM-5 Mild Neurocognitive Disorder (Mild NCD) Diagnostic Criteria: "
        "Evidence of modest cognitive decline from a previous level of performance in one or more "
        "cognitive domains (complex attention, executive function, learning/memory, language, "
        "perceptual-motor, or social cognition). The cognitive deficits do not interfere with "
        "capacity for independence in everyday activities. The deficits do not occur exclusively "
        "in the context of delirium and are not better explained by another mental disorder.",
    ),
    (
        "neuro_doc_003",
        "dsm5_neurocognitive_specifiers",
        "DSM-5 Neurocognitive Disorder Specifiers: "
        "Major and Mild NCD can be specified by etiology: Alzheimer's disease, frontotemporal "
        "lobar degeneration, Lewy body disease, vascular disease, TBI, substance/medication use, "
        "HIV infection, prion disease, Parkinson's disease, Huntington's disease, another medical "
        "condition, multiple etiologies, or unspecified. Specifiers include 'with behavioral "
        "disturbance' and severity (mild/moderate/severe for Major NCD).",
    ),
    (
        "neuro_doc_004",
        "post_concussion_confounds",
        "Post-Concussion Syndrome Confounds in Neuropsychological Assessment: "
        "Post-concussion syndrome (PCS) overlaps significantly with depression and PTSD, creating "
        "diagnostic complexity. Sleep disruption from any cause impairs processing speed and "
        "working memory independently of TBI. Symptom validity testing (SVT) and performance "
        "validity tests (PVT) are essential to rule out exaggerated or feigned cognitive deficits. "
        "Pre-morbid intellectual functioning estimated via reading/vocabulary measures (e.g., "
        "WTAR, TOPF) provides a baseline for evaluating decline.",
    ),
    (
        "neuro_doc_005",
        "wais_iv_interpretation",
        "WAIS-IV Interpretation in Clinical Neuropsychology: "
        "The WAIS-IV yields four primary index scores: Verbal Comprehension Index (VCI), "
        "Perceptual Reasoning Index (PRI), Working Memory Index (WMI), and Processing Speed "
        "Index (PSI). In TBI, characteristic profiles show depressed WMI and PSI with relatively "
        "preserved VCI, reflecting the vulnerability of fluid cognition versus crystallized ability. "
        "Significant VCI-WMI discrepancies (>15 points) suggest acquired cognitive impairment "
        "rather than longstanding premorbid differences.",
    ),
]


@dataclass
class SeedingResult:
    domain: str
    documents_added: int
    entities_added: int
    relations_added: int
    iterations_run: int
    final_eval_score: float


class RAGSeeder:
    """
    Multi-agent system for iteratively building the domain knowledge base.
    Uses a 3-agent sub-crew:
    - Searcher: identifies what information to retrieve for a given concept
    - Evaluator: scores retrieved content for domain relevance and quality
    - Curator: decides whether to add content to the knowledge store

    In mock_mode: uses pre-seeded synthetic documents without LLM calls.
    In real mode: calls the LLM to generate searcher queries and evaluator judgments.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        knowledge_graph: KnowledgeGraph,
        mock_mode: bool = True,
        model_id: str = "gpt-4o-mini",
    ):
        self._vs = vector_store
        self._kg = knowledge_graph
        self._mock_mode = mock_mode
        self._model_id = model_id

    async def seed(
        self,
        domain: str,
        source_documents: list[str],
        doc_ids: list[str],
        max_iterations: int = 3,
        normative_docs: list[str] | None = None,
    ) -> SeedingResult:
        """
        Iteratively add documents to the knowledge base.
        Each iteration: searcher identifies gaps → evaluator scores candidates → curator adds best.

        normative_docs: optional pre-formatted normative reference strings (from NORM data layer)
        that are appended to the document batch before seeding. Sourced from domain guidelines
        constants (e.g. TMT_NORMS, WAIS_IV_INTERPRETATION, DSM5_NEUROCOGNITIVE).

        In mock_mode: skip LLM calls, add all documents directly, return SeedingResult.
        """
        if normative_docs:
            norm_ids = [f"norm_{i}" for i in range(len(normative_docs))]
            source_documents = source_documents + normative_docs
            doc_ids = doc_ids + norm_ids

        if self._mock_mode:
            return await self._seed_mock(domain, source_documents, doc_ids)
        return await self._seed_real(domain, source_documents, doc_ids, max_iterations)

    async def _seed_mock(
        self,
        domain: str,
        source_documents: list[str],
        doc_ids: list[str],
    ) -> SeedingResult:
        """Mock mode: add all documents directly without LLM evaluation."""
        metadatas = [
            {"domain": domain, "source": "normative_reference" if did.startswith("norm_") else "mock"}
            for did in doc_ids
        ]
        self._vs.add_documents(domain, source_documents, doc_ids, metadatas)
        logger.info("rag_seeder_mock", domain=domain, documents=len(source_documents))
        return SeedingResult(
            domain=domain,
            documents_added=len(source_documents),
            entities_added=0,
            relations_added=0,
            iterations_run=1,
            final_eval_score=1.0,
        )

    async def _seed_real(
        self,
        domain: str,
        source_documents: list[str],
        doc_ids: list[str],
        max_iterations: int,
    ) -> SeedingResult:
        """Real mode: run searcher → evaluator → curator loop."""
        docs_added = 0
        current_concepts: list[str] = []
        final_score = 0.0

        for iteration in range(max_iterations):
            logger.info("rag_seed_iteration", iteration=iteration + 1, domain=domain)

            # Searcher: identify gaps
            gap_queries = await self._searcher_identify_gaps(domain, current_concepts)

            # Evaluator + Curator: score and selectively add candidate docs
            for doc, doc_id in zip(source_documents, doc_ids):
                score = await self._evaluator_score(doc, domain)
                should_add = await self._curator_decide(doc, score)
                if should_add:
                    self._vs.add_documents(
                        domain, [doc], [doc_id], [{"domain": domain, "iteration": iteration}]
                    )
                    docs_added += 1
                    current_concepts.extend(gap_queries[:2])
                    final_score = score

        return SeedingResult(
            domain=domain,
            documents_added=docs_added,
            entities_added=0,
            relations_added=0,
            iterations_run=max_iterations,
            final_eval_score=final_score,
        )

    async def _searcher_identify_gaps(self, domain: str, current_concepts: list[str]) -> list[str]:
        """Ask searcher agent: 'Given these concepts are covered, what's missing?'"""
        prompt = (
            f"Domain: {domain}\n"
            f"Concepts already covered: {', '.join(current_concepts) if current_concepts else 'none'}\n"
            "List 3 important concepts NOT yet covered that should be added to the knowledge base. "
            "Return one concept per line."
        )
        response = await self._llm_call(prompt)
        gaps = [line.strip() for line in response.splitlines() if line.strip()]
        logger.debug("searcher_gaps", domain=domain, gaps=gaps)
        return gaps

    async def _evaluator_score(self, document: str, domain: str) -> float:
        """Ask evaluator agent: 'Rate this document's domain relevance 0-1.'"""
        prompt = (
            f"Domain: {domain}\n"
            f"Document:\n{document[:500]}\n\n"
            "Rate this document's relevance and quality for clinical training in the domain. "
            "Return only a single float between 0.0 and 1.0."
        )
        response = await self._llm_call(prompt)
        try:
            score = float(response.strip().split()[0])
            return max(0.0, min(1.0, score))
        except (ValueError, IndexError):
            logger.warning("evaluator_parse_error", response=response[:100])
            return 0.5

    async def _curator_decide(self, document: str, score: float, threshold: float = 0.6) -> bool:
        """Curator decides to add based on score threshold."""
        return score >= threshold

    async def _llm_call(self, prompt: str) -> str:
        """Make a simple LLM call using the configured model."""
        try:
            import openai
            client = openai.AsyncOpenAI()
            response = await client.chat.completions.create(
                model=self._model_id,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=256,
                temperature=0.3,
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            # Returning "" made a total API failure indistinguishable from the curator
            # declining every document: seeding "succeeded" with an empty knowledge
            # base and the run carried on against a KB that was never populated.
            logger.error("rag_seeder_llm_call_failed", error=str(e))
            raise RuntimeError(
                f"RAG seeding LLM call failed: {e}. Re-run with --no-curate to ingest "
                f"the corpus directly without LLM calls."
            ) from e

    def seed_synthetic_demo(self, domain: str = "neuropsychology") -> None:
        """
        Seed with synthetic clinical documents for demo mode.
        Must add >=5 documents to VectorStore and seed_neuropsychology_base() on KnowledgeGraph.
        These 5 documents cover: TBI cognitive profiles, mild NCD criteria,
        DSM-5 neurocognitive disorder specifiers, post-concussion confounds, WAIS-IV interpretation.
        """
        doc_ids = [d[0] for d in _SYNTHETIC_NEUROPSYCHOLOGY_DOCS]
        texts = [d[2] for d in _SYNTHETIC_NEUROPSYCHOLOGY_DOCS]
        metadatas = [{"domain": domain, "topic": d[1], "source": "synthetic_demo"}
                     for d in _SYNTHETIC_NEUROPSYCHOLOGY_DOCS]

        self._vs.add_documents(domain, texts, doc_ids, metadatas)
        self._kg.seed_neuropsychology_base()

        logger.info(
            "rag_seeder_synthetic_demo",
            domain=domain,
            docs_added=len(doc_ids),
            kg_nodes=self._kg.node_count(),
        )
