# Agent Task: Evaluation Harness & Baselines
**Wave 3 — Depends on: 01 (config+types), 02 (LLM clients), 03 (RAG layer). Run after Wave 2 completes.**

---

## Your Job

Implement the **evaluation harness and 4 baseline systems** for the research comparison. This is how the paper's claims are validated — by running the full pipeline alongside 4 single-technique baselines and comparing across standardized metrics.

---

## Project Context

**Research claim being validated:** The multi-agent specialization pipeline (PEFT + Graph RAG + consensus) outperforms each single-technique baseline on diagnostic accuracy, report completeness, hallucination rate, and consensus stability.

**4 Baselines:**
1. **RAG-only:** Vector retrieval + single GPT-4 call, no fine-tuning, no multi-agent
2. **Fine-tuning only:** Fine-tuned GPT-3.5-turbo without RAG (stub the fine-tuning; use a mock "trained" model)
3. **Prompt engineering:** Zero-shot + few-shot GPT-4 with carefully crafted domain system prompts
4. **Chain-of-Thought:** Single GPT-4 with explicit CoT + 3-sample self-consistency voting

**Working directory:** `/Users/kittenoverlord/projects/mh-agentic-research`

**Package root:** `src/mh_research/`

---

## Dependencies (these will exist when this runs)

```python
from src.mh_research.config.models import PipelineConfig
from src.mh_research.config.types import DomainCase, PipelineOutput, AgentDraft, ConsensusResult
from src.mh_research.models import BaseLLMClient, ModelRegistry
from src.mh_research.rag import VectorStore, GraphRAG
```

---

## Files to Create

### 1. `src/mh_research/evaluation/metrics.py`

All evaluation metric functions. Pure functions — no side effects, no LLM calls.

```python
from src.mh_research.config.types import PipelineOutput, AgentDraft, AgentVote

def diagnostic_accuracy(output: PipelineOutput, ground_truth: dict) -> float:
    """
    Compare the pipeline's primary diagnosis against ground truth.
    Scoring:
    - 1.0: exact DSM-5 code match
    - 0.75: correct disorder category but wrong specifier
    - 0.5: correct broad category (neurocognitive vs psychiatric vs normal)
    - 0.0: incorrect category

    ground_truth expects: {"dsm5_code": "331.83", "diagnosis": "...", "category": "neurocognitive"}
    """

def report_completeness(output: PipelineOutput, required_sections: list[str]) -> float:
    """
    Fraction of required report sections present with >= 50 words.
    output.report is a dict with section_name -> {content: str} or content string.
    """

def guideline_adherence(output: PipelineOutput, guidelines: dict) -> float:
    """
    Score how well the report adheres to clinical guidelines:
    - Does it cite DSM-5 codes? (0.25)
    - Does it reference specific test scores with percentiles? (0.25)
    - Does it address confounding factors? (0.25)
    - Does it provide actionable recommendations? (0.25)
    Returns weighted sum 0–1.
    """

def hallucination_rate(output: PipelineOutput, reference_data: dict) -> float:
    """
    Estimate proportion of cited facts that are NOT in the original case data.
    Extracts all test score references from the report text.
    Checks each against reference_data (the original case's structured_data.test_scores).
    Returns: fabricated_claims / total_claims (lower is better).
    """

def explainability_quality(output: PipelineOutput) -> float:
    """
    Score the quality of the reasoning trace:
    - Are there >= 3 reasoning steps? (0.25)
    - Does each step cite specific evidence? (0.25)
    - Is there a clear logical chain from evidence to conclusion? (0.25)
    - Are citations to test scores present? (0.25)
    Returns weighted sum 0–1.
    """

def consensus_stability(output: PipelineOutput) -> float:
    """
    Return the stability_score from the consensus result (0–1).
    For baselines that don't have a ConsensusResult, return 0.0.
    """

def compute_all_metrics(
    output: PipelineOutput,
    ground_truth: dict,
    required_sections: list[str] | None = None,
    guidelines: dict | None = None,
) -> "MetricsResult":
    """Compute all metrics and return a MetricsResult."""

class MetricsResult(BaseModel):
    diagnostic_accuracy: float
    report_completeness: float
    guideline_adherence: float
    hallucination_rate: float
    explainability_quality: float
    consensus_stability: float
    overall_score: float    # weighted composite

    @property
    def summary(self) -> dict[str, float]:
        return self.model_dump()

    def __str__(self) -> str:
        lines = ["=== Evaluation Metrics ==="]
        for k, v in self.summary.items():
            if k != "overall_score":
                lines.append(f"  {k}: {v:.3f}")
        lines.append(f"  OVERALL: {self.overall_score:.3f}")
        return "\n".join(lines)
```

### 2. `src/mh_research/evaluation/baselines/rag_only.py`

```python
class RAGOnlyBaseline:
    """
    Baseline 1: Standard RAG — vector retrieval + single GPT-4 generation.
    No fine-tuning, no multi-agent, no graph RAG.
    Uses only vector similarity search from the same ChromaDB collection.
    """

    name = "rag_only"

    def __init__(self, config: PipelineConfig, vector_store: VectorStore, llm_client: BaseLLMClient):
        self._config = config
        self._vs = vector_store
        self._llm = llm_client

    async def run_case(self, case: DomainCase) -> PipelineOutput:
        """
        1. Query vector store for top-5 relevant chunks
        2. Build prompt: system=domain_expert, user=retrieved_context + case
        3. Single LLM call to generate report
        4. Wrap in PipelineOutput with stub ConsensusResult (agreement=1.0, rounds=1)
        """

    def _build_prompt(self, case: DomainCase, retrieved_chunks: list[str]) -> list[ChatMessage]:
        """Build the RAG prompt with retrieved context."""
```

### 3. `src/mh_research/evaluation/baselines/finetune_only.py`

```python
class FinetuneOnlyBaseline:
    """
    Baseline 2: Fine-tuning only — domain-adapted GPT-3.5-turbo without RAG.
    The fine-tuning step is stubbed (uses mock_mode or a pre-recorded checkpoint).
    In mock_mode: uses MockLLMClient with baseline-specific scripted responses.
    """

    name = "finetune_only"

    def __init__(self, config: PipelineConfig, llm_client: BaseLLMClient):
        self._config = config
        self._llm = llm_client   # Should be fine-tuned GPT-3.5 in real mode

    async def run_case(self, case: DomainCase) -> PipelineOutput:
        """
        Single LLM call with no RAG context.
        Only the model's fine-tuned parameters provide domain knowledge.
        """
```

### 4. `src/mh_research/evaluation/baselines/prompt_eng.py`

```python
class PromptEngineeringBaseline:
    """
    Baseline 3: Prompt engineering — zero-shot and few-shot GPT-4.
    Two variants: zero-shot (no examples) and few-shot (2-3 worked examples in prompt).
    """

    name = "prompt_engineering"

    ZERO_SHOT_SYSTEM = """You are an expert neuropsychologist. Analyze the following case and provide a complete neuropsychological evaluation report with the following sections:
1. Reason for Referral, 2. Background History, 3. Behavioral Observations, 4. Tests Administered, 5. Cognitive Functioning, 6. Memory Functioning, 7. Language Functioning, 8. Attention and Executive Functioning, 9. Emotional/Behavioral Functioning, 10. Diagnostic Impressions, 11. Recommendations.

Cite specific test scores with percentiles. Apply DSM-5-TR criteria explicitly."""

    def __init__(self, config: PipelineConfig, llm_client: BaseLLMClient, variant: str = "zero_shot"):
        """variant: "zero_shot" or "few_shot" """
        self._config = config
        self._llm = llm_client
        self._variant = variant

    async def run_case(self, case: DomainCase) -> PipelineOutput:
        """Generate report with carefully engineered prompt, no RAG."""

    def _build_few_shot_examples(self) -> str:
        """Return 1-2 abbreviated worked examples as few-shot demonstrations."""
```

### 5. `src/mh_research/evaluation/baselines/cot_baseline.py`

```python
class ChainOfThoughtBaseline:
    """
    Baseline 4: Single-model CoT with self-consistency.
    Runs GPT-4 with explicit chain-of-thought prompt 3 times, then majority votes.
    """

    name = "chain_of_thought"

    COT_SYSTEM = """You are an expert neuropsychologist. Think step-by-step before reaching your conclusion.

Before providing your final report, work through the following steps:
Step 1: List all cognitive domains and their test scores
Step 2: Classify each score (Average/Low Average/Borderline/etc.)
Step 3: Identify the pattern of deficits
Step 4: Consider confounding factors
Step 5: Apply DSM-5 criteria
Step 6: Formulate diagnosis and recommendations

Then provide your complete 11-section report."""

    def __init__(self, config: PipelineConfig, llm_client: BaseLLMClient, n_samples: int = 3):
        self._config = config
        self._llm = llm_client
        self._n_samples = n_samples

    async def run_case(self, case: DomainCase) -> PipelineOutput:
        """
        Run n_samples CoT completions, then majority vote on diagnosis.
        Use the highest-confidence sample as the final report.
        """

    async def _single_cot_completion(self, case: DomainCase) -> str:
        """One CoT completion."""

    def _majority_vote_diagnosis(self, completions: list[str]) -> str:
        """Extract and majority-vote on the diagnostic impression from n completions."""
```

### 6. `src/mh_research/evaluation/harness.py`

The main evaluation orchestrator.

```python
class EvaluationHarness:
    """
    Runs all 4 baselines + full pipeline on the same test cases and compares results.
    Logs all runs to Weights & Biases.
    """

    def __init__(
        self,
        config: PipelineConfig,
        vector_store: VectorStore,
        registry: ModelRegistry,
        use_wandb: bool = False,
    ):
        gpt4_client = registry.get_client("gpt4")
        self._baselines: list = [
            RAGOnlyBaseline(config, vector_store, gpt4_client),
            FinetuneOnlyBaseline(config, gpt4_client),
            PromptEngineeringBaseline(config, gpt4_client, variant="zero_shot"),
            ChainOfThoughtBaseline(config, gpt4_client),
        ]
        self._use_wandb = use_wandb

    async def run(
        self,
        test_cases: list[DomainCase],
        ground_truths: list[dict],
        pipeline_runner: Any | None = None,  # PipelineRunner (optional — can eval baselines only)
    ) -> "ComparisonReport":
        """
        Run all systems on all test cases.
        Returns ComparisonReport with per-system metrics.
        """
        results: dict[str, list[MetricsResult]] = {}

        for baseline in self._baselines:
            system_results = []
            for case, gt in zip(test_cases, ground_truths):
                output = await baseline.run_case(case)
                metrics = compute_all_metrics(output, gt)
                system_results.append(metrics)
                if self._use_wandb:
                    self._log_to_wandb(baseline.name, case.case_id, metrics)
            results[baseline.name] = system_results

        if pipeline_runner:
            pipeline_results = []
            for case, gt in zip(test_cases, ground_truths):
                output = await pipeline_runner.run(case)
                metrics = compute_all_metrics(output, gt)
                pipeline_results.append(metrics)
                if self._use_wandb:
                    self._log_to_wandb("full_pipeline", case.case_id, metrics)
            results["full_pipeline"] = pipeline_results

        return ComparisonReport(results=results, system_names=list(results.keys()))

    def _log_to_wandb(self, system_name: str, case_id: str, metrics: MetricsResult) -> None:
        """Log metrics to W&B if available."""
        try:
            import wandb
            wandb.log({f"{system_name}/{k}": v for k, v in metrics.summary.items()})
        except ImportError:
            pass


class ComparisonReport(BaseModel):
    results: dict[str, list[MetricsResult]]
    system_names: list[str]

    def to_dataframe(self) -> "pd.DataFrame":
        """Return a Pandas DataFrame: rows=systems, columns=metrics (mean over test cases)."""
        import pandas as pd
        rows = []
        for system in self.system_names:
            metrics_list = self.results[system]
            if not metrics_list:
                continue
            avg = {
                k: sum(getattr(m, k) for m in metrics_list) / len(metrics_list)
                for k in MetricsResult.model_fields
            }
            avg["system"] = system
            rows.append(avg)
        return pd.DataFrame(rows).set_index("system")

    def print_table(self) -> None:
        """Print a formatted comparison table to stdout."""
        try:
            df = self.to_dataframe()
            print("\n=== EVALUATION RESULTS ===")
            print(df.to_string(float_format="{:.3f}".format))
        except Exception as e:
            print(f"Could not format table: {e}")
            for system, metrics_list in self.results.items():
                print(f"\n{system}:")
                for m in metrics_list:
                    print(f"  {m}")
```

### 7. `src/mh_research/evaluation/benchmarks/healthbench.py`

```python
class HealthBenchAdapter:
    """
    Adapter for OpenAI HealthBench evaluation format.
    Downloads and formats HealthBench evaluation cases for use in EvaluationHarness.
    """

    DATASET_URL = "https://github.com/openai/healthbench"  # informational

    def load_cases(self, split: str = "test", max_cases: int = 50) -> list[DomainCase]:
        """
        Load HealthBench cases and convert to DomainCase format.
        NOTE: Requires downloading the dataset. Raises FileNotFoundError if not present.
        Data location: data/benchmarks/healthbench/
        """
        data_path = Path("data/benchmarks/healthbench")
        if not data_path.exists():
            raise FileNotFoundError(
                "HealthBench data not found. Download from https://github.com/openai/healthbench "
                "and place in data/benchmarks/healthbench/"
            )
        # Parse and convert...

    def convert_to_domain_case(self, hb_case: dict) -> DomainCase:
        """Convert a HealthBench case dict to DomainCase."""
```

### 8. `src/mh_research/evaluation/benchmarks/ehrshot.py` and `medalign.py`

```python
# Both follow the same stub pattern:

class EHRSHOTAdapter:
    """STUB: EHRSHOT adapter. Requires dataset download."""

    def load_cases(self, *args, **kwargs):
        raise NotImplementedError(
            "EHRSHOT dataset requires download and preprocessing. "
            "See: https://huggingface.co/datasets/StanfordShahLab/ehrshot-benchmark"
        )

class MedAlignAdapter:
    """STUB: MedAlign adapter. Requires dataset download."""

    def load_cases(self, *args, **kwargs):
        raise NotImplementedError(
            "MedAlign dataset requires download and preprocessing. "
            "See: https://github.com/som-shahlab/medalign"
        )
```

### 9. `src/mh_research/evaluation/reporter.py`

```python
class ResultsReporter:
    """Save evaluation results and generate formatted outputs."""

    def __init__(self, output_dir: str = "results"):
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def save(self, report: ComparisonReport, run_name: str = "eval") -> Path:
        """Save report as JSON + CSV to output_dir."""

    def print_summary(self, report: ComparisonReport) -> None:
        """Print formatted comparison table with Rich library."""

    def log_to_wandb(self, report: ComparisonReport, run_name: str = "eval") -> None:
        """Log all metrics to W&B as a summary table."""
```

---

## Verification

```bash
cd /Users/kittenoverlord/projects/mh-agentic-research
python -c "
import asyncio
from src.mh_research.config.types import PipelineOutput, AgentDraft, ConsensusResult, AgentVote, DomainCase
from src.mh_research.evaluation.metrics import compute_all_metrics, diagnostic_accuracy, report_completeness, hallucination_rate

# Build a mock PipelineOutput
draft = AgentDraft(
    agent_id='gpt4', agent_role='analytical_reasoner', round_number=2,
    content='WMI=92 (30th pct). PSI=88 (21st pct). Mild NCD (DSM-5 331.83) following TBI.',
    reasoning_trace=['1. Score review', '2. DSM-5 criteria', '3. Diagnosis'],
    confidence=0.87,
)
vote = AgentVote(agent_id='gpt4', vote_weight=0.2, position='Mild NCD 331.83', confidence=0.87,
                 supporting_arguments=['WMI deficit', 'PSI deficit'], dissenting_arguments=[])
consensus = ConsensusResult(reached=True, agreement_score=0.87, rounds_taken=2,
                            stability_score=0.8, final_draft=draft, all_votes=[vote],
                            requires_escalation=False)
output = PipelineOutput(
    case_id='DEMO-001',
    domain='neuropsychology',
    report={
        'referral_reason': {'content': 'Post-TBI evaluation. ' * 10, 'citations': [], 'confidence': 0.9},
        'background_history': {'content': '45yo attorney. ' * 15, 'citations': [], 'confidence': 0.9},
        'behavioral_observations': {'content': 'Cooperative. ' * 12, 'citations': [], 'confidence': 0.9},
        'tests_administered': {'content': 'WAIS-IV WMS-IV TMT. ' * 8, 'citations': [], 'confidence': 0.9},
        'cognitive_functioning': {'content': 'FSIQ=108. WMI=92 PSI=88. ' * 8, 'citations': ['WMI=92'], 'confidence': 0.9},
        'memory_functioning': {'content': 'AMI=95. VMI=98. Average range. ' * 8, 'citations': [], 'confidence': 0.9},
        'language_functioning': {'content': 'BNT 52/60. Mild word finding. ' * 8, 'citations': [], 'confidence': 0.9},
        'attention_executive': {'content': 'TMT-B 82s. Mild slowing. ' * 8, 'citations': [], 'confidence': 0.9},
        'emotional_behavioral': {'content': 'PHQ-9=11. Subclinical depression. ' * 8, 'citations': [], 'confidence': 0.9},
        'diagnostic_impressions': {'content': 'Mild NCD DSM-5 331.83 following TBI. ' * 6, 'citations': ['331.83'], 'confidence': 0.9},
        'recommendations': {'content': 'Cognitive rehab. Sleep eval. Follow up in 3 months. ' * 6, 'citations': [], 'confidence': 0.9},
        'dsm5_codes': ['331.83'],
        'primary_diagnosis': 'Mild NCD following TBI',
    },
    consensus=consensus,
    confidence=0.87,
)

ground_truth = {
    'dsm5_code': '331.83',
    'diagnosis': 'Mild NCD following TBI',
    'category': 'neurocognitive',
}

from src.mh_research.domains.neuropsychology import NeuropsychReport
metrics = compute_all_metrics(
    output, ground_truth,
    required_sections=['referral_reason','background_history','behavioral_observations',
                       'tests_administered','cognitive_functioning','memory_functioning',
                       'language_functioning','attention_executive','emotional_behavioral',
                       'diagnostic_impressions','recommendations'],
)
print(metrics)
assert metrics.diagnostic_accuracy >= 0.75
assert metrics.report_completeness == 1.0
assert metrics.hallucination_rate < 0.5
print('ALL CHECKS PASSED')
"
```
