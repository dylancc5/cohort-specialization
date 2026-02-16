# Agent Task: Training Pipeline
**Wave 2 — Depends on: 01 (config + types). Run after Wave 1 completes.**

---

## Your Job

Implement the **4-phase domain specialization training pipeline**: PEFT fine-tuning, RAG seeding, reasoning pattern training, and collaborative calibration. Most of this module uses stubs for actual GPU training (which requires hardware we don't assume), but the orchestration logic, curriculum management, and RAG seeding agent loop must be fully functional.

---

## Project Context

**The 4 training phases:**
- **Phase 1 — PEFT:** Fine-tune each model on domain corpus with LoRA adapters. Open-source models (LLaMA, Mixtral) use HuggingFace PEFT locally. Closed-source (GPT-4, Claude, Gemini) use provider fine-tuning APIs.
- **Phase 2 — RAG Seeding:** A CAMEL-AI sub-crew (searcher + evaluator + curator agents) iteratively retrieves, evaluates, and adds documents to the vector store and knowledge graph.
- **Phase 3 — Reasoning Pattern Training:** CoT training on expert reasoning traces.
- **Phase 4 — Collaborative Calibration:** Consensus mechanism training using calibration case sets.

**What needs to actually work vs be stubbed:**
- ✅ Full: `CurriculumManager`, `RAGSeeder`, `TrainingPipeline` orchestration
- 🔲 Stub: `PEFTTrainer.train()` (logs "would train", no GPU assumed)
- 🔲 Stub: `APIFineTuner` for Anthropic/Vertex (raise `NotImplementedError`)
- 🔲 Stub: Phase 3 and 4 actual fine-tuning (generate training data format, don't actually train)

**Working directory:** `/Users/kittenoverlord/projects/mh-agentic-research`

**Package root:** `src/mh_research/`

---

## Dependencies (these will exist when this runs)

```python
from src.mh_research.config.models import PipelineConfig, TrainingConfig, LoRAConfig
from src.mh_research.config.types import DomainCase, TrainingCase, FineTuneDataset, FineTuneJob
```

The RAG layer (doc 03) will also exist. Import:
```python
from src.mh_research.rag import VectorStore, KnowledgeGraph, GraphRAG
```

---

## Files to Create

### 1. `src/mh_research/training/curriculum.py`

Manage curriculum progression across 6 difficulty levels.

```python
class CurriculumManager:
    """
    Manages the K-12 to PhD curriculum progression for training.
    Sequences training cases from simple to complex using 6 difficulty levels:
    Elementary → Middle → High School → Undergraduate → Graduate → PhD

    In the current implementation, 'complexity ordering' is a future enhancement —
    start with flat random sampling within each level's filter criteria.
    The level structure is fully in place for future curriculum ordering.
    """

    LEVELS = ["elementary", "middle", "high_school", "undergraduate", "graduate", "phd"]

    def __init__(self, config_path: str | Path = "configs/training/curriculum.yaml"):
        self._levels = self._load_levels(config_path)

    def _load_levels(self, config_path: str | Path) -> list[dict]:
        """Load curriculum level definitions from YAML."""

    def get_training_batch(
        self,
        level: str,
        domain: str,
        cases: list[DomainCase],
        batch_size: int | None = None,
    ) -> list[DomainCase]:
        """
        Return a filtered batch of cases appropriate for the given level.
        Applies case_filters from the level config.
        batch_size: if None, use level.sample_count from config.
        For now: random sampling from the full cases list (curriculum ordering is enhancement).
        """

    def get_level_config(self, level: str) -> dict:
        """Return the config dict for a curriculum level."""

    def get_progression(self, max_level: str = "phd") -> list[str]:
        """Return the list of levels up to max_level in order."""

    def level_index(self, level: str) -> int:
        """Return 0-based index of a level name."""
```

### 2. `src/mh_research/training/peft_trainer.py`

LoRA fine-tuning for open-source models (LLaMA, Mixtral). Stub in current form.

```python
class PEFTTrainer:
    """
    LoRA/QLoRA fine-tuning for local open-source models.

    CURRENT STATUS: STUB
    Actual training requires GPU hardware. This module logs what would happen
    and returns a dummy adapter path. Replace with real implementation when
    running on GPU-equipped hardware.

    To actually train:
    1. Ensure `pip install mh-research[training]` is done
    2. Have CUDA-capable GPU with >=16GB VRAM
    3. Set mock_mode=False in config
    4. Run: python scripts/run_training.py --phase 1 --model llama
    """

    def __init__(self, lora_config: LoRAConfig, output_dir: str = "data/adapters"):
        self._lora_config = lora_config
        self._output_dir = Path(output_dir)

    def train(
        self,
        model_id: str,              # e.g. "meta-llama/Llama-3.1-8B"
        dataset: FineTuneDataset,
        run_name: str = "peft_run",
    ) -> FineTuneJob:
        """
        STUB: Log training parameters and return dummy job.
        Real implementation: load model with BitsAndBytes quantization,
        attach LoRA adapters via PEFT, run training loop with HuggingFace Trainer.
        """
        import structlog
        log = structlog.get_logger()
        log.info(
            "peft_train_stub",
            model_id=model_id,
            dataset=dataset.name,
            lora_rank=self._lora_config.rank,
            num_epochs=self._lora_config.num_epochs,
            note="STUB: actual LoRA training requires GPU. See docstring.",
        )
        adapter_path = str(self._output_dir / f"{run_name}_{dataset.name}_adapter")
        return FineTuneJob(
            job_id=f"local-peft-{run_name}",
            model_name=model_id,
            status="stub",
            adapter_path=adapter_path,
        )

    def load_adapter(self, model_id: str, adapter_path: str) -> Any:
        """
        STUB: Load a previously trained LoRA adapter.
        Real: use peft.PeftModel.from_pretrained(base_model, adapter_path)
        """
        raise NotImplementedError(
            "Loading LoRA adapters requires the [training] extras and GPU hardware. "
            "Install with: pip install 'mh-research[training]'"
        )
```

### 3. `src/mh_research/training/api_finetuner.py`

Fine-tuning via provider APIs.

```python
class APIFineTuner:
    """Fine-tuning via provider APIs."""

    def fine_tune_openai(
        self,
        dataset: FineTuneDataset,
        base_model: str = "gpt-3.5-turbo",
        suffix: str = "mh-research",
    ) -> FineTuneJob:
        """
        Submit a fine-tuning job to OpenAI.
        1. Format dataset as JSONL ({"messages": [...]})
        2. Upload via openai.files.create
        3. Start job via openai.fine_tuning.jobs.create
        4. Return FineTuneJob with job_id and status="pending"
        """
        import openai
        # Full implementation — OpenAI fine-tuning is available

    def fine_tune_anthropic(self, dataset: FineTuneDataset) -> FineTuneJob:
        """STUB: Anthropic fine-tuning not yet generally available."""
        raise NotImplementedError(
            "Anthropic model customization is not yet generally available. "
            "Check https://docs.anthropic.com for current status."
        )

    def fine_tune_vertex(self, dataset: FineTuneDataset) -> FineTuneJob:
        """STUB: Vertex AI Gemini fine-tuning requires Vertex SDK setup."""
        raise NotImplementedError(
            "Vertex AI fine-tuning requires the google-cloud-aiplatform SDK. "
            "See configs/models/gemini.yaml for setup instructions."
        )

    def check_job_status(self, job_id: str) -> FineTuneJob:
        """Poll an OpenAI fine-tuning job for status update."""
        import openai
        job = openai.fine_tuning.jobs.retrieve(job_id)
        return FineTuneJob(
            job_id=job.id,
            model_name=job.fine_tuned_model or "pending",
            status=job.status,
        )
```

### 4. `src/mh_research/training/rag_seeder.py`

Self-learning RAG construction using a CAMEL-AI sub-crew.

**This must be fully implemented.** It uses CAMEL-AI's agent system (or a simplified version using the existing `BaseLLMClient`) to run a searcher → evaluator → curator loop.

```python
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
        source_documents: list[str],  # list of document texts
        doc_ids: list[str],
        max_iterations: int = 3,
    ) -> SeedingResult:
        """
        Iteratively add documents to the knowledge base.
        Each iteration: searcher identifies gaps → evaluator scores candidates → curator adds best.

        In mock_mode: skip LLM calls, add all documents directly, return SeedingResult.
        """

    async def _searcher_identify_gaps(self, domain: str, current_concepts: list[str]) -> list[str]:
        """Ask searcher agent: 'Given these concepts are covered, what's missing?'"""

    async def _evaluator_score(self, document: str, domain: str) -> float:
        """Ask evaluator agent: 'Rate this document's domain relevance 0-1.'"""

    async def _curator_decide(self, document: str, score: float, threshold: float = 0.6) -> bool:
        """Curator decides to add based on score threshold."""

    def seed_synthetic_demo(self, domain: str = "neuropsychology") -> None:
        """
        Seed with synthetic clinical documents for demo mode.
        Must add >=5 documents to VectorStore and seed_neuropsychology_base() on KnowledgeGraph.
        These 5 documents cover: TBI cognitive profiles, mild NCD criteria,
        DSM-5 neurocognitive disorder specifiers, post-concussion confounds, WAIS-IV interpretation.
        """

@dataclass
class SeedingResult:
    domain: str
    documents_added: int
    entities_added: int
    relations_added: int
    iterations_run: int
    final_eval_score: float
```

### 5. `src/mh_research/training/reasoning_trainer.py`

Phase 3: Reasoning pattern training. Stub actual training.

```python
class ReasoningTrainer:
    """
    Phase 3: Train agents on expert reasoning traces using CoT prompting.

    Full flow (partially stubbed):
    1. Construct CoT dataset from expert reasoning traces
    2. Format as fine-tuning examples (prompt: case, completion: step-by-step reasoning)
    3. Pass to PEFTTrainer (local) or APIFineTuner (API models)
    4. STUB: actual training deferred

    The dataset construction is implemented; the training call is stubbed.
    """

    def __init__(self, peft_trainer: PEFTTrainer, api_finetuner: APIFineTuner):
        ...

    def build_cot_dataset(
        self,
        cases: list[DomainCase],
        expert_traces: list[list[str]],  # reasoning steps per case
        domain: str,
    ) -> FineTuneDataset:
        """
        Build a fine-tuning dataset from expert reasoning traces.
        Format: {"prompt": case_text, "completion": step_by_step_reasoning}
        """

    def train(self, model_name: str, dataset: FineTuneDataset) -> FineTuneJob:
        """STUB: log and return dummy job."""
        import structlog
        structlog.get_logger().info(
            "reasoning_train_stub",
            model=model_name, dataset=dataset.name, examples=len(dataset.examples),
            note="STUB: CoT training deferred. Dataset saved to data/training/",
        )
        self._save_dataset(dataset)
        return FineTuneJob(job_id=f"cot-{model_name}", model_name=model_name, status="stub")

    def _save_dataset(self, dataset: FineTuneDataset, output_dir: str = "data/training") -> None:
        """Save the CoT dataset as JSONL for future use."""
```

### 6. `src/mh_research/training/calibration_trainer.py`

Phase 4: Calibration training. Stub actual training.

```python
class CalibrationTrainer:
    """
    Phase 4: Train agents on consensus calibration using debate transcripts.

    Full flow (partially stubbed):
    1. Run consensus engine on calibration case set (in training mode)
    2. Collect all debate transcripts as training data
    3. Format as preference data (winning positions vs losing positions)
    4. STUB: actual DPO/RLHF training deferred
    """

    def generate_calibration_data(
        self,
        cases: list[DomainCase],
        consensus_engine: Any,  # ConsensusEngine
    ) -> list[dict]:
        """
        Run the consensus engine on calibration cases to generate debate transcripts.
        Each transcript becomes a training example: case → winning consensus position.
        Returns list of {case_id, prompt, chosen, rejected} dicts.
        """

    def train(self, model_name: str, calibration_data: list[dict]) -> FineTuneJob:
        """STUB: log and return dummy job."""
        import structlog
        structlog.get_logger().info(
            "calibration_train_stub",
            model=model_name, examples=len(calibration_data),
            note="STUB: DPO/RLHF calibration training deferred.",
        )
        return FineTuneJob(job_id=f"calib-{model_name}", model_name=model_name, status="stub")
```

### 7. `src/mh_research/training/pipeline.py`

Orchestrate all 4 training phases.

```python
class TrainingPipeline:
    """
    Orchestrate the 4-phase domain specialization training pipeline.
    Phases are run sequentially with checkpoint support (skip already-done phases).

    Phase 1: PEFT fine-tuning on domain corpus
    Phase 2: RAG seeding (self-learning knowledge base construction)
    Phase 3: Reasoning pattern training on CoT traces
    Phase 4: Collaborative calibration training

    Respects TrainingConfig flags:
    - cross_model_observation: if True, agents see each other's Phase 1 outputs
    - knowledge_strategy: "separate" (default), "shared" (teacher-student KD), "hybrid"
    """

    def __init__(
        self,
        config: PipelineConfig,
        curriculum: CurriculumManager,
        peft_trainer: PEFTTrainer,
        api_finetuner: APIFineTuner,
        rag_seeder: RAGSeeder,
        reasoning_trainer: ReasoningTrainer,
        calibration_trainer: CalibrationTrainer,
        checkpoint_dir: str = "data/checkpoints",
    ):
        ...

    def run(
        self,
        cases: list[DomainCase],
        phases: list[int] | None = None,  # None = run all, [1,2] = run phases 1 and 2
    ) -> TrainingResult:
        """
        Run the training pipeline. Skips phases with existing checkpoints.
        Returns a TrainingResult with job IDs and status per phase/model.
        """

    def _run_phase1(self, cases: list[DomainCase]) -> dict[str, FineTuneJob]:
        """Run PEFT for all models. Returns {model_name: FineTuneJob}."""

    def _run_phase2(self, cases: list[DomainCase]) -> SeedingResult:
        """Run RAG seeding."""

    def _run_phase3(self, cases: list[DomainCase]) -> dict[str, FineTuneJob]:
        """Run reasoning pattern training for all models."""

    def _run_phase4(self, cases: list[DomainCase]) -> dict[str, FineTuneJob]:
        """Run collaborative calibration for all models."""

    def _has_checkpoint(self, phase: int) -> bool:
        """Check if a phase checkpoint file exists."""

    def _save_checkpoint(self, phase: int, result: Any) -> None:
        """Save phase completion checkpoint."""

@dataclass
class TrainingResult:
    phases_completed: list[int]
    phase_results: dict[int, Any]
    total_time_seconds: float
    checkpoint_paths: dict[int, str]
```

---

## `src/mh_research/training/__init__.py`

Export: `TrainingPipeline`, `CurriculumManager`, `RAGSeeder`, `PEFTTrainer`, `APIFineTuner`

---

## Verification

```bash
cd /Users/kittenoverlord/projects/mh-agentic-research
python -c "
import asyncio
from src.mh_research.config.models import RAGConfig, LoRAConfig
from src.mh_research.config.types import DomainCase, FineTuneDataset
from src.mh_research.training import CurriculumManager, RAGSeeder, PEFTTrainer
from src.mh_research.rag import VectorStore, KnowledgeGraph

# CurriculumManager
curriculum = CurriculumManager()
progression = curriculum.get_progression('phd')
assert progression == ['elementary', 'middle', 'high_school', 'undergraduate', 'graduate', 'phd']

cases = [DomainCase(case_id=f'C{i}', domain='neuropsychology', raw_input=f'Case {i}') for i in range(10)]
batch = curriculum.get_training_batch('elementary', 'neuropsychology', cases)
assert len(batch) <= 10

# PEFTTrainer stub
peft = PEFTTrainer(LoRAConfig())
dataset = FineTuneDataset(name='test', domain='neuropsychology', examples=[{'prompt': 'x', 'completion': 'y'}])
job = peft.train('meta-llama/Llama-3.1-8B', dataset)
assert job.status == 'stub'
assert job.adapter_path is not None

# RAGSeeder demo mode
import tempfile
with tempfile.TemporaryDirectory() as tmpdir:
    vs = VectorStore(RAGConfig(), persist_dir=tmpdir)
    kg = KnowledgeGraph()
    seeder = RAGSeeder(vs, kg, mock_mode=True)
    seeder.seed_synthetic_demo('neuropsychology')
    assert vs.count('neuropsychology') >= 5
    assert kg.node_count() >= 10

print('ALL CHECKS PASSED')
"
```
