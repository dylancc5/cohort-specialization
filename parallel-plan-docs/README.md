# Parallel Plan Docs — Execution Guide

Each file is a **self-contained agent prompt** that can be given directly to a Claude agent. Agents run independently within their wave. Start Wave 1 first, then Wave 2 once Wave 1 is complete, etc.

---

## Execution Order

### Wave 1 — Run all 4 in parallel (no dependencies)

| File | What it builds | Estimated size |
|------|---------------|----------------|
| `01-config-and-types.md` | `src/mh_research/config/` — all Pydantic config models + shared runtime data types | ~3 files |
| `02-llm-clients.md` | `src/mh_research/models/` — BaseLLMClient, MockLLMClient, 5 provider clients, ModelRegistry | ~8 files |
| `10-neuropsychology-domain.md` | `src/mh_research/domains/neuropsychology/` — NeuropsychReport, guidelines, domain, case loader | ~5 files |
| `11-utils.md` | `src/mh_research/utils/` — logging, async helpers, retry decorator | ~3 files |

**Gate:** Before starting Wave 2, verify all Wave 1 agents completed their verification checks.

---

### Wave 2 — Run all 4 in parallel (depend on Wave 1)

| File | What it builds | Depends on |
|------|---------------|------------|
| `03-rag-layer.md` | `src/mh_research/rag/` — VectorStore, KnowledgeGraph, GraphRAG, DocumentProcessor | 01 |
| `04-consensus-engine.md` | `src/mh_research/consensus/` — WeightTracker, DebateRound, ConsensusEngine, EscalationHandler | 01 |
| `05-quality-assurance.md` | `src/mh_research/quality/` — AuditTrail, ExplainabilityModule, ConfidenceScorer, ReportFormatter | 01 |
| `06-training-pipeline.md` | `src/mh_research/training/` — CurriculumManager, PEFTTrainer, RAGSeeder, TrainingPipeline | 01 |

**Gate:** Before starting Wave 3, verify all Wave 2 agents completed.

---

### Wave 3 — Run both in parallel (depend on Waves 1+2)

| File | What it builds | Depends on |
|------|---------------|------------|
| `07-agent-layer.md` | `src/mh_research/agents/` — specialist_profiles, BaseSpecialistAgent, 5 agents, ControllerAgent, AgentCohort | 01, 02, 03 |
| `08-evaluation-harness.md` | `src/mh_research/evaluation/` — metrics, 4 baselines, EvaluationHarness, benchmarks, ResultsReporter | 01, 02, 03 |

**Gate:** Before starting Wave 4, verify all Wave 3 agents completed.

---

### Wave 4 — Run all 4 in parallel (depend on Waves 1+2+3)

| File | What it builds | Depends on |
|------|---------------|------------|
| `09-orchestration-and-runner.md` | `src/mh_research/orchestration/` — CrewAIBuilder, CAMELBridge, TaskRouter, PipelineRunner | 01–07 |
| `12-cli-scripts.md` | `scripts/` — demo.py, run_inference.py, run_training.py, run_evaluation.py, seed_rag.py | All |
| `13-tests.md` | `tests/` — conftest, unit tests, integration tests | All |
| `14-notebooks.md` | `notebooks/` — 4 analysis notebooks | All |

---

## What's Already Done (don't rebuild)

The following scaffolding already exists in the repo — agents should NOT recreate these:

```
pyproject.toml                    ✓ exists
.env.example                      ✓ exists
.gitignore                        ✓ exists
configs/default.yaml              ✓ exists
configs/training/curriculum.yaml  ✓ exists
configs/training/peft_lora.yaml   ✓ exists
configs/training/consensus.yaml   ✓ exists
configs/domains/neuropsychology.yaml ✓ exists
data/cases/sample_case.json       ✓ exists
data/cases/schemas/neuropsych_case.json ✓ exists
src/mh_research/**/__init__.py    ✓ all exist (empty, agents fill them)
```

---

## How to Give Each Doc to an Agent

Paste the full contents of the `.md` file as the agent's prompt. Each doc is written to be fully self-contained — the agent will know exactly:
1. What files to create and where
2. What each file should contain (with full code signatures/pseudocode)
3. What depends on what
4. How to verify the work with a runnable test snippet

---

## Final Integration Check

After all 4 waves complete, run:

```bash
cd /path/to/mh-agentic-research

# Install dependencies
pip install -e ".[dev]"

# Run all unit tests
pytest tests/unit/ -v

# Run integration test
pytest tests/integration/test_full_pipeline_mock.py -v

# Run end-to-end demo
python scripts/demo.py --mock --verbose
```

All three must pass before the project is considered complete.
