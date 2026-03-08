# mh-agentic-research

A research pipeline for training and running a **cohort of specialized LLMs** that collaborate through structured debate to produce reliable, auditable outputs. Built as a proof-of-concept in neuropsychology, but designed to generalize across domains.

Research spec: [Agent Specialization Research Proposal](https://www.notion.so/Agent-Specialization-Research-Proposal-304d8bf5e86480259cd2f2c9e26fff84)

---

## What It Does

The pipeline takes a domain case (e.g., a neuropsychological evaluation) and routes it through five LLMs, each trained to reason from a distinct perspective. The agents debate in structured rounds—alternating collaborative and adversarial phases—until they reach weighted consensus (≥80% agreement) or escalate to human review. Every step is logged in a full audit trail.

The three core components are:

1. **Specialization training** — PEFT fine-tuning + RAG seeding + reasoning pattern training, staged like an education curriculum
2. **Multi-agent consensus** — Debate rounds with weighted voting, stability detection, and anti-groupthink safeguards
3. **Quality assurance** — Confidence scoring, reasoning traces, and structured output validation

The pipeline runs fully in `mock_mode` (no API keys needed) for development and testing.

---

## Repo Structure

```
├── src/mh_research/        # Main package
│   ├── config/             # Pydantic config models, YAML loader, runtime types
│   ├── models/             # LLM client abstraction (mock + GPT-4/Claude/Gemini/LLaMA/Mixtral)
│   ├── rag/                # ChromaDB vector store + NetworkX knowledge graph + hybrid retriever
│   ├── consensus/          # Debate rounds, vote collection, weight tracking, escalation
│   ├── agents/             # Five specialist agents + controller + cohort dispatcher
│   ├── quality/            # Audit trail, explainability, confidence scorer, report formatter
│   ├── training/           # Curriculum manager, PEFT trainer, RAG seeder
│   ├── evaluation/         # Metrics, baselines, benchmark harness
│   ├── domains/            # Domain-specific code (neuropsychology: DSM-5-TR rules, case loader)
│   ├── orchestration/      # CrewAI + CAMEL-AI integration, task router, pipeline runner
│   └── utils/              # Structured logging, async helpers, retry logic
│
├── configs/
│   ├── default.yaml                    # Base config (mock_mode: true by default)
│   ├── training/                       # Curriculum, LoRA hyperparameters, consensus settings
│   └── domains/neuropsychology.yaml    # Domain overrides (stricter thresholds, report format)
│
├── data/
│   ├── cases/              # Input cases (sample_case.json + JSON schemas)
│   ├── raw/ & processed/   # Document corpus and ChromaDB store
│   ├── knowledge_graphs/   # Exported graph snapshots
│   └── audit_trails/       # Per-run event logs
│
├── scripts/
│   ├── demo.py             # End-to-end demo (works in mock mode)
│   ├── run_inference.py    # Run a case through the full pipeline
│   ├── run_training.py     # Run the specialization training pipeline
│   ├── run_evaluation.py   # Benchmark against baselines
│   └── seed_rag.py         # Seed the knowledge base
│
├── tests/
│   ├── unit/               # Unit tests for each module
│   └── integration/        # Full pipeline test in mock mode
│
├── notebooks/              # Analysis: consensus patterns, evaluation results, ablations
├── parallel-plan-docs/     # Implementation specs used to build the codebase (15 markdown files)
└── project-spec.md         # Full research proposal
```

**`parallel-plan-docs/`** contains the detailed per-module implementation guides (01–14) that were used to spec out the codebase. They document function signatures, data flow, and verification steps, organized into four development waves.

---

## Setup

**Requirements:** Python 3.11+

```bash
# Clone and install
git clone <repo-url>
cd mh-agentic-research
pip install -e .

# For training features (torch, transformers, peft)
pip install -e ".[training]"

# For dev tooling (pytest, mypy, ruff)
pip install -e ".[dev]"
```

Copy `.env.example` to `.env` and fill in API keys if running outside mock mode:

```bash
cp .env.example .env
```

---

## Usage

**Run the demo (no API keys needed):**

```bash
python scripts/demo.py --mock --verbose
```

**Run inference on a case:**

```bash
python scripts/run_inference.py --config configs/default.yaml --case-file data/cases/sample_case.json
```

**Run tests:**

```bash
pytest tests/unit/ -v
pytest tests/integration/test_full_pipeline_mock.py -v
```

**Run with real models** (set `MH_MOCK_MODE=false` and provide API keys in `.env`):

```bash
MH_MOCK_MODE=false python scripts/run_inference.py --case-file data/cases/sample_case.json
```

---

## Configuration

The pipeline is configured via YAML with environment variable overrides (`MH_` prefix):

| Key                    | Default | Description                                    |
| ---------------------- | ------- | ---------------------------------------------- |
| `mock_mode`            | `true`  | Use mock LLM clients (no API keys)             |
| `consensus.threshold`  | `0.80`  | Weighted agreement required to reach consensus |
| `consensus.max_rounds` | `5`     | Max debate rounds before escalation            |
| `rag.top_k`            | `5`     | Retrieved chunks per query                     |

Domain-specific configs in `configs/domains/` override defaults (e.g., neuropsychology uses a stricter threshold of 0.85).

## TODO

- integrate RLHF methods (slime/pku + api calls)
- design ablation for cost + efficiency testing
- add hyperparam config for collab loop cap
- demonstrate baseline benchmark vs proposed pipeline
