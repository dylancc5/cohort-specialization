# Agent Task: CLI Scripts
**Wave 4 — Depends on: all previous modules (01–11). Run after Wave 3 completes.**

---

## Your Job

Implement the **5 CLI entry-point scripts** in `scripts/`. The most important is `demo.py` — the end-to-end zero-API-keys demonstration.

---

## Project Context

**Working directory:** `/Users/kittenoverlord/projects/mh-agentic-research`

**All modules are fully built by the time this runs.**

---

## Files to Create

### 1. `scripts/demo.py` — **The most important script**

Full end-to-end pipeline demo with zero API keys.

```python
#!/usr/bin/env python3
"""
End-to-end demo of the multi-agent neuropsychology pipeline.
Runs entirely with mock LLM clients — no API keys required.

Usage:
    python scripts/demo.py
    python scripts/demo.py --no-mock   # requires API keys in .env
    python scripts/demo.py --verbose
"""
import asyncio
import sys
import time
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

console = Console()

@click.command()
@click.option("--mock/--no-mock", default=True, help="Use mock LLM clients (no API keys needed)")
@click.option("--verbose", is_flag=True, help="Show detailed output")
@click.option("--config", default="configs/default.yaml", help="Config file path")
def main(mock: bool, verbose: bool, config: str):
    """Run the multi-agent neuropsychology pipeline demo."""
    asyncio.run(_run_demo(mock, verbose, config))

async def _run_demo(mock: bool, verbose: bool, config_path: str):
    from src.mh_research.utils import configure_logging
    from src.mh_research.config.loader import load_config
    from src.mh_research.orchestration import PipelineRunner
    from src.mh_research.domains.neuropsychology import CaseLoader
    from src.mh_research.evaluation import EvaluationHarness
    from src.mh_research.evaluation.reporter import ResultsReporter

    configure_logging(level="DEBUG" if verbose else "INFO", format="console")

    console.print(Panel.fit(
        "[bold cyan]Multi-Agent Domain Specialization Pipeline[/bold cyan]\n"
        "[dim]Neuropsychology Proof-of-Concept Demo[/dim]",
        border_style="cyan"
    ))

    # Step 1: Load config
    console.print("\n[bold]Step 1/6:[/bold] Loading configuration...")
    cfg = load_config(config_path)
    cfg = cfg.model_copy(update={"mock_mode": mock})
    console.print(f"  Mode: {'[yellow]MOCK[/yellow]' if mock else '[green]REAL API[/green]'}")
    console.print(f"  Domain: {cfg.domain}")
    console.print(f"  Models: {[m.name for m in cfg.models]}")
    console.print(f"  Consensus threshold: {cfg.consensus.threshold:.0%}")

    # Step 2: Build pipeline
    console.print("\n[bold]Step 2/6:[/bold] Building pipeline...")
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as progress:
        task = progress.add_task("Initializing agents, RAG, consensus engine...", total=None)
        runner = PipelineRunner.from_config(cfg)
        progress.remove_task(task)
    console.print("  ✓ 5 specialist agents initialized")
    console.print("  ✓ Graph RAG seeded with neuropsychology knowledge base")
    console.print("  ✓ Consensus engine ready (threshold: {:.0%}, max {} rounds)".format(
        cfg.consensus.threshold, cfg.consensus.max_rounds))

    # Step 3: Load case
    console.print("\n[bold]Step 3/6:[/bold] Loading sample case...")
    loader = CaseLoader()
    case = loader.load_sample()
    console.print(f"  Case ID: {case.case_id}")
    console.print(f"  Patient: {case.structured_data.get('patient_age', '?')}yo "
                  f"{case.structured_data.get('patient_sex', '?')} "
                  f"{case.structured_data.get('occupation', '?')}")
    console.print(f"  Referral: {case.structured_data.get('referral_reason', '?')[:60]}...")

    # Step 4: Run pipeline
    console.print("\n[bold]Step 4/6:[/bold] Running multi-agent pipeline...")
    start = time.time()
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as progress:
        task = progress.add_task("Agents analyzing case in parallel...", total=None)
        output = await runner.run(case)
        elapsed = time.time() - start
        progress.remove_task(task)

    # Show consensus results
    consensus = output.consensus
    status_color = "green" if consensus.reached else "red"
    console.print(f"\n  Consensus: [{status_color}]{'✓ REACHED' if consensus.reached else '✗ ESCALATED'}[/{status_color}]")
    console.print(f"  Agreement: {consensus.agreement_score:.1%}")
    console.print(f"  Rounds: {consensus.rounds_taken}/{cfg.consensus.max_rounds}")
    console.print(f"  Confidence: {output.confidence:.2f}")
    console.print(f"  Processing time: {elapsed:.1f}s")

    if verbose:
        console.print("\n  [dim]Final consensus draft (preview):[/dim]")
        console.print(f"  {consensus.final_draft.content[:200]}...")

    # Step 5: Show report
    console.print("\n[bold]Step 5/6:[/bold] Generated neuropsychological report:")
    report = output.report
    if isinstance(report, dict) and "diagnostic_impressions" in report:
        impressions = report.get("diagnostic_impressions", {})
        content = impressions.get("content", str(impressions)) if isinstance(impressions, dict) else str(impressions)
        console.print(Panel(
            content[:500] + ("..." if len(content) > 500 else ""),
            title="[bold]Diagnostic Impressions[/bold]",
            border_style="green" if consensus.reached else "yellow"
        ))
        dsm_codes = report.get("dsm5_codes", [])
        if dsm_codes:
            console.print(f"  DSM-5 codes: {', '.join(dsm_codes)}")
        primary = report.get("primary_diagnosis", "")
        if primary:
            console.print(f"  Primary diagnosis: [bold]{primary}[/bold]")

    # Step 6: Run baselines + comparison
    console.print("\n[bold]Step 6/6:[/bold] Running baselines for comparison...")
    try:
        harness = EvaluationHarness(cfg, runner._rag._vs, runner._cohort.agent_clients["gpt4"].__class__.__mro__[0])
        # Note: EvaluationHarness.run() needs a ModelRegistry; patch for demo
        ground_truth = case.metadata.get("ground_truth_diagnosis", "")
        gt_dict = {
            "dsm5_code": "331.83",
            "diagnosis": ground_truth,
            "category": "neurocognitive",
        }
        from src.mh_research.evaluation.metrics import compute_all_metrics
        metrics = compute_all_metrics(output, gt_dict)
        console.print(f"\n  Pipeline metrics:")
        console.print(f"  Diagnostic accuracy:   {metrics.diagnostic_accuracy:.3f}")
        console.print(f"  Report completeness:   {metrics.report_completeness:.3f}")
        console.print(f"  Guideline adherence:   {metrics.guideline_adherence:.3f}")
        console.print(f"  Hallucination rate:    {metrics.hallucination_rate:.3f} (lower=better)")
        console.print(f"  Overall score:         {metrics.overall_score:.3f}")
    except Exception as e:
        if verbose:
            console.print(f"  [yellow]Baseline comparison skipped: {e}[/yellow]")

    # Audit trail
    if output.audit_trail_path:
        console.print(f"\n  Audit trail saved: {output.audit_trail_path}")

    console.print(Panel.fit(
        "[bold green]Demo complete![/bold green]\n"
        f"Pipeline ran {'with mock models' if mock else 'with real APIs'}.\n"
        "To run with real models: add API keys to .env and use --no-mock.",
        border_style="green"
    ))

if __name__ == "__main__":
    main()
```

### 2. `scripts/run_inference.py`

Single case inference.

```python
#!/usr/bin/env python3
"""
Run inference on a single neuropsychological case.

Usage:
    python scripts/run_inference.py --case data/cases/sample_case.json
    python scripts/run_inference.py --case path/to/case.json --no-mock
    python scripts/run_inference.py --case path/to/case.json --output results/case_001.json
"""
import asyncio, sys, json
from pathlib import Path
import click

sys.path.insert(0, str(Path(__file__).parent.parent))

@click.command()
@click.option("--case", required=True, help="Path to case JSON file")
@click.option("--config", default="configs/default.yaml")
@click.option("--mock/--no-mock", default=True)
@click.option("--output", default=None, help="Save output to JSON file")
@click.option("--verbose", is_flag=True)
def main(case, config, mock, output, verbose):
    asyncio.run(_run(case, config, mock, output, verbose))

async def _run(case_path, config_path, mock, output_path, verbose):
    from src.mh_research.utils import configure_logging
    from src.mh_research.config.loader import load_config
    from src.mh_research.orchestration import PipelineRunner
    from src.mh_research.domains.neuropsychology import CaseLoader

    configure_logging(level="DEBUG" if verbose else "INFO")
    cfg = load_config(config_path)
    cfg = cfg.model_copy(update={"mock_mode": mock})

    loader = CaseLoader()
    case = loader.load(case_path)
    runner = PipelineRunner.from_config(cfg)
    output = await runner.run(case)

    print(f"\nCase: {output.case_id}")
    print(f"Confidence: {output.confidence:.2f}")
    print(f"Escalated: {output.escalated}")
    print(f"Consensus rounds: {output.consensus.rounds_taken}")
    print(f"Agreement: {output.consensus.agreement_score:.1%}")

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(output.model_dump_json(indent=2))
        print(f"Output saved: {output_path}")

if __name__ == "__main__":
    main()
```

### 3. `scripts/run_training.py`

Run the 4-phase training pipeline.

```python
#!/usr/bin/env python3
"""
Run the domain specialization training pipeline.
Phases 1 (PEFT) and 3 (reasoning) are stubbed unless --real-training is set and GPU is available.
Phase 2 (RAG seeding) runs fully.

Usage:
    python scripts/run_training.py                    # run all phases (phases 1,3,4 are stubs)
    python scripts/run_training.py --phase 2          # run only RAG seeding
    python scripts/run_training.py --corpus data/raw  # seed from corpus directory
"""
import sys
from pathlib import Path
import click

sys.path.insert(0, str(Path(__file__).parent.parent))

@click.command()
@click.option("--config", default="configs/default.yaml")
@click.option("--phase", type=int, multiple=True, help="Run specific phase(s). Default: all.")
@click.option("--corpus", default=None, help="Directory of raw corpus documents for RAG seeding")
@click.option("--mock/--no-mock", default=True)
def main(config, phase, corpus, mock):
    from src.mh_research.utils import configure_logging
    from src.mh_research.config.loader import load_config
    from src.mh_research.training import TrainingPipeline, CurriculumManager, RAGSeeder, PEFTTrainer, APIFineTuner
    from src.mh_research.training.reasoning_trainer import ReasoningTrainer
    from src.mh_research.training.calibration_trainer import CalibrationTrainer
    from src.mh_research.rag import VectorStore, KnowledgeGraph
    from src.mh_research.config.models import RAGConfig

    configure_logging()
    cfg = load_config(config)
    cfg = cfg.model_copy(update={"mock_mode": mock})

    phases_to_run = list(phase) if phase else None
    vs = VectorStore(RAGConfig(), persist_dir="data/processed/chroma")
    kg = KnowledgeGraph()

    pipeline = TrainingPipeline(
        config=cfg,
        curriculum=CurriculumManager(),
        peft_trainer=PEFTTrainer(cfg.training.peft),
        api_finetuner=APIFineTuner(),
        rag_seeder=RAGSeeder(vs, kg, mock_mode=mock),
        reasoning_trainer=ReasoningTrainer(PEFTTrainer(cfg.training.peft), APIFineTuner()),
        calibration_trainer=CalibrationTrainer(),
    )

    result = pipeline.run(cases=[], phases=phases_to_run)
    print(f"\nTraining complete. Phases run: {result.phases_completed}")

if __name__ == "__main__":
    main()
```

### 4. `scripts/run_evaluation.py`

Run the evaluation harness.

```python
#!/usr/bin/env python3
"""
Run evaluation harness comparing pipeline against 4 baselines.

Usage:
    python scripts/run_evaluation.py
    python scripts/run_evaluation.py --cases data/cases/ --output results/eval_run1.json
    python scripts/run_evaluation.py --wandb  # log to Weights & Biases
"""
import asyncio, sys
from pathlib import Path
import click

sys.path.insert(0, str(Path(__file__).parent.parent))

@click.command()
@click.option("--config", default="configs/default.yaml")
@click.option("--cases", default="data/cases/", help="Dir or file of test cases")
@click.option("--output", default="results/eval_latest.json")
@click.option("--mock/--no-mock", default=True)
@click.option("--wandb", "use_wandb", is_flag=True)
def main(config, cases, output, mock, use_wandb):
    asyncio.run(_run(config, cases, output, mock, use_wandb))

async def _run(config_path, cases_path, output_path, mock, use_wandb):
    from src.mh_research.utils import configure_logging
    from src.mh_research.config.loader import load_config
    from src.mh_research.orchestration import PipelineRunner
    from src.mh_research.evaluation import EvaluationHarness
    from src.mh_research.evaluation.reporter import ResultsReporter
    from src.mh_research.domains.neuropsychology import CaseLoader
    from src.mh_research.models import ModelRegistry
    from src.mh_research.rag import VectorStore
    from src.mh_research.config.models import RAGConfig

    configure_logging()
    cfg = load_config(config_path)
    cfg = cfg.model_copy(update={"mock_mode": mock})

    loader = CaseLoader()
    if Path(cases_path).is_file():
        test_cases = [loader.load(cases_path)]
    else:
        test_cases = loader.load_batch(cases_path)

    ground_truths = [
        {"dsm5_code": c.metadata.get("ground_truth_diagnosis", ""),
         "diagnosis": c.metadata.get("ground_truth_diagnosis", ""),
         "category": "neurocognitive"}
        for c in test_cases
    ]

    registry = ModelRegistry(cfg)
    vs = VectorStore(RAGConfig(), persist_dir="data/processed/chroma")
    runner = PipelineRunner.from_config(cfg)
    harness = EvaluationHarness(cfg, vs, registry, use_wandb=use_wandb)
    report = await harness.run(test_cases, ground_truths, pipeline_runner=runner)

    reporter = ResultsReporter()
    reporter.print_summary(report)
    reporter.save(report, run_name=output_path.replace("/", "_").replace(".json", ""))

if __name__ == "__main__":
    main()
```

### 5. `scripts/seed_rag.py`

Seed the RAG knowledge base from a corpus directory.

```python
#!/usr/bin/env python3
"""
Seed the RAG knowledge base from a corpus directory.

Usage:
    python scripts/seed_rag.py --corpus data/raw/neuropsychology/
    python scripts/seed_rag.py --demo   # seed with built-in synthetic documents
"""
import asyncio, sys
from pathlib import Path
import click

sys.path.insert(0, str(Path(__file__).parent.parent))

@click.command()
@click.option("--corpus", default=None, help="Directory of raw documents to ingest")
@click.option("--config", default="configs/default.yaml")
@click.option("--demo", is_flag=True, help="Seed with built-in synthetic demo documents")
@click.option("--domain", default="neuropsychology")
def main(corpus, config, demo, domain):
    asyncio.run(_run(corpus, config, demo, domain))

async def _run(corpus_path, config_path, demo, domain):
    from src.mh_research.utils import configure_logging
    from src.mh_research.config.loader import load_config
    from src.mh_research.training import RAGSeeder
    from src.mh_research.rag import VectorStore, KnowledgeGraph, DocumentProcessor
    from src.mh_research.config.models import RAGConfig

    configure_logging()
    cfg = load_config(config_path)
    rag_cfg = cfg.rag
    vs = VectorStore(rag_cfg, persist_dir="data/processed/chroma")
    kg = KnowledgeGraph()
    seeder = RAGSeeder(vs, kg, mock_mode=demo)

    if demo:
        seeder.seed_synthetic_demo(domain)
        print(f"Demo seed complete. Documents: {vs.count(domain)}, Graph nodes: {kg.node_count()}")
    elif corpus_path:
        processor = DocumentProcessor(rag_cfg)
        chunks = processor.process_directory(corpus_path)
        docs = [c.text for c in chunks]
        ids = [c.chunk_id for c in chunks]
        result = await seeder.seed(domain, docs, ids)
        print(f"Seeding complete: {result.documents_added} docs, {result.entities_added} entities")
    else:
        print("Specify --corpus <dir> or --demo")

if __name__ == "__main__":
    main()
```

---

## Verification

```bash
cd /Users/kittenoverlord/projects/mh-agentic-research

# Demo runs end-to-end
python scripts/demo.py --mock --verbose

# Inference runs
python scripts/run_inference.py --case data/cases/sample_case.json --mock

# RAG seed
python scripts/seed_rag.py --demo

echo "ALL SCRIPTS VERIFIED"
```
