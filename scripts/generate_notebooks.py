"""Generate the 4 analysis notebooks as proper .ipynb files."""

import json
import uuid
from pathlib import Path

NOTEBOOKS_DIR = Path(__file__).parent.parent / "notebooks"
NOTEBOOKS_DIR.mkdir(exist_ok=True)

# Notebooks run from the project root (nbconvert is invoked from project root,
# but the kernel CWD defaults to the notebook directory). We set CWD explicitly.
CHDIR_PREAMBLE = """\
import os, sys
# Ensure CWD is the project root so relative paths (data/, configs/) resolve correctly
_nb_dir = os.path.dirname(os.path.abspath('__file__')) if '__file__' in dir() else os.getcwd()
_project_root = os.path.dirname(_nb_dir) if os.path.basename(_nb_dir) == 'notebooks' else _nb_dir
os.chdir(_project_root)
sys.path.insert(0, _project_root)
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for nbconvert execution
import nest_asyncio; nest_asyncio.apply()  # allow asyncio.run() inside Jupyter event loop
import asyncio\
"""


def nb(title: str, description: str, cells: list[dict]) -> dict:
    """Build a valid nbformat 5 notebook dict with cell IDs."""
    _id_counter = [0]

    def assign_id(cell: dict) -> dict:
        cell = dict(cell)
        cell["id"] = str(uuid.uuid4())[:8]
        return cell

    notebook_cells = [
        assign_id({
            "cell_type": "markdown",
            "metadata": {},
            "source": f"# {title}\n\n{description}",
        })
    ]
    for cell in cells:
        notebook_cells.append(assign_id(cell))
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11.0",
            },
        },
        "cells": notebook_cells,
    }


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source,
    }


def markdown_cell(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source}


# ---------------------------------------------------------------------------
# Notebook 01: Architecture Walkthrough
# ---------------------------------------------------------------------------

nb01 = nb(
    title="Architecture Walkthrough",
    description=(
        "A guided tour of the entire MH Agentic Research pipeline. "
        "Run this first to understand how RAG, multi-agent drafting, and "
        "consensus-based synthesis connect."
    ),
    cells=[
        markdown_cell("## Setup"),
        code_cell(CHDIR_PREAMBLE + """
from src.mh_research.utils import configure_logging
configure_logging(level='INFO', format='console')
print("Environment ready")\
"""),
        markdown_cell("## Load Config"),
        code_cell(
            """\
from src.mh_research.config.loader import get_mock_config
from rich import print as rprint

cfg = get_mock_config()
rprint(f"[bold]Pipeline Config[/bold]")
rprint(f"  Domain: {cfg.domain}")
rprint(f"  Mock mode: {cfg.mock_mode}")
rprint(f"  Models: {[m.name for m in cfg.models]}")
rprint(f"  Consensus threshold: {cfg.consensus.threshold:.0%}")
rprint(f"  Max rounds: {cfg.consensus.max_rounds}")\
"""
        ),
        markdown_cell("## Load Sample Case"),
        code_cell(
            """\
from src.mh_research.domains.neuropsychology import CaseLoader
loader = CaseLoader()
case = loader.load_sample()

print(f"Case ID: {case.case_id}")
print(f"Domain: {case.domain}")
print(f"\\nCase summary (first 500 chars):")
print(case.raw_input[:500])
print("\\nTest scores:")
for k, v in case.structured_data.get('test_scores', {}).items():
    print(f"  {k}: {v}")\
"""
        ),
        markdown_cell("## Initialize RAG Layer"),
        code_cell(
            """\
import tempfile
from src.mh_research.rag import VectorStore, KnowledgeGraph, GraphRAG
from src.mh_research.config.models import RAGConfig
from src.mh_research.training.rag_seeder import RAGSeeder

rag_config = RAGConfig()
vs = VectorStore(rag_config, persist_dir='/tmp/walkthrough_chroma')
kg = KnowledgeGraph()
seeder = RAGSeeder(vs, kg, mock_mode=True)
seeder.seed_synthetic_demo('neuropsychology')

print(f"Vector store documents: {vs.count('neuropsychology')}")
print(f"Knowledge graph nodes: {kg.node_count()}")
print(f"Knowledge graph edges: {kg.edge_count()}")

# Test retrieval
graph_rag = GraphRAG(vs, kg, rag_config)
result = graph_rag.retrieve("TBI working memory processing speed", "neuropsychology")
print(f"\\nRAG retrieval results: {len(result.chunks)} chunks")
for i, chunk in enumerate(result.chunks[:3]):
    print(f"  [{i+1}] {chunk[:80]}...")\
"""
        ),
        markdown_cell("## Initialize Agent Cohort"),
        code_cell(
            """\
from src.mh_research.models import ModelRegistry
from src.mh_research.agents import AgentCohort
from src.mh_research.agents.specialist_profiles import SPECIALIST_PROFILES

registry = ModelRegistry(cfg)
cohort = AgentCohort.from_config(cfg, registry, graph_rag)

print("Specialist agent cohort:")
for agent_id in cohort.agent_ids:
    role = next(m.role for m in cfg.models if m.name == agent_id)
    profile = SPECIALIST_PROFILES[role]
    print(f"\\n  {profile['role_label']}")
    print(f"  Strengths: {', '.join(profile['known_strengths'][:2])}")
    print(f"  Style: {profile['reasoning_style'][:60]}")\
"""
        ),
        markdown_cell("## Parallel Drafting"),
        code_cell(
            """\
import asyncio

async def show_drafts():
    drafts = await cohort.parallel_draft(case)
    print(f"Generated {len(drafts)} independent drafts:\\n")
    for draft in drafts:
        print(f"{'='*60}")
        print(f"Agent: {draft.agent_id} ({draft.agent_role})")
        print(f"Confidence: {draft.confidence:.2f}")
        print(f"Content preview:\\n{draft.content[:300]}")
        print(f"Position hash: {draft.position_hash[:12]}...")
    return drafts

drafts = asyncio.run(show_drafts())\
"""
        ),
        markdown_cell("## Consensus Engine"),
        code_cell(
            """\
from src.mh_research.orchestration import PipelineRunner

runner = PipelineRunner.from_config(cfg)

async def run_pipeline():
    return await runner.run(case)

output = asyncio.run(run_pipeline())

print("Pipeline Results:")
print(f"  Consensus reached: {output.consensus.reached}")
print(f"  Agreement: {output.consensus.agreement_score:.1%}")
print(f"  Rounds taken: {output.consensus.rounds_taken}")
print(f"  Confidence: {output.confidence:.2f}")
print(f"  Escalated: {output.escalated}")
print(f"  Processing time: {output.processing_time_ms:.0f}ms")\
"""
        ),
        markdown_cell("## Generated Report"),
        code_cell(
            """\
if 'diagnostic_impressions' in output.report:
    section = output.report['diagnostic_impressions']
    content = section.get('content', str(section)) if isinstance(section, dict) else str(section)
    print("DIAGNOSTIC IMPRESSIONS")
    print("=" * 40)
    print(content)
    print()
if 'recommendations' in output.report:
    section = output.report['recommendations']
    content = section.get('content', str(section)) if isinstance(section, dict) else str(section)
    print("RECOMMENDATIONS")
    print("=" * 40)
    print(content)\
"""
        ),
    ],
)

# ---------------------------------------------------------------------------
# Notebook 02: RAG Exploration
# ---------------------------------------------------------------------------

nb02 = nb(
    title="RAG Exploration",
    description=(
        "Explore the knowledge graph and vector retrieval system interactively. "
        "Visualize the clinical knowledge graph, run multi-hop traversals, and "
        "compare vector similarity search results."
    ),
    cells=[
        markdown_cell("## Setup + Seed"),
        code_cell(CHDIR_PREAMBLE + """
import asyncio
from src.mh_research.rag import VectorStore, KnowledgeGraph, GraphRAG
from src.mh_research.config.models import RAGConfig
from src.mh_research.training.rag_seeder import RAGSeeder
import networkx as nx
import matplotlib.pyplot as plt

rag_config = RAGConfig()
vs = VectorStore(rag_config, persist_dir='/tmp/rag_exploration_chroma')
kg = KnowledgeGraph()
seeder = RAGSeeder(vs, kg, mock_mode=True)
seeder.seed_synthetic_demo('neuropsychology')
print(f"Graph: {kg.node_count()} nodes, {kg.edge_count()} edges")\
"""),
        markdown_cell("## Visualize Knowledge Graph"),
        code_cell(
            """\
fig, ax = plt.subplots(figsize=(14, 10))
G = kg._graph  # access internal networkx graph
pos = nx.spring_layout(G, seed=42)

# Color nodes by type
color_map = {
    'diagnosis': '#ff6b6b',
    'symptom': '#ffd93d',
    'test': '#6bcb77',
    'syndrome': '#4d96ff',
    'factor': '#c77dff',
}
node_colors = [color_map.get(G.nodes[n].get('type', 'factor'), '#aaaaaa') for n in G.nodes()]
nx.draw(G, pos, ax=ax, with_labels=True, node_color=node_colors,
        node_size=2000, font_size=8, font_weight='bold', arrows=True,
        edge_color='gray', width=1.5)
plt.title("Neuropsychology Clinical Knowledge Graph", fontsize=14, fontweight='bold')
# Add legend
from matplotlib.patches import Patch
legend = [Patch(color=c, label=t) for t, c in color_map.items()]
ax.legend(handles=legend, loc='upper left')
plt.tight_layout()
plt.savefig('data/knowledge_graph_visualization.png', dpi=150, bbox_inches='tight')
plt.show()\
"""
        ),
        markdown_cell("## Multi-hop Graph Traversal"),
        code_cell(
            """\
print("Multi-hop query from 'mild_TBI' (max 2 hops):")
paths = kg.multi_hop_query('mild_TBI', max_hops=2)
for i, path in enumerate(paths[:10]):
    print(f"  Path {i+1}: {' -> '.join(path)}")
print(f"\\nTotal paths found: {len(paths)}")\
"""
        ),
        markdown_cell("## Vector Similarity Search"),
        code_cell(
            """\
queries = [
    "working memory deficit after traumatic brain injury",
    "depression confounding neuropsychological testing",
    "DSM-5 criteria for mild neurocognitive disorder",
]
grag = GraphRAG(vs, kg, rag_config)

for query in queries:
    docs, ids, scores = vs.query('neuropsychology', query, top_k=2)
    print(f"\\nQuery: '{query}'")
    for doc, score in zip(docs, scores):
        print(f"  [{score:.3f}] {doc[:80]}...")\
"""
        ),
        markdown_cell("## Full GraphRAG Retrieval"),
        code_cell(
            """\
result = grag.retrieve("post-concussion working memory processing speed", "neuropsychology")
print(f"GraphRAG result:")
print(f"  Vector chunks: {len(result.chunks)}")
print(f"  Graph paths: {len(result.graph_paths)}")
print(f"  Entity context: {list(result.entity_context.keys())}")
print(f"\\nTop chunk:")
if result.chunks:
    print(f"  {result.chunks[0]}")
print(f"\\nGraph paths found:")
for path in result.graph_paths[:5]:
    print(f"  {' -> '.join(path)}")\
"""
        ),
    ],
)

# ---------------------------------------------------------------------------
# Notebook 03: Consensus Analysis
# ---------------------------------------------------------------------------

nb03 = nb(
    title="Consensus Analysis",
    description=(
        "Analyze debate dynamics, agent convergence patterns, and vote weight evolution. "
        "Understand how the multi-agent consensus engine reaches agreement."
    ),
    cells=[
        markdown_cell("## Setup"),
        code_cell(CHDIR_PREAMBLE + """
import asyncio
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from src.mh_research.config.loader import get_mock_config
from src.mh_research.orchestration import PipelineRunner
from src.mh_research.domains.neuropsychology import CaseLoader

cfg = get_mock_config()
runner = PipelineRunner.from_config(cfg)
loader = CaseLoader()
case = loader.load_sample()\
"""),
        markdown_cell("## Run Pipeline and Capture Consensus Data"),
        code_cell(
            """\
output = asyncio.run(runner.run(case))
consensus = output.consensus

print("Consensus Summary:")
print(f"  Reached: {consensus.reached}")
print(f"  Agreement: {consensus.agreement_score:.1%}")
print(f"  Rounds: {consensus.rounds_taken}")
print(f"  Stability: {consensus.stability_score:.2f}")
print(f"  Escalated: {consensus.requires_escalation}")\
"""
        ),
        markdown_cell("## Per-Agent Vote Analysis"),
        code_cell(
            """\
votes = consensus.all_votes
if votes:
    vote_df = pd.DataFrame([{
        'agent': v.agent_id,
        'weight': v.vote_weight,
        'confidence': v.confidence,
        'position': v.position[:50] + '...' if len(v.position) > 50 else v.position,
        'n_supporting': len(v.supporting_arguments),
        'n_dissenting': len(v.dissenting_arguments),
    } for v in votes])

    print("Vote Distribution:")
    print(vote_df.to_string(index=False))

    # Visualize
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].bar(vote_df['agent'], vote_df['confidence'], color='steelblue')
    axes[0].axhline(y=0.8, color='red', linestyle='--', label='80% threshold')
    axes[0].set_title('Agent Confidence per Vote')
    axes[0].set_ylabel('Confidence')
    axes[0].legend()

    axes[1].pie(vote_df['weight'], labels=vote_df['agent'], autopct='%1.1f%%',
                colors=plt.cm.Set3.colors[:len(vote_df)])
    axes[1].set_title('Agent Vote Weights')

    plt.tight_layout()
    plt.savefig('data/consensus_analysis.png', dpi=150)
    plt.show()
else:
    print("No votes collected in this run.")\
"""
        ),
        markdown_cell("## Weight Tracker Simulation"),
        code_cell(
            """\
# Simulate 20 evaluation cases and watch weight evolution
from src.mh_research.consensus import WeightTracker
import numpy as np

agents = ['gpt4', 'claude', 'gemini', 'llama', 'mixtral']
wt = WeightTracker(agents, decay=0.95)

# Simulate: gpt4 and claude are more accurate
np.random.seed(42)
history = {a: [] for a in agents}

for case_i in range(20):
    for agent in agents:
        if agent in ('gpt4', 'claude'):
            accuracy_delta = np.random.normal(0.3, 0.1)
        else:
            accuracy_delta = np.random.normal(0.0, 0.15)
        wt.update(agent, accuracy_delta=accuracy_delta)
    weights = wt.get_weights()
    for a in agents:
        history[a].append(weights[a])

weight_df = pd.DataFrame(history)
weight_df.index.name = 'case'

plt.figure(figsize=(12, 5))
for agent in agents:
    plt.plot(weight_df[agent], marker='o', markersize=3, label=agent)
plt.axhline(y=0.2, color='gray', linestyle='--', alpha=0.5, label='Equal weight (0.2)')
plt.title('Agent Vote Weight Evolution Over Cases')
plt.xlabel('Evaluated Cases')
plt.ylabel('Normalized Weight')
plt.legend()
plt.tight_layout()
plt.savefig('data/weight_evolution.png', dpi=150)
plt.show()
print("Final weights:", {a: f"{wt.get_weights()[a]:.3f}" for a in agents})\
"""
        ),
        markdown_cell("## Confidence Scorer Analysis"),
        code_cell(
            """\
from src.mh_research.quality import ConfidenceScorer

scorer = ConfidenceScorer()
print("Confidence Weight Components:")
for component, weight in scorer.WEIGHTS.items():
    print(f"  {component}: {weight:.0%}")

# Simulate different consensus scenarios
scenarios = [
    {"name": "Strong consensus (round 1)", "agreement": 0.95, "stability": 1.0,
     "rounds": 1, "agent_conf": 0.90},
    {"name": "Moderate consensus (round 3)", "agreement": 0.82, "stability": 0.5,
     "rounds": 3, "agent_conf": 0.75},
    {"name": "Barely consensus (round 5)", "agreement": 0.80, "stability": 0.0,
     "rounds": 5, "agent_conf": 0.65},
    {"name": "No consensus (escalated)", "agreement": 0.60, "stability": 0.0,
     "rounds": 5, "agent_conf": 0.55},
]

from src.mh_research.config.types import ConsensusResult, AgentDraft, AgentVote
for s in scenarios:
    draft = AgentDraft(agent_id='gpt4', agent_role='analytical_reasoner',
                       round_number=s['rounds'], content='Test diagnosis.')
    vote = AgentVote(agent_id='gpt4', vote_weight=1.0, position='NCD',
                     confidence=s['agent_conf'], supporting_arguments=[], dissenting_arguments=[])
    result = ConsensusResult(
        reached=s['agreement'] >= 0.80, agreement_score=s['agreement'],
        rounds_taken=s['rounds'], stability_score=s['stability'],
        final_draft=draft, all_votes=[vote], requires_escalation=s['rounds'] == 5,
    )
    conf = scorer.score(result, max_rounds=5)
    human_review = scorer.requires_human_review(conf)
    print(f"\\n{s['name']}:")
    print(f"  Confidence: {conf:.3f} {'[HUMAN REVIEW]' if human_review else '[OK]'}")\
"""
        ),
    ],
)

# ---------------------------------------------------------------------------
# Notebook 04: Evaluation Results
# ---------------------------------------------------------------------------

nb04 = nb(
    title="Evaluation Results",
    description=(
        "Run and compare all 4 baselines against the full pipeline. "
        "Visualize performance across diagnostic accuracy, report completeness, "
        "guideline adherence, hallucination rate, and explainability."
    ),
    cells=[
        markdown_cell("## Setup"),
        code_cell(CHDIR_PREAMBLE + """
import asyncio
import pandas as pd
import matplotlib.pyplot as plt
from src.mh_research.config.loader import get_mock_config
from src.mh_research.domains.neuropsychology import CaseLoader

cfg = get_mock_config()
loader = CaseLoader()
case = loader.load_sample()

ground_truth = {
    "dsm5_code": "331.83",
    "diagnosis": "Mild NCD following TBI",
    "category": "neurocognitive",
}\
"""),
        markdown_cell("## Run Full Pipeline"),
        code_cell(
            """\
from src.mh_research.orchestration import PipelineRunner
from src.mh_research.evaluation.metrics import compute_all_metrics

runner = PipelineRunner.from_config(cfg)
pipeline_output = asyncio.run(runner.run(case))
pipeline_metrics = compute_all_metrics(
    pipeline_output, ground_truth,
    required_sections=['referral_reason','background_history','behavioral_observations',
                       'tests_administered','cognitive_functioning','memory_functioning',
                       'language_functioning','attention_executive','emotional_behavioral',
                       'diagnostic_impressions','recommendations'],
)
print("Full Pipeline Metrics:")
print(pipeline_metrics)\
"""
        ),
        markdown_cell("## Run Baselines"),
        code_cell(
            """\
from src.mh_research.evaluation.baselines.rag_only import RAGOnlyBaseline
from src.mh_research.evaluation.baselines.prompt_eng import PromptEngineeringBaseline
from src.mh_research.evaluation.baselines.cot_baseline import ChainOfThoughtBaseline
from src.mh_research.evaluation.baselines.finetune_only import FinetuneOnlyBaseline
from src.mh_research.models import ModelRegistry

registry = ModelRegistry(cfg)
gpt4_client = registry.get_client('gpt4')
vs = runner._rag._vs  # reuse the already-seeded vector store

baselines = {
    'rag_only': RAGOnlyBaseline(cfg, vs, gpt4_client),
    'finetune_only': FinetuneOnlyBaseline(cfg, gpt4_client),
    'prompt_engineering': PromptEngineeringBaseline(cfg, gpt4_client, variant='zero_shot'),
    'chain_of_thought': ChainOfThoughtBaseline(cfg, gpt4_client),
}

baseline_metrics = {}
for name, baseline in baselines.items():
    output = asyncio.run(baseline.run_case(case))
    metrics = compute_all_metrics(output, ground_truth,
        required_sections=['referral_reason','background_history','behavioral_observations',
                           'tests_administered','cognitive_functioning','memory_functioning',
                           'language_functioning','attention_executive','emotional_behavioral',
                           'diagnostic_impressions','recommendations'])
    baseline_metrics[name] = metrics
    print(f"{name}: overall={metrics.overall_score:.3f}")\
"""
        ),
        markdown_cell("## Comparison Table"),
        code_cell(
            """\
all_metrics = {**baseline_metrics, 'full_pipeline': pipeline_metrics}

metric_names = ['diagnostic_accuracy', 'report_completeness', 'guideline_adherence',
                'hallucination_rate', 'explainability_quality', 'consensus_stability', 'overall_score']

rows = []
for system, m in all_metrics.items():
    row = {'system': system}
    for metric in metric_names:
        row[metric] = getattr(m, metric)
    rows.append(row)

df = pd.DataFrame(rows).set_index('system')
print("\\n=== COMPARISON TABLE ===")
print(df.to_string(float_format='{:.3f}'.format))\
"""
        ),
        markdown_cell("## Visualization"),
        code_cell(
            """\
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

systems = list(all_metrics.keys())
colors = ['#ff6b6b', '#ffd93d', '#6bcb77', '#4d96ff', '#c77dff']

plot_metrics = [m for m in metric_names if m != 'overall_score']
for i, metric in enumerate(plot_metrics):
    ax = axes[i]
    values = [getattr(all_metrics[s], metric) for s in systems]
    bars = ax.bar(systems, values, color=colors[:len(systems)])
    ax.set_title(metric.replace('_', ' ').title())
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Score')
    ax.tick_params(axis='x', rotation=30)
    # Highlight full_pipeline
    idx = systems.index('full_pipeline') if 'full_pipeline' in systems else -1
    if idx >= 0:
        bars[idx].set_edgecolor('black')
        bars[idx].set_linewidth(2.5)

# Overall score in last subplot
ax = axes[-1]
overall_values = [getattr(all_metrics[s], 'overall_score') for s in systems]
bars = ax.bar(systems, overall_values, color=colors[:len(systems)])
ax.set_title('Overall Score (Composite)')
ax.set_ylim(0, 1.05)
ax.set_ylabel('Score')
ax.tick_params(axis='x', rotation=30)
idx = systems.index('full_pipeline') if 'full_pipeline' in systems else -1
if idx >= 0:
    bars[idx].set_edgecolor('black')
    bars[idx].set_linewidth(2.5)

plt.suptitle('System Comparison: Full Pipeline vs. Baselines\\n(Mock Mode — Replace with Real APIs for actual research)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('data/evaluation_comparison.png', dpi=150, bbox_inches='tight')
plt.show()\
"""
        ),
    ],
)

# ---------------------------------------------------------------------------
# Write all notebooks
# ---------------------------------------------------------------------------

notebooks = {
    "01_architecture_walkthrough.ipynb": nb01,
    "02_rag_exploration.ipynb": nb02,
    "03_consensus_analysis.ipynb": nb03,
    "04_evaluation_results.ipynb": nb04,
}

for filename, notebook in notebooks.items():
    path = NOTEBOOKS_DIR / filename
    with open(path, "w") as f:
        json.dump(notebook, f, indent=1)
    print(f"Created: {path}")

print("\\nAll notebooks generated.")
