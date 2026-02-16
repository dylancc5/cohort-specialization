# Agent Task: Analysis Notebooks
**Wave 4 — Depends on: all previous modules (01–12). Run after Wave 3 completes.**

---

## Your Job

Create **4 Jupyter notebooks** that demonstrate and analyze the pipeline interactively. These are research analysis notebooks — they should actually run and produce meaningful output using `mock_mode=True`.

---

## Project Context

**Working directory:** `/Users/kittenoverlord/projects/mh-agentic-research`

**All modules are fully built by the time this runs.**

**Notebooks location:** `notebooks/`

---

## Files to Create

### 1. `notebooks/01_architecture_walkthrough.ipynb`

A guided tour of the entire pipeline architecture. Run this first to understand how everything connects.

**Cells:**

```python
# Cell 1: Setup
import sys
sys.path.insert(0, '..')
from src.mh_research.utils import configure_logging
configure_logging(level='INFO', format='console')
print("Environment ready")
```

```python
# Cell 2: Load Config
from src.mh_research.config.loader import get_mock_config
from rich import print as rprint

cfg = get_mock_config()
rprint(f"[bold]Pipeline Config[/bold]")
rprint(f"  Domain: {cfg.domain}")
rprint(f"  Mock mode: {cfg.mock_mode}")
rprint(f"  Models: {[m.name for m in cfg.models]}")
rprint(f"  Consensus threshold: {cfg.consensus.threshold:.0%}")
rprint(f"  Max rounds: {cfg.consensus.max_rounds}")
```

```python
# Cell 3: Load Sample Case
from src.mh_research.domains.neuropsychology import CaseLoader
loader = CaseLoader()
case = loader.load_sample()

print(f"Case ID: {case.case_id}")
print(f"Domain: {case.domain}")
print(f"\nCase summary (first 500 chars):")
print(case.raw_input[:500])
print("\nTest scores:")
for k, v in case.structured_data.get('test_scores', {}).items():
    print(f"  {k}: {v}")
```

```python
# Cell 4: Initialize RAG Layer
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
print(f"\nRAG retrieval results: {len(result.chunks)} chunks")
for i, chunk in enumerate(result.chunks[:3]):
    print(f"  [{i+1}] {chunk[:80]}...")
```

```python
# Cell 5: Initialize Agent Cohort
from src.mh_research.models import ModelRegistry
from src.mh_research.agents import AgentCohort
from src.mh_research.agents.specialist_profiles import SPECIALIST_PROFILES

registry = ModelRegistry(cfg)
cohort = AgentCohort.from_config(cfg, registry, graph_rag)

print("Specialist agent cohort:")
for agent_id in cohort.agent_ids:
    role = next(m.role for m in cfg.models if m.name == agent_id)
    profile = SPECIALIST_PROFILES[role]
    print(f"\n  {profile['role_label']}")
    print(f"  Strengths: {', '.join(profile['known_strengths'][:2])}")
    print(f"  Style: {profile['reasoning_style'][:60]}")
```

```python
# Cell 6: Parallel Drafting
import asyncio

async def show_drafts():
    drafts = await cohort.parallel_draft(case)
    print(f"Generated {len(drafts)} independent drafts:\n")
    for draft in drafts:
        print(f"{'='*60}")
        print(f"Agent: {draft.agent_id} ({draft.agent_role})")
        print(f"Confidence: {draft.confidence:.2f}")
        print(f"Content preview:\n{draft.content[:300]}")
        print(f"Position hash: {draft.position_hash[:12]}...")
    return drafts

drafts = asyncio.run(show_drafts())
```

```python
# Cell 7: Consensus Engine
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
print(f"  Processing time: {output.processing_time_ms:.0f}ms")
```

```python
# Cell 8: Generated Report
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
    print(content)
```

### 2. `notebooks/02_rag_exploration.ipynb`

Explore the knowledge graph and vector retrieval interactively.

**Cells:**

```python
# Cell 1: Setup + seed
import sys, asyncio
sys.path.insert(0, '..')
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
print(f"Graph: {kg.node_count()} nodes, {kg.edge_count()} edges")
```

```python
# Cell 2: Visualize knowledge graph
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
plt.savefig('../data/knowledge_graph_visualization.png', dpi=150, bbox_inches='tight')
plt.show()
```

```python
# Cell 3: Multi-hop graph traversal
print("Multi-hop query from 'mild_TBI' (max 2 hops):")
paths = kg.multi_hop_query('mild_TBI', max_hops=2)
for i, path in enumerate(paths[:10]):
    print(f"  Path {i+1}: {' → '.join(path)}")
print(f"\nTotal paths found: {len(paths)}")
```

```python
# Cell 4: Vector similarity search
queries = [
    "working memory deficit after traumatic brain injury",
    "depression confounding neuropsychological testing",
    "DSM-5 criteria for mild neurocognitive disorder",
]
grag = GraphRAG(vs, kg, rag_config)

for query in queries:
    docs, ids, scores = vs.query('neuropsychology', query, top_k=2)
    print(f"\nQuery: '{query}'")
    for doc, score in zip(docs, scores):
        print(f"  [{score:.3f}] {doc[:80]}...")
```

```python
# Cell 5: Full GraphRAG retrieval
result = grag.retrieve("post-concussion working memory processing speed", "neuropsychology")
print(f"GraphRAG result:")
print(f"  Vector chunks: {len(result.chunks)}")
print(f"  Graph paths: {len(result.graph_paths)}")
print(f"  Entity context: {list(result.entity_context.keys())}")
print(f"\nTop chunk:")
if result.chunks:
    print(f"  {result.chunks[0]}")
print(f"\nGraph paths found:")
for path in result.graph_paths[:5]:
    print(f"  {' → '.join(path)}")
```

### 3. `notebooks/03_consensus_analysis.ipynb`

Analyze debate dynamics, convergence patterns, and weight evolution.

**Cells:**

```python
# Cell 1: Setup
import sys, asyncio
sys.path.insert(0, '..')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from src.mh_research.config.loader import get_mock_config
from src.mh_research.orchestration import PipelineRunner
from src.mh_research.domains.neuropsychology import CaseLoader

cfg = get_mock_config()
runner = PipelineRunner.from_config(cfg)
loader = CaseLoader()
case = loader.load_sample()
```

```python
# Cell 2: Run pipeline and capture consensus data
output = asyncio.run(runner.run(case))
consensus = output.consensus

print("Consensus Summary:")
print(f"  Reached: {consensus.reached}")
print(f"  Agreement: {consensus.agreement_score:.1%}")
print(f"  Rounds: {consensus.rounds_taken}")
print(f"  Stability: {consensus.stability_score:.2f}")
print(f"  Escalated: {consensus.requires_escalation}")
```

```python
# Cell 3: Per-agent vote analysis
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
    plt.savefig('../data/consensus_analysis.png', dpi=150)
    plt.show()
```

```python
# Cell 4: Weight tracker simulation
# Simulate 10 evaluation cases and watch weight evolution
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
plt.savefig('../data/weight_evolution.png', dpi=150)
plt.show()
print("Final weights:", {a: f"{wt.get_weights()[a]:.3f}" for a in agents})
```

```python
# Cell 5: Confidence scorer analysis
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
    print(f"\n{s['name']}:")
    print(f"  Confidence: {conf:.3f} {'⚠ HUMAN REVIEW' if human_review else '✓ OK'}")
```

### 4. `notebooks/04_evaluation_results.ipynb`

Run and compare all 4 baselines against the full pipeline.

**Cells:**

```python
# Cell 1: Setup
import sys, asyncio, pandas as pd, matplotlib.pyplot as plt
sys.path.insert(0, '..')
from src.mh_research.config.loader import get_mock_config
from src.mh_research.domains.neuropsychology import CaseLoader

cfg = get_mock_config()
loader = CaseLoader()
case = loader.load_sample()

ground_truth = {
    "dsm5_code": "331.83",
    "diagnosis": "Mild NCD following TBI",
    "category": "neurocognitive",
}
```

```python
# Cell 2: Run full pipeline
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
print(pipeline_metrics)
```

```python
# Cell 3: Run baselines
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
    print(f"{name}: overall={metrics.overall_score:.3f}")
```

```python
# Cell 4: Comparison table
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
print("\n=== COMPARISON TABLE ===")
print(df.to_string(float_format='{:.3f}'.format))
```

```python
# Cell 5: Visualization
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

systems = list(all_metrics.keys())
colors = ['#ff6b6b', '#ffd93d', '#6bcb77', '#4d96ff', '#c77dff']

plot_metrics = [m for m in metric_names if m != 'overall_score']
for i, metric in enumerate(plot_metrics):
    ax = axes[i]
    values = [getattr(all_metrics[s], metric) for s in systems]
    bars = ax.bar(systems, values, color=colors)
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
bars = ax.bar(systems, overall_values, color=colors)
ax.set_title('Overall Score (Composite)')
ax.set_ylim(0, 1.05)
ax.set_ylabel('Score')
ax.tick_params(axis='x', rotation=30)
if idx >= 0:
    bars[idx].set_edgecolor('black')
    bars[idx].set_linewidth(2.5)

plt.suptitle('System Comparison: Full Pipeline vs. Baselines\n(Mock Mode — Replace with Real APIs for actual research)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('../data/evaluation_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
```

---

## Implementation Notes

1. Create each notebook as a proper `.ipynb` file using `nbformat` or write JSON directly. The cells above specify the code content — wrap each in proper notebook cell JSON structure.
2. Each notebook must have a markdown cell at the top explaining its purpose.
3. All notebooks must run successfully with `mock_mode=True` from the project root.
4. The visualization cells should save figures to `data/` for reference.
5. Add `"metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}` to each notebook.

---

## Verification

```bash
cd /Users/kittenoverlord/projects/mh-agentic-research

# Install jupyter if not already
pip install jupyter nbconvert

# Execute each notebook and verify it runs without errors
jupyter nbconvert --to notebook --execute notebooks/01_architecture_walkthrough.ipynb --output /tmp/nb01_out.ipynb
jupyter nbconvert --to notebook --execute notebooks/02_rag_exploration.ipynb --output /tmp/nb02_out.ipynb
jupyter nbconvert --to notebook --execute notebooks/03_consensus_analysis.ipynb --output /tmp/nb03_out.ipynb
jupyter nbconvert --to notebook --execute notebooks/04_evaluation_results.ipynb --output /tmp/nb04_out.ipynb

echo "All notebooks executed successfully"
```
