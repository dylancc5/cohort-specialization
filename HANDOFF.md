# Handoff: mh-agentic-research — remaining work to a full run + results

Paste this whole file as the opening prompt of a fresh Claude Code session in
`/Users/kittenoverlord/projects/mh-agentic-research` (branch `main-unified`).

---

## Context

Multi-agent domain-specialization research pipeline (5 specialist LLM agents debate a
neuropsychology case to weighted consensus ≥80%, with PEFT + RAG + DPO training loops).
The goal is a full real (non-mock) run producing publishable results against the
baselines and metrics in `project-spec.md` §5.4.

A prior session fixed the infrastructure blockers and committed them:
- `4e9f03a` — dependency deadlock (`camel-ai[all]` bundled pinned pytest tooling as
  runtime deps of that extra; dropped `[all]`, capped Python `<3.13`, scoped uv
  resolution to darwin/arm64, added missing `jinja2`), plus a real `_paired_t_test_pure`
  logic bug and a silently-swallowed ImportError in `figures.py`.
- `3ab4f4b` — collapsed two competing agent-construction paths into one
  (`LLMSpecialistAgent`/`build_cohort`), fixing a dict/list crash, a
  `SPECIALIST_PROFILES` lookup keyed by model name instead of role, and adding the
  RAG integration that path was missing entirely.
- `bbaec7a` — `MLXClient` for local Apple Silicon inference (vLLM is CUDA-only and
  cannot run on this Mac; `mlx_lm.server` speaks the same OpenAI-compatible API).

**Current state: `pytest` is fully green — 199 passed, 3 skipped, 0 failed.**
Environment installs cleanly with `uv sync --extra training --extra dev --extra mlx-serving`.

Hardware: MacBook M5 Pro, 48GB RAM, 18 CPU / 20 GPU cores. Good for MLX local
inference and LoRA-scale fine-tuning; not for full-scale training. vLLM only works
as a client to a remote CUDA host over SSH tunnel.

**Everything below is verified against the code, with file:line references. Trust but
re-verify before acting — some of it is subtle.**

---

## Tier 0 — Do this first (5 minutes, prevents data loss)

1. **Three core files are untracked and have never been committed.** If this working
   tree is lost, so are they:
   - `scripts/generate_dataset.py` (~204 ln)
   - `src/mh_research/training/dataset_pipeline.py` (~191 ln)
   - `src/mh_research/training/synthetic_case_generator.py` (~366 ln)

   Also uncommitted: modifications to `src/mh_research/consensus/consensus_engine.py`
   and `vote_collector.py`. Review and commit all of it before touching anything else.
   Do NOT commit the 10 zero-byte `data/training/synthetic_*.jsonl` files — delete those
   (see item 12).

2. **No `.env` exists and zero API keys are set in the environment.** This gates every
   real run. `.env.example` is also stale/incomplete — it still documents `OLLAMA_BASE_URL`
   (the repo moved to vLLM/MLX) and is missing keys the code actually reads:
   `DEEPSEEK_API_KEY` (required for synthetic case generation), `GEMINI_API_KEY`,
   `QWEN_API_KEY`, `DASHSCOPE_API_KEY`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`.
   Fix `.env.example`, then ask the user to populate a real `.env`.

---

## Tier 1 — Scientific validity blockers

**Do not run any experiment for real until these are fixed. A run today would emit
numbers that look publishable and are not.**

3. **The Chain-of-Thought baseline is a hardcoded fake, even in real mode.**
   `evaluation/baselines/cot_baseline.py:43-49` — in `--no-mock` it logs
   `cot_baseline_real_not_implemented` and returns the literal string
   `"CoT analysis for {case_id} (real mode not implemented)"` with a fixed
   `confidence=0.70` and `stability_score=1.0`. It IS wired into the harness
   (`harness.py:40`). CoT-vs-multi-agent is baseline #4 in `project-spec.md` §5.4 and
   is arguably the single most important comparison in the whole project — it isolates
   the value of debate. Implement it for real (one GPT-4 call with a CoT prompt, no
   debate). The hardcoded `stability_score=1.0` also inflates that baseline's
   `consensus_stability` and `inter_rater_reliability` scores against the pipeline.

4. **The fine-tuning-only baseline's fine-tuning step is stubbed**
   (`baselines/finetune_only.py:24`). Spec §5.4 baseline #2 calls for a domain-adapted
   GPT-3.5-turbo via the OpenAI fine-tuning API. `training/api_finetuner.py`'s
   `fine_tune_openai` IS real and can produce the model; wire it, or explicitly
   descope this baseline in the writeup.

5. **Four duplicate shadow baseline files exist and are stubs in both modes** —
   `rag_baseline.py:52,56`, `finetuning_baseline.py:37,43`, `prompt_baseline.py:45,52`.
   They are NOT used by the harness (which uses `rag_only.py`, `finetune_only.py`,
   `prompt_eng.py`, `cot_baseline.py`). Delete them; they're a trap for the next reader.

6. **The evaluation corpus is one synthetic case.** `data/cases/` contains exactly one
   neuropsych case (`sample_case.json`, `DEMO-001`, a synthetic mTBI vignette),
   `data/raw/` is empty. Every metric today is n=1. **This is the hardest problem in the
   project and it is a research-design decision, not a coding task — surface it to the
   user before writing code.** Specifically: `scripts/generate_dataset.py` produces
   synthetic cases via DeepSeek-Reasoner for *training* data. Reusing that generator to
   also produce the *eval* corpus, then grading with the regex metrics in item 8, would
   mean the headline result is "LLM-generated cases, LLM-generated answers, graded by
   keyword matching" — which does not support the spec's claims. Options to put to the
   user: (a) source a real labeled corpus, (b) get expert-labeled ground truth on
   synthetic cases, (c) use a public benchmark as the primary result (see item 16),
   (d) explicitly reframe the contribution as an architecture/systems paper with a
   demonstration rather than an empirical-accuracy claim.

7. **Ground-truth key mismatch silently zeroes out ablation accuracy.**
   `scripts/run_ablation.py:33` reads `metadata.ground_truth`; `sample_case.json`
   provides `ground_truth_diagnosis`. Result: ground truths come back `{}` and
   `diagnostic_accuracy` returns the constant 0.5 (`metrics.py:47-48`) for every
   ablation config — so the ablation table would show all configs tied, and it would
   look like a finding. `run_evaluation.py:46-65` uses the correct key. Unify them.

8. **The metrics are keyword/regex heuristics with known defects** (`metrics.py`):
   - `_claim_supported` (:193) counts a claim as supported if *any* digit substring
     appears anywhere in the reference text — so hallucination_rate is far too lenient.
   - `report_completeness` docstring says a section needs ≥50 words; the code checks
     ≥10 (:94).
   - `inter_rater_reliability` (:311) is just the mean `stability_score`, not Fleiss
     kappa as the docstring claims. Either implement kappa or fix the name/docstring —
     as-is it would be a false claim in a paper.
   - ECE is computed per-case from a single confidence value (:380), which is
     degenerate; calibration needs to be binned across the full case set.
   Decide with the user which of these to fix vs. document as limitations. At minimum
   the docstring/name mismatches must not survive into a writeup.

9. **No determinism anywhere in the eval path.** No global seed, no pinned temperature
   (`configs/default.yaml` sets `temperature: 0.7` for all 5 agents). The only seeds in
   the repo are `stats.py:96`'s bootstrap seed and hardcoded 42s in
   `generate_figures.py`/`generate_notebooks.py`. For reproducible results you need a
   `--seed` flag threaded through, and temperature pinned (or N repeated runs with
   variance reported — better, and more honest, for a stochastic multi-agent system).

---

## Tier 2 — The training half is disconnected from the generation half

10. **`scripts/run_training.py` never consumes the generated dataset.** It calls
    `pipeline.run(cases=[], phases=...)` with a hardcoded empty list (:83). It declares
    a `--corpus` option (:21) that is never referenced in the function body. There is no
    `--dataset` flag. So `generate_dataset.py`'s JSONL output feeds nothing. This is the
    main structural gap: the two halves of the training story do not connect. Wire the
    generated SFT/DPO JSONL into phases 1/3/4.

11. **Every trainer silently degrades to `status="stub"` instead of failing.**
    `peft_trainer.py:48-58`, `dpo_trainer.py:50-58`, `reasoning_trainer.py:97`,
    `calibration_trainer.py:102,150`, `pipeline.py:197`, `api_alignment.py:65,89,93,120-126`
    all catch ImportError/Exception and return a stub job object. A training run with
    missing deps or bad inputs therefore reports success having trained nothing. Make
    these fail loudly (or at minimum return a distinguishable status the caller checks
    and surfaces). This is the most likely way to waste a long run and not notice.
    Note `calibration_trainer.py:93-103`'s legacy `str` path returns `status="stub"`
    *unconditionally* — and that is the path `pipeline.py` actually calls.

12. **The DPO half has never produced a single output row.** All 5
    `data/training/synthetic_dpo_*.jsonl` are 0 bytes (and 3 of 5 `synthetic_cot_*`
    are too). Root cause to investigate: `dataset_pipeline.py:127` calls
    `extract_from_result` without `round_history` (there's a comment at :126
    acknowledging it), which permanently disables the `_round_evolution` pair source —
    only `_consensus_vs_minority` and `_high_vs_low_confidence` can fire. Combined with
    the `chosen_score > rejected_score` filter at :159, that may be yielding nothing.
    Delete the empty files and verify a real run produces non-empty DPO pairs.

13. **Phase 4 DPO can't run in real mode.** `run_training.py:80-81` comments that
    `pipeline.consensus_results` must be set externally via PipelineRunner — nothing
    does this. In mock mode it injects 3 fabricated results (:53-79).

14. Minor, but affects any efficiency claim: `generate_dataset.py` has dead imports
    (`ReasoningTrainer` :57, `ModelConfig`/`ModelRegistry` :53-54) and its
    `_DatasetOnlyTrainer` (:181-200) duplicates `ReasoningTrainer.build_cot_dataset`
    verbatim, minus the length-mismatch validation at `reasoning_trainer.py:44`. Also,
    `synthetic_case_generator.generate_batch` (:299-303) fires all N cases concurrently
    with **no rate limiting** (unlike the pipeline stage, which is semaphore-bounded) —
    this will hit provider rate limits on any real batch above a handful of cases.

---

## Tier 3 — Infrastructure needed to actually collect results

15. **Cost tracking is completely unwired.** `CostTracker` is instantiated once
    (`ablation.py:83`) and `.record()` is never called anywhere in `src/` or `scripts/`.
    So `cost_report()` always returns 0 tokens / $0.00. The pricing YAML and aggregation
    logic are complete — only the call sites are missing. Without this the cost/quality
    Pareto figure (`figures.py:289`) is meaningless and `figures.py:145` falls back to
    `num_calls` as a compute proxy. Wire `.record()` into the model clients or
    `PipelineRunner`.

16. **Reproducibility manifests aren't generated for real experiments.**
    `evaluation/run_manifest.py` is genuinely good — it captures run_id, git commit,
    full config snapshot, model versions, sha256 dataset hashes, per-case records, and
    writes a `.sha256` sidecar. But `ManifestBuilder` is only used in `scripts/demo.py:44`
    and its unit test. None of `run_evaluation.py` / `run_benchmark.py` /
    `run_ablation.py` build one. Wire it into all three. (Note its `total_tokens` field
    depends on the unwired cost path in item 15.) Also `run_ablation.py` prints results
    but never persists them to disk at all.

17. **Debate-round tokens are never counted.** `consensus_engine.py:91-95` documents
    this: only vote tokens are accumulated; collaborative/adversarial phase tokens
    require plumbing through `CollaborativePhase`/`AdversarialPhase`. Any token-budget
    enforcement or cost figure is undercounting by most of the actual spend.

18. **The external benchmarks are unreachable and mostly ungettable.** No `run_*` script
    invokes any adapter. Beyond that:
    - `ehrshot.py:29` and `medalign.py:39` load Stanford datasets that are **gated behind
      a data-use agreement / application**. Worse, both swallow all exceptions and return
      `([], [])` (`ehrshot.py:40-49`, `medalign.py:53-58`) — a failed or unauthorized
      download is indistinguishable from an empty benchmark.
    - `healthbench.py:25-37` expects local files at `data/benchmarks/healthbench/{split}.jsonl`;
      **that directory does not exist**. This is the only adapter that raises.
    - `inspect_adapter.py:65` is the only one with a working public fallback
      (`bigbio/med_qa`) — but MedQA is multiple-choice QA, a different modality from
      neuropsych report generation, so it doesn't substitute cleanly.
    Ask the user which benchmarks they actually have or can get access to before
    building anything here. At minimum, make the silent `([], [])` swallows raise.

19. **The RAG knowledge base is 5 hand-written paragraphs.**
    `training/rag_seeder.py:17` `_SYNTHETIC_NEUROPSYCHOLOGY_DOCS` — short synthetic
    blurbs tagged `source: "synthetic_demo"` (TBI profiles, DSM-5 mild NCD criteria).
    `data/raw/` is empty. No real clinical content, DSM-5 text, test norms, or literature
    ships in the repo (understandably — most of it is licensed). `scripts/seed_rag.py`
    has a real `--corpus <dir>` ingestion path ready to go; it just needs a corpus.
    Since the whole thesis is that RAG + specialization beats generic prompting, a
    5-paragraph KB materially weakens the result. Raise with the user.

---

## Tier 4 — Then actually run it

20. `generate_dataset.py` smoke test: `--no-mock --n-cases 3` with `DEEPSEEK_API_KEY`
    set. Verify non-empty, schema-valid CoT **and DPO** JSONL (see item 12). Then scale.
    Note `--mock` defaults to **True**, so a forgotten flag silently produces mock data.
21. MLX smoke test: `mlx_lm.server --model mlx-community/Llama-3.1-8B-Instruct-4bit
    --port 8080`, then drive `MLXClient` end-to-end. Downloads several GB. The config
    entry exists but is commented out in `configs/default.yaml`.
22. Full experiment matrix: baselines + pipeline + the 8 ablation configs defined at
    `ablation.py:118-135` (`full_pipeline`, `no_adversarial`, `3_agents`, `1_round`,
    `no_rag`, `no_nudge`, `3_collab_turns`, `minimal`).
23. Generate figures/tables (`scripts/generate_figures.py`; note `--mock` fabricates
    synthetic results with seed 42 at :48,147 — do not confuse those with real output),
    run `stats.py` significance tests, and write up results with limitations.

---

## Suggested order

Tier 0 → Tier 1 items 3/5/7 (cheap, high-impact correctness) → **stop and get user
decisions on items 6, 8, 18, 19** (research-design calls a coding agent shouldn't make
alone) → Tier 2 (10, 11, 12) → Tier 3 (15, 16) → Tier 4.

## Working agreements

- Run `pytest` after each change; the suite is green at 199 passed / 3 skipped and
  should stay that way.
- Anything that spends real API credits or downloads multi-GB weights: confirm with the
  user first.
- Don't push to origin without being asked. Local `main-unified` is currently 3 commits
  ahead of `origin/main-unified`, unpushed, deliberately.
- When something in this document turns out to be wrong, say so and correct it rather
  than building on it.


---

# ADDENDUM — what the real MLX run revealed (and what it could not settle)

Four local MLX runs (free, no paid provider) were made after the execution record above.
They found three further defects and left one question open. Raw evidence is preserved at
`scratchpad/mlx_round_history.json` and `mlx_result2.json`.

## Fixed and verified

1. **Free local runs were billed at paid-API rates.** `CostTracker` priced by exact name
   with a $10/$30 fallback, so the five MLX agents reported **$2.27** for a run that cost
   nothing. Now priced by `provider`, not by name — a hosted Llama still costs money.
   Verified live: the same run now reports `cost_usd: 0.0`.
2. **Domain files silently override the config you pass.** `configs/mlx_local.yaml` asked
   for `max_rounds: 2` and ran 5. The precedence is deliberate; the silence was not. Now
   logged. Verified live — the run emits `config_domain_override` for both
   `consensus.threshold` and `consensus.max_rounds`.
3. **`_check_stability` compared md5 of the entire draft.** Any model at temperature > 0
   rewords every round, so the hash always changed. Mock drafts are byte-identical, which
   is why the suite was green over it. Replaced with word-overlap on the position.

## Open — non-termination is NOT explained by (3)

The stability fix did not change the outcome: still 5 rounds, 85 calls, consensus not
reached. The measured per-round data says why, and says the constant should not be tuned:

| round transition | agreement | round-over-round Jaccard |
|---|---|---|
| 1 → 2 | 1.00 | 0.556 |
| 2 → 3 | 1.00 | 0.276 |
| 3 → 4 | 0.60 | 0.443 |
| 4 → 5 | 1.00 | 0.458 |

Threshold 0.85, `stability_window` 2. Two independent causes, neither a simple bug:

- Agreement genuinely **dips to 0.60 at round 3**, resetting the stability counter. The
  debate really does move; this is not an artifact.
- Jaccard values **straddle any plausible threshold** (0.276–0.556, three of four inside
  0.44–0.56). A constant placed anywhere in that band makes termination a coin flip on
  wording. **Do not tune the constant** — the conclusion is that full-draft prose overlap
  is the wrong signal for "did this agent move?", not that 0.45 is the wrong number.

The principled alternative is comparing the *position* round-over-round rather than the
prose. That was not implemented because this substrate cannot validate it (below).

## Why MLX cannot close this, and where to resume

The 8B model **cannot produce output the pipeline can parse into structure**:
`report_validation_failed` with 9 missing required fields, and the final report is
`{"raw_output": ..., "error": ...}` — hence `report_sections_with_content: 0`. Anything
downstream of report parsing is unmeasurable on this substrate.

Two things did work, and are real results:
- **Vote parsing succeeded.** Confidences are the model's own 0.8, not the 0.5 parser
  default. The five identical positions are genuine homogeneity — one model wearing five
  prompts — exactly the limitation documented in `configs/mlx_local.yaml`'s header.
- **DPO extraction produced 10 usable pairs, 0 with identical chosen/rejected text**, from
  a real (non-mock) run.

**Resume here** with a frontier model, in this order: (a) confirm report parsing succeeds
on real output; (b) re-measure the agreement/Jaccard table; (c) only then decide the
stability signal. Item 12's "MLX writes a DPO JSONL" check passes; the implied "MLX is a
sufficient substrate for the whole pipeline" does not.
