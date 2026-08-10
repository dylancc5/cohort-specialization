# External benchmark data

This directory is where gated / manually-downloaded benchmark data goes. It ships
empty on purpose — none of these datasets can be redistributed with the repo.

## healthbench/
Download from https://github.com/openai/healthbench and place the split files here
as `test.jsonl` (or `test.json`). `HealthBenchAdapter` raises
`BenchmarkUnavailableError` until they exist.

## EHRSHOT / MedAlign
Both are gated behind a Stanford data-use agreement and are loaded through
HuggingFace `datasets` rather than from this directory. Apply for access first;
until then their adapters raise `BenchmarkUnavailableError`, which is deliberately
distinguishable from "the benchmark contains no cases".

## MedQA
`InspectAdapter` falls back to the public `bigbio/med_qa` dataset, which needs no
application. Note it is multiple-choice QA — a different modality from neuropsych
report generation — so it does not substitute cleanly for the others.
