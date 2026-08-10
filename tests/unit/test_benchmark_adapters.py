"""Tests for benchmark adapters — all run without real dataset files."""
from __future__ import annotations

import json

import pytest

from src.mh_research.evaluation.benchmarks.errors import BenchmarkUnavailableError

from src.mh_research.config.types import DomainCase


# ── HealthBenchAdapter ──────────────────────────────────────────────────


class TestHealthBenchAdapter:
    def test_raises_when_no_data(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        from src.mh_research.evaluation.benchmarks.healthbench import HealthBenchAdapter

        with pytest.raises(BenchmarkUnavailableError, match="HealthBench data not found"):
            HealthBenchAdapter().load_cases()

    def test_raises_when_split_missing(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "data" / "benchmarks" / "healthbench").mkdir(parents=True)
        from src.mh_research.evaluation.benchmarks.healthbench import HealthBenchAdapter

        with pytest.raises(BenchmarkUnavailableError, match="not found at"):
            HealthBenchAdapter().load_cases(split="missing_split")

    def test_convert_messages_format(self):
        from src.mh_research.evaluation.benchmarks.healthbench import HealthBenchAdapter

        record = {
            "case_id": "hb-001",
            "messages": [
                {"role": "system", "content": "You are a doctor."},
                {"role": "user", "content": "What is the diagnosis?"},
                {"role": "user", "content": "Patient is 45 years old."},
            ],
        }
        case = HealthBenchAdapter().convert_to_domain_case(record)
        assert isinstance(case, DomainCase)
        assert case.case_id == "hb-001"
        assert "What is the diagnosis?" in case.raw_input
        assert "Patient is 45 years old." in case.raw_input
        assert case.metadata["source"] == "healthbench"

    def test_convert_prompt_fallback(self):
        from src.mh_research.evaluation.benchmarks.healthbench import HealthBenchAdapter

        case = HealthBenchAdapter().convert_to_domain_case(
            {"case_id": "hb-002", "prompt": "Analyze this patient"}
        )
        assert case.raw_input == "Analyze this patient"

    def test_convert_uses_hb_unknown_for_missing_id(self):
        from src.mh_research.evaluation.benchmarks.healthbench import HealthBenchAdapter

        case = HealthBenchAdapter().convert_to_domain_case({})
        assert case.case_id == "hb_unknown"

    def test_load_cases_from_jsonl(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        benchmark_dir = tmp_path / "data" / "benchmarks" / "healthbench"
        benchmark_dir.mkdir(parents=True)
        records = [{"case_id": f"hb-{i}", "prompt": f"Case {i}"} for i in range(5)]
        (benchmark_dir / "test.jsonl").write_text(
            "\n".join(json.dumps(r) for r in records)
        )

        from src.mh_research.evaluation.benchmarks.healthbench import HealthBenchAdapter

        cases = HealthBenchAdapter().load_cases(split="test", max_cases=3)
        assert len(cases) == 3
        assert cases[0].case_id == "hb-0"

    def test_load_cases_skips_blank_lines_and_bad_json(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        benchmark_dir = tmp_path / "data" / "benchmarks" / "healthbench"
        benchmark_dir.mkdir(parents=True)
        content = (
            '{"case_id": "hb-0", "prompt": "Good"}\n'
            "\n"
            "not-valid-json\n"
            '{"case_id": "hb-1", "prompt": "Also good"}\n'
        )
        (benchmark_dir / "test.jsonl").write_text(content)

        from src.mh_research.evaluation.benchmarks.healthbench import HealthBenchAdapter

        cases = HealthBenchAdapter().load_cases(split="test")
        assert len(cases) == 2


# ── EHRSHOTAdapter ──────────────────────────────────────────────────────


class TestEHRSHOTAdapter:
    def test_raises_rather_than_returning_empty(self, tmp_path, monkeypatch):
        """An unreachable gated dataset must not look like an empty benchmark.

        EHRSHOT sits behind a Stanford data-use agreement, so the unauthorised case
        is the likely one. Returning ([], []) let a benchmark run report "0 cases
        evaluated" as a success.
        """
        monkeypatch.chdir(tmp_path)
        from src.mh_research.evaluation.benchmarks.ehrshot import EHRSHOTAdapter

        with pytest.raises(BenchmarkUnavailableError):
            EHRSHOTAdapter().load_cases()

    def test_to_domain_case(self):
        from src.mh_research.evaluation.benchmarks.ehrshot import EHRSHOTAdapter

        record = {
            "patient_id": "p-001",
            "task": "mortality_1yr",
            "label": 1,
            "features": ["icd10:I10", "icd10:E11"],
            "age": 72,
            "note": "Patient with mortality_1yr task",
        }
        adapter = EHRSHOTAdapter()
        case = adapter._to_domain_case(record, 0)
        assert case.case_id == "ehrshot_0"
        assert case.domain == "neuropsychology"
        assert case.metadata["source"] == "ehrshot"


# ── MedAlignAdapter ─────────────────────────────────────────────────────


class TestMedAlignAdapter:
    def test_raises_rather_than_returning_empty(self, tmp_path, monkeypatch):
        """Same gating as EHRSHOT: failure must be distinguishable from emptiness."""
        monkeypatch.chdir(tmp_path)
        from src.mh_research.evaluation.benchmarks.medalign import MedAlignAdapter

        with pytest.raises(BenchmarkUnavailableError):
            MedAlignAdapter().load_cases()

    def test_to_domain_case(self):
        from src.mh_research.evaluation.benchmarks.medalign import MedAlignAdapter

        record = {
            "instruction": "Summarize this note",
            "note": "Patient presents with cognitive decline",
        }
        adapter = MedAlignAdapter()
        case = adapter._to_domain_case(record, 0)
        assert case.case_id == "medalign_0"
        assert "Summarize this note" in case.raw_input
        assert case.metadata["source"] == "medalign"


# ── INSPECTAdapter ──────────────────────────────────────────────────────


class TestINSPECTAdapter:
    def test_import_always_succeeds(self):
        from src.mh_research.evaluation.benchmarks.inspect_adapter import INSPECTAdapter

        assert INSPECTAdapter is not None


# ── __init__ exports ────────────────────────────────────────────────────


class TestBenchmarksInit:
    def test_all_adapters_importable(self):
        from src.mh_research.evaluation.benchmarks import (
            EHRSHOTAdapter,
            HealthBenchAdapter,
            INSPECTAdapter,
            MedAlignAdapter,
        )

        assert HealthBenchAdapter is not None
        assert EHRSHOTAdapter is not None
        assert MedAlignAdapter is not None
        assert INSPECTAdapter is not None


class TestBenchmarkCLIWiring:
    """No script could reach these adapters before; run_benchmark --benchmark can."""

    def test_all_adapters_are_addressable_from_the_cli(self):
        from scripts.run_benchmark import BENCHMARK_ADAPTERS
        from src.mh_research.evaluation import benchmarks

        for name, class_name in BENCHMARK_ADAPTERS.items():
            assert hasattr(benchmarks, class_name), f"{name} -> {class_name} not exported"

    def test_unavailable_benchmark_raises_instead_of_yielding_zero_cases(self, tmp_path, monkeypatch):
        import click
        import pytest as _pytest

        monkeypatch.chdir(tmp_path)
        from scripts.run_benchmark import load_benchmark

        # A ClickException surfaces the reason and exits non-zero, rather than
        # letting the run proceed and report "0 cases evaluated" as a success.
        with _pytest.raises(click.ClickException, match="HealthBench data not found"):
            load_benchmark("healthbench", max_cases=5)
