"""Benchmark dataset adapters."""

from src.mh_research.evaluation.benchmarks.healthbench import HealthBenchAdapter
from src.mh_research.evaluation.benchmarks.ehrshot import EHRSHOTAdapter
from src.mh_research.evaluation.benchmarks.medalign import MedAlignAdapter
from src.mh_research.evaluation.benchmarks.inspect_adapter import INSPECTAdapter

__all__ = ["HealthBenchAdapter", "EHRSHOTAdapter", "MedAlignAdapter", "INSPECTAdapter"]
