"""Failure policy for external benchmark adapters.

Every adapter except HealthBench caught its exceptions and returned ``([], [])``. A
failed download, a missing dependency, and an unauthorised dataset were therefore
indistinguishable from a benchmark that genuinely contains no cases -- so a benchmark
run could report "0 cases evaluated" as a success and a results table could show an
empty benchmark as if it had been run.

EHRSHOT and MedAlign both sit behind a Stanford data-use agreement, which makes the
unauthorised case the *likely* one rather than an edge case. Adapters now raise.
"""

from __future__ import annotations


class BenchmarkUnavailableError(RuntimeError):
    """A benchmark could not be loaded: missing dependency, data, or authorisation.

    Raised rather than returning an empty case list, so the caller cannot mistake an
    inaccessible benchmark for an empty one.
    """


def missing_dependency(benchmark: str, package: str, cause: Exception) -> BenchmarkUnavailableError:
    return BenchmarkUnavailableError(
        f"{benchmark} requires the '{package}' package: {cause}. Install it with "
        f"`pip install {package}`."
    )


def load_failed(benchmark: str, cause: Exception, hint: str = "") -> BenchmarkUnavailableError:
    message = f"{benchmark} could not be loaded: {cause}."
    if hint:
        message = f"{message} {hint}"
    return BenchmarkUnavailableError(message)
