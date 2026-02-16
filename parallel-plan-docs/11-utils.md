# Agent Task: Utilities Module
**Wave 1 — No dependencies. Run in parallel with 01, 02, 10.**

---

## Your Job

Implement the **shared utilities module** for the `mh-agentic-research` pipeline. Three small files: structured logging setup, async concurrency helpers, and a retry decorator.

---

## Project Context

**Working directory:** `/Users/kittenoverlord/projects/mh-agentic-research`

**Package root:** `src/mh_research/`

**What's already done:** Directory structure and empty `__init__.py` files exist.

---

## Files to Create

### 1. `src/mh_research/utils/logging.py`

Configure `structlog` for the entire project. Called once at startup.

```python
import structlog
import logging
import sys
from typing import Literal

def configure_logging(
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO",
    format: Literal["json", "console"] = "console",
    include_timestamp: bool = True,
) -> None:
    """
    Configure structlog for the project. Call once at application startup.

    Args:
        level: Log level string.
        format: "console" for human-readable dev output, "json" for production/CI.
        include_timestamp: Whether to include timestamps in log records.
    """
    # Set up stdlib logging
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, level),
    )

    # Build structlog processors
    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
    ]
    if include_timestamp:
        shared_processors.insert(0, structlog.processors.TimeStamper(fmt="iso"))

    if format == "json":
        shared_processors.append(structlog.processors.JSONRenderer())
    else:
        shared_processors.append(structlog.dev.ConsoleRenderer())

    structlog.configure(
        processors=shared_processors,
        wrapper_class=structlog.make_filtering_bound_logger(getattr(logging, level)),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )

def get_logger(name: str | None = None) -> structlog.BoundLogger:
    """Get a bound structlog logger. Convenience wrapper."""
    return structlog.get_logger(name)
```

### 2. `src/mh_research/utils/async_utils.py`

Async concurrency helpers used throughout the pipeline (particularly for parallel agent drafting).

```python
import asyncio
from typing import TypeVar, Callable, Awaitable, Any

T = TypeVar("T")

async def gather_with_concurrency(
    n: int,
    *tasks: Awaitable[T],
) -> list[T]:
    """
    Run multiple awaitables with a maximum concurrency of n.
    Like asyncio.gather but with a semaphore to cap concurrent calls.
    Useful for rate-limiting parallel API calls.

    Example:
        results = await gather_with_concurrency(3, coro1(), coro2(), coro3(), coro4())
    """
    semaphore = asyncio.Semaphore(n)

    async def sem_task(task: Awaitable[T]) -> T:
        async with semaphore:
            return await task

    return list(await asyncio.gather(*[sem_task(t) for t in tasks]))


async def run_with_timeout(
    coro: Awaitable[T],
    timeout_seconds: float,
    default: T | None = None,
) -> T | None:
    """
    Run a coroutine with a timeout. Returns default if timeout exceeded.
    Logs a warning on timeout.
    """
    try:
        return await asyncio.wait_for(coro, timeout=timeout_seconds)
    except asyncio.TimeoutError:
        import structlog
        structlog.get_logger().warning("coroutine_timeout", timeout=timeout_seconds)
        return default


def run_sync(coro: Awaitable[T]) -> T:
    """
    Run an async coroutine synchronously.
    Use only in scripts/CLI entrypoints, not inside async code.
    """
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # In Jupyter or already-running event loop
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(asyncio.run, coro)
                return future.result()
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)
```

### 3. `src/mh_research/utils/retry.py`

Exponential backoff retry decorator for API calls.

```python
import asyncio
import functools
import time
from typing import TypeVar, Callable, Awaitable, Type

T = TypeVar("T")

def async_retry(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    backoff_factor: float = 2.0,
    retry_on: tuple[Type[Exception], ...] = (Exception,),
    log_retries: bool = True,
) -> Callable:
    """
    Decorator for async functions that adds exponential backoff retry.

    Usage:
        @async_retry(max_retries=3, retry_on=(RateLimitError, APIConnectionError))
        async def call_api(...):
            ...
    """
    def decorator(func: Callable[..., Awaitable[T]]) -> Callable[..., Awaitable[T]]:
        @functools.wraps(func)
        async def wrapper(*args, **kwargs) -> T:
            delay = base_delay
            last_exception = None
            for attempt in range(max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                except retry_on as e:
                    last_exception = e
                    if attempt == max_retries:
                        break
                    if log_retries:
                        import structlog
                        structlog.get_logger().warning(
                            "retry_attempt",
                            func=func.__name__,
                            attempt=attempt + 1,
                            max_retries=max_retries,
                            delay=delay,
                            error=str(e),
                        )
                    await asyncio.sleep(min(delay, max_delay))
                    delay *= backoff_factor
            raise last_exception
        return wrapper
    return decorator


def sync_retry(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    backoff_factor: float = 2.0,
    retry_on: tuple[Type[Exception], ...] = (Exception,),
) -> Callable:
    """Same as async_retry but for synchronous functions."""
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> T:
            delay = base_delay
            last_exception = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except retry_on as e:
                    last_exception = e
                    if attempt == max_retries:
                        break
                    time.sleep(min(delay, max_delay))
                    delay *= backoff_factor
            raise last_exception
        return wrapper
    return decorator
```

### 4. `src/mh_research/utils/__init__.py`

```python
from .logging import configure_logging, get_logger
from .async_utils import gather_with_concurrency, run_with_timeout, run_sync
from .retry import async_retry, sync_retry

__all__ = [
    "configure_logging", "get_logger",
    "gather_with_concurrency", "run_with_timeout", "run_sync",
    "async_retry", "sync_retry",
]
```

---

## Verification

```bash
cd /Users/kittenoverlord/projects/mh-agentic-research
python -c "
import asyncio
from src.mh_research.utils import (
    configure_logging, get_logger,
    gather_with_concurrency, run_with_timeout, run_sync,
    async_retry,
)

configure_logging(level='INFO', format='console')
log = get_logger('test')
log.info('logging_test', status='ok')

async def run():
    # gather_with_concurrency
    async def add(x):
        await asyncio.sleep(0.01)
        return x * 2
    results = await gather_with_concurrency(3, add(1), add(2), add(3), add(4))
    assert results == [2, 4, 6, 8], results

    # run_with_timeout — fast task succeeds
    async def fast():
        return 42
    r = await run_with_timeout(fast(), timeout_seconds=1.0)
    assert r == 42

    # run_with_timeout — slow task returns default
    async def slow():
        await asyncio.sleep(5)
        return 99
    r = await run_with_timeout(slow(), timeout_seconds=0.05, default=-1)
    assert r == -1

    # async_retry — succeeds on 3rd attempt
    attempts = [0]
    @async_retry(max_retries=3, base_delay=0.01, retry_on=(ValueError,))
    async def flaky():
        attempts[0] += 1
        if attempts[0] < 3:
            raise ValueError('not yet')
        return 'ok'
    result = await flaky()
    assert result == 'ok'
    assert attempts[0] == 3

asyncio.run(run())
print('ALL CHECKS PASSED')
"
```
