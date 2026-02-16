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
