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
