"""Per-request accumulators. Nested spans overlap, so do not sum the stages."""
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

_current = ContextVar("request_timings", default=None)


@contextmanager
def collect():
    times = {}
    token = _current.set(times)
    try:
        yield times
    finally:
        _current.reset(token)


@contextmanager
def stage(name):
    times = _current.get()
    if times is None:
        yield
        return
    start = perf_counter()
    try:
        yield
    finally:
        times[name] = times.get(name, 0.) + (perf_counter() - start) * 1000


@contextmanager
def request_trace():
    current = _current.get()
    if current is None:
        with collect() as standalone:
            yield standalone
    else:
        yield current


def measure(times, name, fn, *args, **kwargs):
    start = perf_counter()
    try:
        return fn(*args, **kwargs)
    finally:
        if times is not None:
            times[name] = (perf_counter() - start) * 1000
