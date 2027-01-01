"""Independent tasks on several threads, and how many threads the code inside may use.

The compiled kernels and the BLAS release Python's global lock, so threads are enough; nothing is
pickled and no processes are started. While tasks run side by side, each has only its share of the
computer: the compiled kernels ask :func:`budget` and OpenBLAS stays on one thread, so the total
never exceeds the limit, also when a task calls :func:`map_tasks` itself.

Set ``SPECNU_THREADS`` to limit the threads of all specnu calculations.
"""
from __future__ import annotations

import os
import threading
from contextlib import contextmanager

from .blas import one_thread

_local = threading.local()


class Cancelled(Exception):
    """`cancel` was set before all tasks had run."""


def budget() -> int:
    """How many threads a calculation that is started here may use; 0 means no limit was set."""
    n = getattr(_local, "threads", 0)
    if n:
        return n
    text = os.environ.get("SPECNU_THREADS", "").strip()
    return max(1, int(text)) if text.isdigit() else 0


def cores() -> int:
    """Threads to use by default: the limit if there is one, or else one for each P-core."""
    n = budget()
    if not n:
        from .. import native
        n = native.info()["threads"] or max(1, (os.cpu_count() or 1) // 2)
    return n


@contextmanager
def limit(threads: int):
    """``with limit(n):`` the calculations started by this thread use at most n threads."""
    old = getattr(_local, "threads", 0)
    _local.threads = max(1, min(int(threads), budget() or int(threads)))
    try:
        yield
    finally:
        _local.threads = old


def map_tasks(fn, items, workers=None, *, cancel=None) -> list:
    """``[fn(item) for item in items]`` with the calls spread over up to `workers` threads.

    The results come in the order of the items. If calls fail, the exception of the first failing item
    is raised, as in a loop, after the calls that had already begun have ended; no further ones begin.
    `cancel`, a threading.Event or a callable returning True, is checked before each call and raises
    :class:`Cancelled`. By default there is one worker for each P-core, and never more than the thread limit or
    the logical processors. Each call gets an equal share of these for the compiled code inside it.
    """
    items = list(items)
    stop = getattr(cancel, "is_set", cancel) or (lambda: False)
    total = budget() or os.cpu_count() or 1
    workers = max(1, min(cores() if workers is None else int(workers), len(items), total))
    if workers == 1:
        out = []
        for item in items:
            if stop():
                raise Cancelled("The calculation was cancelled.")
            out.append(fn(item))
        return out

    results, errors = [None] * len(items), {}
    lock, state = threading.Lock(), {"next": 0, "cancelled": False}
    share = max(1, total // workers)

    def work():
        with limit(share):
            while True:
                with lock:
                    i = state["next"]
                    if errors or state["cancelled"] or i >= len(items):
                        return
                    state["next"] = i + 1
                try:
                    if stop():
                        state["cancelled"] = True
                        return
                    results[i] = fn(items[i])
                except BaseException as e:          # re-raised below, in the calling thread
                    errors[i] = e
                    return

    threads = [threading.Thread(target=work, name=f"specnu-task-{k}", daemon=True) for k in range(1, workers)]
    with one_thread():
        started = []
        try:
            for t in threads:
                try:
                    t.start()
                except RuntimeError:                # no more threads: go on with those there are
                    break
                started.append(t)
            work()
            for t in started:
                t.join()
        except BaseException:                       # Ctrl+C while waiting
            state["cancelled"] = True
            for t in started:
                t.join()
            raise
    if errors:
        raise errors[min(errors)]
    if state["cancelled"]:
        raise Cancelled("The calculation was cancelled.")
    return results


__all__ = ["Cancelled", "budget", "cores", "limit", "map_tasks"]
