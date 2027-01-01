"""Run every test, with the test modules spread over several processes.

    python tests/parallel.py            all tests
    python tests/parallel.py rovib fit  only modules whose name contains one of the words
    python tests/parallel.py -j 4       at most 4 processes

Each process is limited to a few BLAS threads, so that together they do not use more threads
than the computer has. The exit status is 0 only if every test passed.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run_module(name, threads):
    environment = dict(os.environ)
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        environment.setdefault(variable, str(threads))
    started = time.perf_counter()
    # a file, not a pipe: a server process left over by a test would keep a pipe open
    with tempfile.TemporaryFile() as output:
        status = subprocess.run([sys.executable, "-m", "unittest", f"tests.{name}"], cwd=HERE.parent,
                                env=environment, stdin=subprocess.DEVNULL, stdout=output,
                                stderr=subprocess.STDOUT).returncode
        output.seek(0)
        text = output.read().decode("utf-8", "replace")
    return name, status, time.perf_counter() - started, text


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("words", nargs="*", help="only modules whose name contains one of these")
    parser.add_argument("-j", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)),
                        help="number of processes (default: half the logical processors, at most 8)")
    options = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")
    # the largest files first, as they tend to take longest
    paths = sorted(HERE.glob("test_*.py"), key=lambda path: -path.stat().st_size)
    names = [path.stem for path in paths
             if not options.words or any(word in path.stem for word in options.words)]
    if not names:
        parser.error("no test module matches")
    threads = max(1, (os.cpu_count() or 2) // (2 * options.j))
    started = time.perf_counter()
    total = skipped = 0
    failed = []
    with ThreadPoolExecutor(options.j) as pool:
        for name, status, seconds, text in pool.map(lambda n: run_module(n, threads), names):
            count = re.search(r"^Ran (\d+) tests?", text, re.M)
            skips = re.search(r"skipped=(\d+)", text)
            total += int(count[1]) if count else 0
            skipped += int(skips[1]) if skips else 0
            print(f"{'ok  ' if status == 0 else 'FAIL'} {name:32s} {seconds:6.1f} s", flush=True)
            if status:
                failed.append(name)
                print(text, flush=True)
    print(f"\n{total} tests, {skipped} skipped, {len(failed)} modules failed, "
          f"{time.perf_counter() - started:.0f} s" + (": " + ", ".join(failed) if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
