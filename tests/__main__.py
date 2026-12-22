"""Run every test module, four at a time: python -m predation.tests [test_market ...]."""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run_module(name: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, "-W", "ignore::FutureWarning", "-m", f"predation.tests.{name}"],
                          cwd=ROOT, env=env, capture_output=True, text=True)


def main():
    names = sys.argv[1:] or sorted(p.stem for p in Path(__file__).parent.glob("test_*.py"))
    start, passed, failed = time.time(), 0, []
    with ThreadPoolExecutor(4) as pool:
        for name, done in zip(names, pool.map(run_module, names), strict=True):
            print(f"-- {name}\n{done.stdout}", end="", flush=True)
            passed += done.stdout.count("ok  ")
            if done.returncode:
                print(done.stderr)
                failed.append(name)
    print(f"{passed} tests passed in {time.time() - start:.0f}s" + (f", FAILED in {failed}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
