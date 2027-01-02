#!/usr/bin/env python3
"""Find the address where containers reach this machine, so Ollama can listen on it.

Prints only the address to standard output, and the steps to use it to standard error.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_container import (  # noqa: E402
    ENGINES,
    ContainerError,
    Sandbox,
    find_engine,
    ollama_setup_steps,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=ENGINES, default="", help="Default: whichever works.")
    args = parser.parse_args()
    try:
        sandbox = Sandbox(find_engine(args.engine), "python", "")
        print(f"Asking a {sandbox.engine} container to connect ...", file=sys.stderr, flush=True)
        sandbox.build()
        address = sandbox.find_host_address()
    except (ContainerError, subprocess.TimeoutExpired) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(address, flush=True)
    print(ollama_setup_steps(address), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
