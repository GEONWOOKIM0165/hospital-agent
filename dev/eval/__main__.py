"""``python -m dev.eval`` — see ``dev/eval/runner.py``."""

from __future__ import annotations

import sys

from dev.eval.runner import cli

if __name__ == "__main__":
    sys.exit(cli())
