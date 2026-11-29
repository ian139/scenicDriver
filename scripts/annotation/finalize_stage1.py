"""CLI entry point for fail-closed stage-one handoff finalization.

Usage:
    uv run python scripts/annotation/finalize_stage1.py [options]
"""

from __future__ import annotations

from scenicdriver.active_learning.finalize import main

if __name__ == "__main__":
    main()
