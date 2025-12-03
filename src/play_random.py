"""Compatibility shim that delegates to ``minesweeper.play_random``."""

from __future__ import annotations

from .minesweeper.play_random import main


if __name__ == "__main__":
    main()
