#!/usr/bin/env python3
"""Reproducible NACA 0012 nonlinear transonic TSP, Shifted-POD, QDEIM, and TRPOD benchmark."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from transonic_rom.cli import main


if __name__ == "__main__":
    main()
