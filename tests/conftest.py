"""Shared helpers for the smoke suite. Run from the repo root: python3 -m pytest tests -q"""
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
