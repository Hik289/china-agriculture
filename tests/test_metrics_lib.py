"""Toy-raster hand-computation tests for analysis/metrics_lib.py (area / loss / gain / IoU / Moran's I).

Run:  python -m pytest tests/      or      python tests/test_metrics_lib.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis"))
import metrics_lib  # noqa: E402


def test_toy():
    metrics_lib.toy_test()


if __name__ == "__main__":
    test_toy()
