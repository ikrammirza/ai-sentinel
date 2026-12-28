"""Unit checks for sentinel/intervals.py.  Run:  python tests/test_intervals.py"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel.intervals import overlap, subtract, total_seconds  # noqa: E402


def main() -> int:
    assert overlap([(0, 10)], [(5, 15)]) == [(5, 10)]
    assert overlap([(0, 10)], [(10, 20)]) == []  # touching is not overlapping
    assert overlap([(0, 10), (20, 30)], [(5, 25)]) == [(5, 10), (20, 25)]
    assert subtract((0, 10), []) == [(0, 10)]
    assert subtract((0, 10), [(2, 3), (5, 7)]) == [(0, 2), (3, 5), (7, 10)]
    assert subtract((0, 10), [(6, 8), (-5, 1), (7, 20)]) == [(1, 6)]  # unsorted, overlapping holes
    assert subtract((0, 10), [(0, 10)]) == []
    assert total_seconds([(0, 1.5), (3, 4)]) == 2.5
    assert total_seconds([]) == 0
    print("All interval checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
