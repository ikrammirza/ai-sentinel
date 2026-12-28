"""Check that every module of the package and every page imports or compiles.

Run from the project folder:  python tests/test_imports.py
Pages are only compiled (running them needs Streamlit's script runner).
"""

from __future__ import annotations

import importlib
import pkgutil
import py_compile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    import sentinel

    failures = []
    names = [m.name for m in pkgutil.walk_packages(sentinel.__path__, "sentinel.")]
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as exc:  # report every failure, not just the first
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
    scripts = [ROOT / "app.py", ROOT / "service.py", *sorted((ROOT / "pages").glob("*.py"))]
    for script in scripts:
        try:
            py_compile.compile(str(script), doraise=True)
        except py_compile.PyCompileError as exc:
            failures.append(f"{script.name}: {exc.msg}")
    for failure in failures:
        print("FAIL", failure)
    print(f"{len(names)} modules imported, {len(scripts)} scripts compiled, {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
