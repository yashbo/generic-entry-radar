"""Guards the deployed Streamlit app against import problems that only show up on a bare checkout.

Streamlit Cloud runs `app.py` from the repo root with only requirements.txt installed: the package is not
pip-installed, so `entry_radar` must be importable through the path bootstrap at the top of the entry files.
"""
import ast
import subprocess
import sys
from pathlib import Path

import pytest

from entry_radar.paths import ROOT

SRC = ROOT / "src" / "entry_radar"
FLAT = {p.stem for p in SRC.glob("*.py") if p.stem != "__init__"}  # module names that used to be top-level


def _python_files():
    return [*SRC.rglob("*.py"), ROOT / "app.py", *(ROOT / "pages").glob("*.py"), *(ROOT / "tests").rglob("*.py")]


@pytest.mark.parametrize("path", _python_files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_no_flat_module_imports(path: Path):
    """`import radar` worked when the scripts lived at the repo root. Anywhere in the file, even inside a
    function, it now fails with ModuleNotFoundError."""
    bad = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            bad += [a.name for a in node.names if a.name.split(".")[0] in FLAT]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and node.module.split(".")[0] in FLAT:
            bad.append(node.module)
    assert not bad, f"{path.name} imports flat modules {bad}; use `from entry_radar import ...`"


def test_every_module_imports():
    import importlib
    import pkgutil

    import entry_radar

    for m in pkgutil.walk_packages(entry_radar.__path__, "entry_radar."):
        importlib.import_module(m.name)


BOOT = """
import sys, warnings
warnings.filterwarnings("ignore")
from streamlit.testing.v1 import AppTest
failed = False
for script in sys.argv[1:]:
    at = AppTest.from_file(script, default_timeout=120).run()
    if at.exception:
        failed = True
        print("FAIL", script, [e.value for e in at.exception])
    else:
        print("ok", script)
sys.exit(1 if failed else 0)
"""


@pytest.mark.boot
def test_app_and_pages_boot_from_another_directory(tmp_path):
    """Run app.py and every page like the hosting platform does: cwd elsewhere, no PYTHONPATH."""
    pytest.importorskip("streamlit")
    scripts = [str(ROOT / "app.py"), *map(str, sorted((ROOT / "pages").glob("*.py")))]
    env = {k: v for k, v in __import__("os").environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-c", BOOT, *scripts], cwd=tmp_path, env=env, capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr[-2000:]
