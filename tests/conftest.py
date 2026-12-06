import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"
for _p in (ROOT, APP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _load_demo():
    """Load app/app.py by path.

    Importing ``app.app`` is brittle under pytest: pytest puts the ``app/``
    directory on ``sys.path``, which shadows the package with ``app/app.py``.
    Loading by path keeps the demo a package-free script, exactly how it is
    run in production (``python app/app.py``).
    """
    spec = importlib.util.spec_from_file_location("p33_demo_app", APP_DIR / "app.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def demo_module():
    return _load_demo()


@pytest.fixture(scope="session")
def client(demo_module):
    demo_module.app.config.update(TESTING=True)
    with demo_module.app.test_client() as test_client:
        yield test_client


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT
