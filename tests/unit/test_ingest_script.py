"""`scripts/ingest_corpus.py` confines `--config` like the main CLI does.

Regression for SonarCloud pythonsecurity:S8707: the ingest script passed
`--config` straight to `Settings.load`, skipping the working-directory
check that `lawn-agents` applies.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ingest_corpus.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ingest_corpus_under_test", _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("escape", ["../outside.yaml", "/etc/hosts"])
def test_config_outside_working_directory_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    escape: str,
) -> None:
    script = _load_script()
    (tmp_path / "outside.yaml").write_text("{}", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(sys, "argv", ["ingest_corpus.py", "--config", escape])

    def _must_not_load(*_a: object, **_k: object) -> None:
        pytest.fail("Settings.load reached with an unconfined path")

    monkeypatch.setattr(script.Settings, "load", _must_not_load)

    assert script.main() == 2
    assert "outside the working directory" in capsys.readouterr().err
