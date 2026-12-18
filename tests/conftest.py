from __future__ import annotations

import sys

import pytest


@pytest.fixture
def block_wandb_import(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "wandb", None)
