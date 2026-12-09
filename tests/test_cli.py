from pathlib import Path

import pytest
import torch
from torch import nn

from policy2c.cli import main


def test_export_writes_and_verifies(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    torch.save(nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)), tmp_path / "p.pt")
    assert main(["export", str(tmp_path / "p.pt"), "-o", str(tmp_path / "out"), "--int8", "--verify"]) == 0
    assert (tmp_path / "out" / "policy.h").exists()
    assert "| int8" in capsys.readouterr().out


def test_unsupported_layer_exits_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    torch.save(nn.Sequential(nn.Linear(4, 2), nn.Sigmoid()), tmp_path / "p.pt")
    assert main(["export", str(tmp_path / "p.pt"), "-o", str(tmp_path / "out")]) == 1
    assert "Sigmoid" in capsys.readouterr().err
