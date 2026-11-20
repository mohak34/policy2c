from pathlib import Path

import pytest
import torch
from torch import nn

from policy2c import CPolicy, Policy, export, sample_obs
from policy2c.verify import compare

FLOAT_TOL = 1e-5  # absolute; float32 accumulation order differs from PyTorch's
INT8_TOL = 0.02  # max error as a fraction of the output range


def check(policy: Policy, tmp_path: Path, int8: bool) -> None:
    c_file = export(policy, tmp_path, int8)
    max_err, _, act_range = compare(
        policy, CPolicy(c_file, policy.obs_dim, policy.act_dim), sample_obs(policy, 500)
    )
    if int8:
        assert max_err / act_range < INT8_TOL
    else:
        assert max_err < FLOAT_TOL


@pytest.mark.parametrize("int8", [False, True], ids=["float32", "int8"])
@pytest.mark.parametrize("act", [nn.ReLU(), nn.Tanh(), nn.ELU(alpha=0.5)], ids=["relu", "tanh", "elu"])
def test_activation_matches_pytorch(act: nn.Module, int8: bool, tmp_path: Path) -> None:
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(6, 24), act, nn.Linear(24, 24), act, nn.Linear(24, 3))
    check(Policy(net), tmp_path, int8)


@pytest.mark.parametrize("int8", [False, True], ids=["float32", "int8"])
def test_normalization_and_scaling_match_pytorch(int8: bool, tmp_path: Path) -> None:
    torch.manual_seed(1)
    net = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 2))
    policy = Policy(
        net,
        obs_mean=torch.tensor([10.0, -3.0, 0.5, 100.0]),
        obs_std=torch.tensor([2.0, 0.1, 1.0, 50.0]),
        obs_clip=1.5,
        act_scale=torch.tensor(4.0),
        act_bias=torch.tensor([0.5, -0.5]),
        act_low=torch.tensor([-2.0, -3.0]),
        act_high=torch.tensor([2.0, 3.0]),
    )
    ref = policy.forward(torch.from_numpy(sample_obs(policy, 500)))
    hits = [torch.eq(ref, bound).any() for bound in (policy.act_low, policy.act_high) if bound is not None]
    assert len(hits) == 2 and all(hits), "inputs must hit both clamp bounds"

    path = tmp_path / "policy.pt"
    policy.save(path)
    check(Policy.load(path), tmp_path, int8)


def test_rejects_unsupported_layer(tmp_path: Path) -> None:
    path = tmp_path / "policy.pt"
    torch.save(nn.Sequential(nn.Linear(3, 4), nn.Sigmoid(), nn.Linear(4, 1)), path)
    with pytest.raises(ValueError, match="Sigmoid"):
        Policy.load(path)
