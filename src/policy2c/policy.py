import itertools
import pickle
import re
from dataclasses import dataclass, fields
from pathlib import Path

import torch
from torch import Tensor, nn

ACTIVATIONS = (nn.ReLU, nn.Tanh, nn.ELU)


@dataclass(frozen=True)
class Policy:
    """An MLP policy plus the pre/post-processing RL policies usually carry.

    obs -> clip((obs - obs_mean) / obs_std, +-obs_clip) -> net -> out * act_scale + act_bias
        -> clamp(act_low, act_high). Every field except `net` is optional.
    """

    net: nn.Sequential
    obs_mean: Tensor | None = None
    obs_std: Tensor | None = None
    obs_clip: float | None = None
    act_scale: Tensor | None = None
    act_bias: Tensor | None = None
    act_low: Tensor | None = None
    act_high: Tensor | None = None

    def __post_init__(self) -> None:
        if (self.obs_mean is None) != (self.obs_std is None):
            raise ValueError("obs_mean and obs_std must be given together")
        if (self.act_low is None) != (self.act_high is None):
            raise ValueError("act_low and act_high must be given together")
        linears = [m for m in self.net if isinstance(m, nn.Linear)]
        if not linears:
            raise ValueError("net has no Linear layer")
        prev: nn.Module | None = None
        for m in self.net:
            if not isinstance(m, (nn.Linear, *ACTIVATIONS)):
                raise ValueError(f"unsupported layer {type(m).__name__}")
            if isinstance(m, ACTIVATIONS) and not isinstance(prev, nn.Linear):
                raise ValueError("each activation must follow a Linear layer")
            prev = m
        for a, b in itertools.pairwise(linears):
            if a.out_features != b.in_features:
                raise ValueError(f"Linear {a.out_features} -> {b.in_features} shape mismatch")

    @property
    def obs_dim(self) -> int:
        return next(m for m in self.net if isinstance(m, nn.Linear)).in_features

    @property
    def act_dim(self) -> int:
        return [m for m in self.net if isinstance(m, nn.Linear)][-1].out_features

    @torch.no_grad()
    def forward(self, obs: Tensor) -> Tensor:
        """The PyTorch reference every generated C file is checked against."""
        x = obs.float()
        if self.obs_mean is not None and self.obs_std is not None:
            x = (x - self.obs_mean) / self.obs_std
        if self.obs_clip is not None:
            x = x.clamp(-self.obs_clip, self.obs_clip)
        x = self.net(x)
        if self.act_scale is not None:
            x = x * self.act_scale
        if self.act_bias is not None:
            x = x + self.act_bias
        if self.act_low is not None and self.act_high is not None:
            x = torch.clamp(x, self.act_low, self.act_high)
        return x

    def save(self, path: str | Path) -> None:
        torch.save({f.name: getattr(self, f.name) for f in fields(self)}, path)

    @classmethod
    def load(cls, path: str | Path) -> "Policy":
        """Load a file written by `save`, or a bare `torch.save(nn.Sequential)`.

        weights_only loading only accepts the supported layer classes, so an
        untrusted file cannot run code and an unsupported layer fails here.
        """
        try:
            with torch.serialization.safe_globals([nn.Sequential, nn.Linear, *ACTIVATIONS]):
                obj = torch.load(path, weights_only=True)
        except pickle.UnpicklingError as e:
            found = re.search(r"Unsupported global: GLOBAL (\S+)", str(e))
            what = found.group(1) if found else "content that is not a policy"
            raise ValueError(f"{path}: unsupported {what} (supported: Linear, ReLU, Tanh, ELU)") from None
        if isinstance(obj, nn.Sequential):
            return cls(net=obj)
        if not isinstance(obj, dict) or not isinstance(obj.get("net"), nn.Sequential):
            raise ValueError(f"{path}: expected nn.Sequential or a dict with an nn.Sequential 'net'")
        if extra := set(obj) - {f.name for f in fields(cls)}:
            raise ValueError(f"{path}: unknown keys {sorted(extra)}")

        def tensor(key: str) -> Tensor | None:
            v = obj.get(key)
            if v is not None and not isinstance(v, Tensor):
                raise ValueError(f"{path}: {key} must be a tensor")
            return None if v is None else v.detach().float()

        obs_clip = obj.get("obs_clip")
        if obs_clip is not None and not isinstance(obs_clip, (int, float)):
            raise ValueError(f"{path}: obs_clip must be a number")
        return cls(
            net=obj["net"],
            obs_mean=tensor("obs_mean"),
            obs_std=tensor("obs_std"),
            obs_clip=None if obs_clip is None else float(obs_clip),
            act_scale=tensor("act_scale"),
            act_bias=tensor("act_bias"),
            act_low=tensor("act_low"),
            act_high=tensor("act_high"),
        )
