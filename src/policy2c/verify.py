import ctypes
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch

from policy2c.policy import Policy

CFLAGS = ["-std=c99", "-Wall", "-Wextra", "-Wpedantic", "-Werror"]
F32 = npt.NDArray[np.float32]


class CPolicy:
    """Generated C compiled with the host gcc and called through ctypes."""

    def __init__(self, c_file: str | Path, obs_dim: int, act_dim: int) -> None:
        self.obs_dim, self.act_dim = obs_dim, act_dim
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / "libpolicy.so"
            _gcc([*CFLAGS, "-O2", "-shared", "-fPIC", str(c_file), "-o", str(lib), "-lm"])
            self._fn = ctypes.CDLL(str(lib)).policy_forward  # stays mapped after the dir is gone
        ptr = ctypes.POINTER(ctypes.c_float)
        self._fn.argtypes = [ptr, ptr]
        self._fn.restype = None

    def __call__(self, obs: npt.ArrayLike) -> F32:
        """Run on one observation (obs_dim,) or a batch (n, obs_dim)."""
        x = np.ascontiguousarray(obs, np.float32)
        batch = x.reshape(-1, self.obs_dim)
        out = np.empty((len(batch), self.act_dim), np.float32)
        ptr = ctypes.POINTER(ctypes.c_float)
        for row, dst in zip(batch, out, strict=True):
            self._fn(row.ctypes.data_as(ptr), dst.ctypes.data_as(ptr))
        return out.reshape(*x.shape[:-1], self.act_dim)


@dataclass(frozen=True)
class Report:
    mode: str
    inputs: str
    n: int
    max_err: float
    mean_err: float
    act_range: float
    flash: int
    ram: int


def sample_obs(policy: Policy, n: int, seed: int = 0) -> F32:
    """Random observations at twice the normalization std, so obs clipping is exercised."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, policy.obs_dim)).astype(np.float32) * 2
    if policy.obs_mean is not None and policy.obs_std is not None:
        z = z * policy.obs_std.numpy() + policy.obs_mean.numpy()
    return z.astype(np.float32)


def compare(policy: Policy, c_policy: CPolicy, obs: F32) -> tuple[float, float, float]:
    """(max abs error, mean abs error, output range) of C against PyTorch."""
    ref = policy.forward(torch.from_numpy(obs)).numpy()
    err = np.abs(c_policy(obs) - ref)
    return float(err.max()), float(err.mean()), float(ref.max() - ref.min())


def sizes(c_file: str | Path) -> tuple[int, int]:
    """(flash, RAM) bytes of the compiled object: flash = code + constants, RAM = static data.

    Measured with the host gcc -Os. Weights and buffers are exact; code size differs a
    little per target ISA.
    """
    with tempfile.TemporaryDirectory() as tmp:
        obj = Path(tmp) / "policy.o"
        _gcc([*CFLAGS, "-Os", "-c", str(c_file), "-o", str(obj)])
        out = subprocess.run(["size", "-A", str(obj)], check=True, capture_output=True, text=True)
    sec: dict[str, int] = {}
    for line in out.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith(".") and parts[1].isdigit():
            name = parts[0]
            key = ".rodata" if name.startswith(".rodata") else name
            sec[key] = sec.get(key, 0) + int(parts[1])
    data = sec.get(".data", 0)
    return sec.get(".text", 0) + sec.get(".rodata", 0) + data, data + sec.get(".bss", 0)


def verify(policy: Policy, c_file: str | Path, mode: str, inputs: dict[str, F32]) -> list[Report]:
    c_policy = CPolicy(c_file, policy.obs_dim, policy.act_dim)
    flash, ram = sizes(c_file)
    return [
        Report(mode, name, len(obs), *compare(policy, c_policy, obs), flash, ram)
        for name, obs in inputs.items()
    ]


def table(reports: list[Report]) -> str:
    head = ("mode", "inputs", "n", "max err", "mean err", "max err / range", "flash", "RAM")
    rows = [
        (
            r.mode,
            r.inputs,
            str(r.n),
            f"{r.max_err:.2e}",
            f"{r.mean_err:.2e}",
            f"{r.max_err / r.act_range:.3%}" if r.act_range > 0 else "-",
            f"{r.flash} B",
            f"{r.ram} B",
        )
        for r in reports
    ]
    widths = [max(len(c) for c in col) for col in zip(head, *rows, strict=True)]
    lines = [
        "| " + " | ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)) + " |"
        for row in [head, *rows]
    ]
    lines.insert(1, "|" + "|".join("-" * (w + 2) for w in widths) + "|")
    return "\n".join(lines)


def _gcc(args: list[str]) -> None:
    res = subprocess.run(["gcc", *args], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"gcc failed:\n{res.stderr}")
