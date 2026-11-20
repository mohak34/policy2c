"""Train SAC on Pendulum-v1, export it to C (float32 and int8), verify, and fly it closed loop.

uv run --group examples python examples/pendulum.py
"""

import argparse
import shutil
import time
from collections.abc import Callable
from pathlib import Path

import gymnasium as gym
import numpy as np
import numpy.typing as npt
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from torch import nn

from policy2c import CPolicy, Policy, export, sample_obs, table, verify

ROOT = Path(__file__).parent
OUT = ROOT / "out"
ESP32_MAIN = ROOT.parent / "esp32" / "main"
F32 = npt.NDArray[np.float32]


def train(steps: int) -> tuple[SAC, VecNormalize]:
    env = VecNormalize(DummyVecEnv([lambda: gym.make("Pendulum-v1")]), norm_reward=False)
    model = SAC("MlpPolicy", env, policy_kwargs={"net_arch": [64, 64]}, seed=0, verbose=0)
    model.learn(steps)
    return model, env


def to_policy(model: SAC, env: VecNormalize) -> Policy:
    """SB3's deterministic SAC action: unscale(tanh(mu(latent_pi(normalize(obs)))))."""
    actor = model.policy.actor
    net = nn.Sequential(*actor.latent_pi, actor.mu, nn.Tanh()).cpu()
    space = env.action_space
    assert isinstance(space, gym.spaces.Box)
    low, high = torch.as_tensor(space.low), torch.as_tensor(space.high)
    rms = env.obs_rms
    assert isinstance(rms, RunningMeanStd), "dict observation spaces are not supported"
    return Policy(
        net,
        obs_mean=torch.as_tensor(rms.mean, dtype=torch.float32),
        obs_std=torch.as_tensor(np.sqrt(rms.var + env.epsilon), dtype=torch.float32),
        obs_clip=float(env.clip_obs),
        act_scale=(high - low) / 2,
        act_bias=(high + low) / 2,
        act_low=low,
        act_high=high,
    )


def rollout(act: Callable[[F32], F32], episodes: int) -> tuple[float, F32]:
    """Mean return over seeded episodes, plus every observation seen."""
    env = gym.make("Pendulum-v1")
    returns, seen = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=1000 + ep)
        total, done = 0.0, False
        while not done:
            seen.append(obs)
            obs, reward, terminated, truncated, _ = env.step(act(obs.astype(np.float32)))
            total += float(reward)
            done = terminated or truncated
        returns.append(total)
    return float(np.mean(returns)), np.asarray(seen, np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=12_000)
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)

    t0 = time.time()
    model, env = train(args.steps)
    print(f"trained SAC for {args.steps} steps in {time.time() - t0:.0f}s")
    policy = to_policy(model, env)
    policy.save(OUT / "pendulum.pt")

    obs = sample_obs(policy, 256)
    sb3 = model.predict(env.normalize_obs(obs), deterministic=True)[0]
    assert np.allclose(policy.forward(torch.from_numpy(obs)).numpy(), sb3, atol=1e-5), "Policy != SB3"

    def torch_act(o: F32) -> F32:
        return policy.forward(torch.from_numpy(o)).numpy()

    ret_torch, recorded = rollout(torch_act, args.episodes)
    np.save(OUT / "obs.npy", recorded)

    reports, returns = [], {"pytorch": ret_torch}
    for mode, int8 in (("float32", False), ("int8", True)):
        c_file = export(policy, OUT / mode, int8)
        reports += verify(policy, c_file, mode, {"random": sample_obs(policy, 1000), "recorded": recorded})
        returns[mode] = rollout(CPolicy(c_file, policy.obs_dim, policy.act_dim), args.episodes)[0]

    for name in ("policy.h", "policy.c"):
        shutil.copy(OUT / "float32" / name, ESP32_MAIN / name)

    print(table(reports))
    print(f"\nmean return over {args.episodes} episodes (higher is better):")
    for name, ret in returns.items():
        print(f"  {name:8} {ret:8.1f}")


if __name__ == "__main__":
    main()
