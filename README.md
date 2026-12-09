# policy2c

You trained a robot brain in PyTorch. Your microcontroller has never heard of PyTorch.

policy2c turns a trained RL policy into one `.h` and one `.c` file: plain C99, no malloc, no libraries, weights baked into flash. Then it compiles that C, runs it next to PyTorch, and tells you how far apart they are.

```sh
uv run policy2c export policy.pt -o out/ --verify
```

```c
#include "policy.h"

float obs[POLICY_OBS_DIM], act[POLICY_ACT_DIM];
policy_forward(obs, act);  // that's the whole API
```

## What it handles

The whole path from sensor reading to motor command, not just the network:

```
obs -> normalize -> clip -> MLP (Linear, ReLU, Tanh, ELU) -> scale -> clamp -> act
```

Normalization works with SB3 `VecNormalize` stats. Add `--int8` for 8-bit weights, roughly 3x less flash.

## Does it work?

A SAC policy trained on `Pendulum-v1`, exported both ways, then checked on 4,000 observations recorded from real episodes and run closed loop for 20 episodes:

| | PyTorch | C float32 | C int8 |
|---|---|---|---|
| max error vs PyTorch | - | 0.0000026 | 0.37 |
| mean error vs PyTorch | - | 0.0000002 | 0.049 |
| episode return (higher is better) | -153.0 | -153.0 | -149.3 |
| flash (code + weights) | - | 18.4 KB | 6.1 KB |
| RAM | - | 512 B | 576 B |
| time per call (ARM Neoverse-N1, 1 core) | 98 µs | 2.6 µs | 3.1 µs |

- Float32 matches PyTorch down to float rounding.
- Int8 is 3x smaller. Its worst single action is off by 0.37 (actions range from -2 to 2). It still swings the pendulum up just as well, which is what counts.
- C is about 38x faster than calling PyTorch from Python. Most of that gap is Python overhead, not math.
- Int8 is a bit slower on a desktop CPU, because it re-scales activations on every call. Its win is flash size.

Sizes come from `gcc -Os` plus `size -A`. Weight and buffer bytes hold on any chip. Code size shifts a little between instruction sets.

## Try it

You need [uv](https://docs.astral.sh/uv/) and gcc.

```sh
uv sync
uv run --group examples python examples/pendulum.py   # train, export, verify, roll out
uv run policy2c export policy.pt -o out/ --int8 --verify --obs recorded.npy
```

`policy.pt` can be a bare `nn.Sequential`, or a `Policy` with normalization and action scaling attached:

```python
from policy2c import Policy

Policy(
    net, obs_mean=mean, obs_std=std, obs_clip=10.0, act_scale=scale, act_bias=bias, act_low=low, act_high=high
).save("policy.pt")
```

Loading uses `weights_only=True`, so a policy file can't run code on your machine.

## ESP32

`esp32/` is a ready ESP-IDF project with the Pendulum policy inside. It times 1,000 calls and prints µs per call.

```sh
uv run policy2c export policy.pt -o esp32/main
cd esp32 && idf.py set-target esp32 build flash monitor
```

The Pendulum policy does about 4,400 multiply-adds per call. The ESP32 manages roughly 100 million float multiply-adds per second, so expect somewhere around 50 µs per call.
