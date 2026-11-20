# policy2c

Turn a trained PyTorch RL policy into one dependency-free C99 file pair for a microcontroller, and prove the C matches PyTorch.

One command handles what real RL policies carry around the network: observation normalization and clipping (e.g. SB3 `VecNormalize`), the MLP itself (`Linear`, `ReLU`, `Tanh`, `ELU`), and action scaling and clamping. It then compiles the generated C with the host gcc, runs it next to PyTorch on random and recorded observations, and prints the error and the flash/RAM cost.

General converters (TFLite Micro, onnx2c, emlearn, nn4mc) take a model through ONNX, TFLite or Keras and leave normalization, action scaling and checking the result to you. policy2c only does small MLP policies and does that end to end.

## Install

```sh
uv sync
```

Needs `gcc` and `size` (binutils) on the host for `--verify`.

## Use

```sh
uv run policy2c export policy.pt -o out/ [--int8] [--verify] [--obs recorded.npy]
```

`policy.pt` is either a bare `torch.save(nn.Sequential(...))` or a `policy2c.Policy` saved with `.save()`:

```python
from policy2c import Policy

Policy(
    net,  # nn.Sequential of Linear / ReLU / Tanh / ELU
    obs_mean=mean,
    obs_std=std,
    obs_clip=10.0,
    act_scale=scale,
    act_bias=bias,
    act_low=low,
    act_high=high,
).save("policy.pt")
```

Every field except `net` is optional. The forward pass is
`clamp(net(clip((obs - mean) / std)) * scale + bias, low, high)`.
Files load with `weights_only=True` and only the supported layer classes are allowed, so loading a policy cannot run code.

The output is `out/policy.h` and `out/policy.c`:

```c
#include "policy.h"
float obs[POLICY_OBS_DIM], act[POLICY_ACT_DIM];
policy_forward(obs, act);
```

No malloc, no dependencies beyond `<math.h>`, weights are `static const` (flash), two static activation buffers are the only RAM. Not reentrant.

`--int8` stores weights as int8 with one symmetric scale per output channel. Activations are quantized per call with one scale per layer (no calibration data needed) and the dot products run in int32.

## Example: Pendulum, trained to C

```sh
uv run --group examples python examples/pendulum.py
```

Trains SAC (64x64 MLP, `VecNormalize` observations) on `Pendulum-v1` for 12k steps (13 min on 2 ARM cores), checks the exported `Policy` against SB3's own `predict`, records 4000 observations from 20 episodes, exports float32 and int8, verifies both, then runs each version closed loop in the environment. Output from that run:

```
| mode    | inputs   | n    | max err  | mean err | max err / range | flash   | RAM   |
|---------|----------|------|----------|----------|-----------------|---------|-------|
| float32 | random   | 1000 | 3.34e-06 | 1.12e-07 | 0.000%          | 18404 B | 512 B |
| float32 | recorded | 4000 | 2.60e-06 | 2.02e-07 | 0.000%          | 18404 B | 512 B |
| int8    | random   | 1000 | 3.18e-01 | 1.77e-02 | 7.950%          | 6148 B  | 576 B |
| int8    | recorded | 4000 | 3.66e-01 | 4.90e-02 | 9.192%          | 6148 B  | 576 B |

mean return over 20 episodes (higher is better):
  pytorch    -153.0
  float32    -153.0
  int8       -149.3
```

| | float32 | int8 |
|---|---|---|
| max / mean error vs PyTorch (recorded obs) | 2.6e-6 / 2.0e-7 | 0.37 / 0.049 |
| closed-loop return (PyTorch: -153.0) | -153.0 | -149.3 |
| flash (code + weights) | 18.0 KB | 6.0 KB |
| RAM (static) | 512 B | 576 B |

Float32 matches PyTorch to float rounding. Int8 is 3x smaller; its worst-case action error is large on this policy (actions span [-2, 2]), but in closed loop it scores as well as the original. Error is a proxy; the return is the accuracy that matters.

Sizes come from `size -A` on a host `gcc -Os` object. Weight and buffer bytes are exact for any target; code size differs a little per ISA.

## ESP32

`esp32/` is an ESP-IDF project that runs `policy_forward` 1000 times and prints microseconds per call. It ships with the float32 Pendulum policy; swap in any export:

```sh
uv run policy2c export policy.pt -o esp32/main --int8
cd esp32 && idf.py set-target esp32 build flash monitor
```

Not yet built or run on hardware: no board or ESP-IDF toolchain was available. The sources compile cleanly with host gcc (`-std=c99 -Wall -Wextra -Wpedantic -Werror`) against a stub `esp_timer.h`.

## Develop

```sh
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run ty check
```

The tests export float32 and int8 for each activation and for normalization, clipping, scaling and clamping together, compile them, and check them against PyTorch.
