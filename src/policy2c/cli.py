import argparse
import sys

import numpy as np

from policy2c.codegen import export
from policy2c.policy import Policy
from policy2c.verify import sample_obs, table, verify


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="policy2c", description="PyTorch RL policy to C99.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export", help="write policy.h/policy.c")
    ex.add_argument("policy", help="file from Policy.save or torch.save(nn.Sequential)")
    ex.add_argument("-o", "--out", default="out", help="output directory (default: out)")
    ex.add_argument("--int8", action="store_true", help="int8 per-channel weights")
    ex.add_argument("--verify", action="store_true", help="compile with gcc and compare to PyTorch")
    ex.add_argument("--obs", help="recorded observations (.npy, shape n x obs_dim) to verify on")
    ex.add_argument("-n", type=int, default=1000, help="random inputs to verify on (default: 1000)")
    args = parser.parse_args(argv)

    try:
        policy = Policy.load(args.policy)
    except (ValueError, OSError) as e:
        print(f"policy2c: {e}", file=sys.stderr)
        return 1
    c_file = export(policy, args.out, args.int8)
    mode = "int8" if args.int8 else "float32"
    print(f"wrote {c_file.parent / 'policy.h'} and {c_file} ({mode}, {policy.obs_dim} -> {policy.act_dim})")

    if args.verify or args.obs:
        inputs = {"random": sample_obs(policy, args.n)}
        if args.obs:
            recorded = np.load(args.obs).astype(np.float32)
            if recorded.ndim != 2 or recorded.shape[1] != policy.obs_dim:
                print(f"policy2c: --obs must be n x {policy.obs_dim}, got {recorded.shape}", file=sys.stderr)
                return 1
            inputs["recorded"] = recorded
        print(table(verify(policy, c_file, mode, inputs)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
