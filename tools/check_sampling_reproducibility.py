# -*- coding: utf-8 -*-
"""Check that the ID-1024 input subset is deterministically reconstructible.

The 1024-point sampling index is not released as a separate file.  It is
reconstructed from the fixed master seed, the cavity number and the retention
tier through the public sampling code:

    SeedSequence(20260921, spawn_key=[num, level, 2])
    -> Philox
    -> permutation(8192)[:1024]

This tool verifies the reconstruction, not the existence of an index file.
It checks:
  * two independent reconstructions for the same (cavity, tier) are identical;
  * exactly 1024 indices, no duplicates, all in [0, 8191];
  * the bundled example cloud examples/partial/cav_021_L0.npy can be indexed
    into a (1024, 3) cloud;
  * the reconstruction agrees with the implementation in
    code/stats/common_support_test.py;
  * code/baselines/identity_sampling.py keeps the same seed, spawn key and
    permutation protocol.
"""
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "partial" / "cav_021_L0.npy"
COMMON = ROOT / "code" / "stats" / "common_support_test.py"
IDENTITY = ROOT / "code" / "baselines" / "identity_sampling.py"

MASTER_SEED = 20260921
TAG_DOWN = 2
N_STORED = 8192
N_INPUT = 1024


def make_indices(num, level):
    sq = np.random.SeedSequence(MASTER_SEED, spawn_key=[int(num), int(level), TAG_DOWN])
    return np.random.Generator(np.random.Philox(sq)).permutation(N_STORED)[:N_INPUT]


def load_common_module():
    spec = importlib.util.spec_from_file_location("_scc_common_support_test", COMMON)
    if spec is None or spec.loader is None:
        raise SystemExit("cannot load %s" % COMMON)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    failures = []

    def check(name, cond, detail=""):
        print("  [%s] %s%s" % ("PASS" if cond else "FAIL", name,
                               (" — " + detail) if detail else ""))
        if not cond:
            failures.append(name)

    idx1 = make_indices(21, 0)
    idx2 = make_indices(21, 0)
    check("two reconstructions identical", np.array_equal(idx1, idx2))
    check("index count is 1024", len(idx1) == N_INPUT, "got %d" % len(idx1))
    check("indices unique", len(np.unique(idx1)) == N_INPUT,
          "unique=%d" % len(np.unique(idx1)))
    check("indices in [0, 8191]", int(idx1.min()) >= 0 and int(idx1.max()) < N_STORED,
          "min=%d max=%d" % (idx1.min(), idx1.max()))

    if not EXAMPLE.exists():
        failures.append("example cloud missing")
        print("  [FAIL] example cloud missing: %s" % EXAMPLE)
    else:
        cloud = np.load(EXAMPLE)
        check("example cloud shape (8192, 3)", cloud.shape == (N_STORED, 3),
              "got %s" % (cloud.shape,))
        sub = cloud[idx1]
        check("indexed cloud shape (1024, 3)", sub.shape == (N_INPUT, 3),
              "got %s" % (sub.shape,))
        check("indexed cloud finite", bool(np.isfinite(sub).all()))

    try:
        mod = load_common_module()
        ref = mod.rng_down(21, 0).permutation(N_STORED)[:N_INPUT]
        check("common_support_test.rng_down matches", np.array_equal(idx1, ref))
    except Exception as exc:  # pragma: no cover - diagnostic path
        failures.append("common_support_test import/compare")
        print("  [FAIL] common_support_test.rng_down: %s" % exc)

    src = IDENTITY.read_text(encoding="utf-8")
    check("identity_sampling MASTER_SEED", bool(re.search(
        r"MASTER_SEED\s*=\s*20260921", src)))
    check("identity_sampling TAG_DOWN", bool(re.search(
        r"TAG_DOWN\s*=\s*2\b", src)))
    check("identity_sampling spawn_key", "spawn_key=[int(num), int(level), TAG_DOWN]" in src)
    check("identity_sampling permutation protocol", "permutation(8192)[:1024]" in src)

    if failures:
        print("sampling reproducibility: FAILED (%d)" % len(failures))
        return 1
    print("sampling reproducibility: passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
