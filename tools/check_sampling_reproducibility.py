# -*- coding: utf-8 -*-
"""Check that the ID-1024 input subset is deterministically reconstructible.

The 1024-point sampling index is not released as a separate file.  It is
reconstructed from the fixed master seed, the cavity number and the retention
tier through the public sampling code:

    SeedSequence(20260921, spawn_key=[num, level, 2])
    -> Philox
    -> permutation(8192)[:1024]

This tool verifies the reconstruction, not the existence of an index file.
It checks all 1500 (cavity, tier) rows in data/splits/samples.csv in memory:
  * two independent reconstructions for every sample are identical;
  * every reconstruction has exactly 1024 unique indices in [0, 8191];
  * every reconstruction agrees with code/stats/common_support_test.py;
  * the bundled example cloud examples/partial/cav_021_L0.npy can be indexed
    into a (1024, 3) cloud;
  * code/baselines/identity_sampling.py keeps the same seed, spawn key and
    permutation protocol.
"""
import csv
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "splits" / "samples.csv"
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

    with SAMPLES.open(encoding="utf-8-sig", newline="") as handle:
        samples = list(csv.DictReader(handle))
    sample_keys = [(int(row["num"]), int(row["level"])) for row in samples]
    print("  sample rows: %d" % len(samples))
    check("sample row count is 1500", len(samples) == 1500,
          "got %d" % len(samples))
    check("sample keys are unique", len(set(sample_keys)) == len(sample_keys),
          "unique=%d total=%d" % (len(set(sample_keys)), len(sample_keys)))
    cavity_nums = {num for num, _ in sample_keys}
    check("500 cavities with tiers 0/1/2",
          cavity_nums == set(range(500))
          and all(sorted(level for n, level in sample_keys if n == num) == [0, 1, 2]
                  for num in cavity_nums))

    try:
        mod = load_common_module()
    except Exception as exc:  # pragma: no cover - diagnostic path
        mod = None
        failures.append("common_support_test import")
        print("  [FAIL] common_support_test import: %s" % exc)

    deterministic = 0
    valid_indices = 0
    common_matches = 0
    example_idx = None
    for num, level in sample_keys:
        idx1 = make_indices(num, level)
        idx2 = make_indices(num, level)
        deterministic += int(np.array_equal(idx1, idx2))
        valid_indices += int(
            len(idx1) == N_INPUT
            and len(np.unique(idx1)) == N_INPUT
            and int(idx1.min()) >= 0 and int(idx1.max()) < N_STORED)
        if mod is not None:
            ref = mod.rng_down(num, level).permutation(N_STORED)[:N_INPUT]
            common_matches += int(np.array_equal(idx1, ref))
        if (num, level) == (21, 0):
            example_idx = idx1

    print("  two reconstructions identical: %d/1500" % deterministic)
    print("  index count, uniqueness and range: %d/1500" % valid_indices)
    print("  common_support_test.rng_down matches: %d/1500" % common_matches)
    check("all 1500 reconstructions deterministic", deterministic == 1500,
          "got %d/1500" % deterministic)
    check("all 1500 index sets valid", valid_indices == 1500,
          "got %d/1500" % valid_indices)
    check("all 1500 common-support reconstructions match", common_matches == 1500,
          "got %d/1500" % common_matches)

    if not EXAMPLE.exists():
        failures.append("example cloud missing")
        print("  [FAIL] example cloud missing: %s" % EXAMPLE)
    elif example_idx is None:
        failures.append("example sample missing from samples.csv")
        print("  [FAIL] example sample (21, 0) missing from %s" % SAMPLES)
    else:
        cloud = np.load(EXAMPLE)
        check("example cloud shape (8192, 3)", cloud.shape == (N_STORED, 3),
              "got %s" % (cloud.shape,))
        sub = cloud[example_idx]
        check("indexed cloud shape (1024, 3)", sub.shape == (N_INPUT, 3),
              "got %s" % (sub.shape,))
        check("indexed cloud finite", bool(np.isfinite(sub).all()))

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
