# Verify initialization fingerprints across paired repeats.
# Sampling order must not affect initialization.
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch

import os
_ROOT = os.environ.get("SCC_ROOT", "/data")
_ARCHIVE = os.environ.get("SCC_ARCHIVE", _ROOT)

ROOT = Path(_ROOT)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'models'))
sys.path.insert(0, str(ROOT / "PoinTr"))

from train_pilot import load_config, build_model  # noqa: E402

HIST_CKPT = ROOT / "validate/pilot/ckpt/full_region_main_e169.pt"

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--order_seed", type=int, required=True)
ap.add_argument("--arm", required=True)
a = ap.parse_args()

cfg = load_config(a.config)
# Seed before model construction and data consumption.
torch.manual_seed(a.seed)
np.random.seed(a.seed % (2 ** 31))
# Create data-order generator before model construction.
_g = torch.Generator().manual_seed(a.order_seed)

model = build_model(cfg["model"], "vendor")
sd = model.state_dict()
h = hashlib.sha256()
n_params = 0
for k in sorted(sd.keys()):
    t = sd[k].detach().cpu().contiguous()
    n_params += int(t.numel())
    h.update(t.numpy().tobytes())
fp = h.hexdigest()

ck = torch.load(str(HIST_CKPT), map_location="cpu", weights_only=False)
hist_sd = ck["model"] if "model" in ck else ck
hist_n = sum(int(v.numel()) for v in hist_sd.values())

out = {
    "arm": a.arm, "seed": a.seed, "order_seed": a.order_seed,
    "config": a.config,
    "config_sha256": hashlib.sha256(Path(a.config).read_bytes()).hexdigest(),
    "torch": torch.__version__,
    "fingerprint": fp, "param_count": n_params,
    "hist_param_count": hist_n, "param_count_match": bool(n_params == hist_n),
}
print(json.dumps(out, ensure_ascii=False, indent=2))
assert n_params == hist_n, "param count mismatch, STOP"
print("FINGERPRINT_OK", a.arm, fp[:16] + "..." + fp[-16:])
