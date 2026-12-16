# Adapt paired samples for PCN training.
import sys
import torch
from pathlib import Path

import os
_ROOT = os.environ.get("SCC_ROOT", "/data")
_ARCHIVE = os.environ.get("SCC_ARCHIVE", _ROOT)

ROOT = Path(_ROOT)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'models'))
from paired_data.dataset import PairedDataset


class PCv2(torch.utils.data.Dataset):
    def __init__(self, split):
        assert split in ('train', 'val', 'test')
        self.base = PairedDataset(root=str(ROOT/'dataset/pc_v2'), split=split,
                                    input_points=1024, gt_points=16384, downsample_seed=20260921)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        _, _, (obs, gt) = self.base[i]
        return obs, gt
