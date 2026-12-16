# Build the Chamfer extension using local nvcc.
import torch
from pathlib import Path
mod = torch.utils.cpp_extension.load(
    name='chamfer_3D',
    sources=[str(Path(__file__).parent/'extensions/chamfer_distance/chamfer_cuda.cpp'),
             str(Path(__file__).parent/'extensions/chamfer_distance/chamfer3D.cu')],
    verbose=True)
print('ext ok:', mod)
