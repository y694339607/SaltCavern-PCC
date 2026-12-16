from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# Adjust for your GPU and CUDA version
# RTX 4060 Ti uses compute_89 (Ada Lovelace)
# CUDA 11.x may require compute_86 (Ampere)

setup(
    name='chamfer_3D',
    ext_modules=[
        CUDAExtension(
            'chamfer_3D',
            [
                'chamfer_cuda.cpp',
                'chamfer3D.cu',
            ],
            extra_compile_args={
                'cxx': ['-O2'],
                'nvcc': [
                    '-O2',
                    #'-gencode', 'arch=compute_86,code=sm_86',  # RTX 3060/4060 series
                    '-gencode', 'arch=compute_89,code=sm_89',  # Ada GPUs such as RTX 4060 Ti
                ],
            }
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)