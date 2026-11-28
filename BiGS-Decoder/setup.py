"""
setup.py
========
Build script for CUDA RANS entropy coder extension.
"""

from setuptools import setup, Extension
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import os

# Get the directory of this setup.py
this_dir = os.path.dirname(os.path.abspath(__file__))
cpp_dir = os.path.join(this_dir, "src", "cpp", "py_rans")

# Source files for RANS extension
rans_sources = [
    os.path.join(cpp_dir, "rans.cpp"),
    os.path.join(cpp_dir, "py_rans.cpp"),
    os.path.join(cpp_dir, "rans_interface.cpp"),
]

# Include directories
include_dirs = [
    cpp_dir,
    os.path.join(this_dir, "src", "cpp", "3rdparty", "pybind11", "include"),
]

# Compiler flags
extra_compile_args = {
    'cxx': ['-O3', '-std=c++17'],
    'nvcc': ['-O3', '-std=c++17'],
}

# Define the extension
rans_extension = CUDAExtension(
    name='MLCodec_rans',
    sources=rans_sources,
    include_dirs=include_dirs,
    extra_compile_args=extra_compile_args,
)

setup(
    name='BiGS-Decoder',
    version='1.0.0',
    ext_modules=[rans_extension],
    cmdclass={
        'build_ext': BuildExtension.with_options(use_ninja=True)
    },
    zip_safe=False,
)