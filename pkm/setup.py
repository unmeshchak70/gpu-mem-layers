# adapted from https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html

from setuptools import setup
from torch.utils import cpp_extension

setup(
    name="pkm",
    ext_modules=[
        cpp_extension.CUDAExtension(
            "pkm",
            ["pkm/weighted_sum.cu"],
            include_dirs=["buffer_pool"],
            extra_compile_args={
                "cxx": ["-DPy_LIMITED_API=0x03090000", "-DTORCH_TARGET_VERSION=0x020a000000000000"],
                "nvcc": ["-DTORCH_TARGET_VERSION=0x020a000000000000"],
            },
        )
    ],
    cmdclass={"build_ext": cpp_extension.BuildExtension},
)