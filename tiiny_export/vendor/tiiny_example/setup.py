from setuptools import Extension, setup


setup(
    ext_modules=[
        Extension(
            "tiiny_example.common._sampler",
            sources=["tiiny_example/common/_sampler.cpp"],
            language="c++",
            extra_compile_args=["-O3", "-march=native", "-std=c++17"],
        )
    ]
)
