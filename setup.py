from __future__ import annotations

import sys
import os
from pathlib import Path

import numpy as np
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext as _build_ext


CPP_GRID_SOURCE = Path("src/jacscanomaly/_cpp_grid.cpp")


def _compile_and_link_args() -> tuple[list[str], list[str]]:
    """Return platform-specific flags for the mandatory C++ backend."""
    if sys.platform == "win32":
        return ["/O2", "/std:c++17", "/openmp"], []
    if sys.platform == "darwin":
        # Apple does not ship an OpenMP runtime.  macOS wheels disable the
        # OpenMP pragmas so they do not depend on the Homebrew libomp version
        # or on a particular macOS deployment target.  Local source builds
        # keep OpenMP enabled unless this switch is set explicitly.
        if os.environ.get("JACSCANOMALY_DISABLE_OPENMP", "").lower() in {"1", "true", "yes"}:
            return ["-O3", "-std=c++17", "-fno-math-errno"], []
        return ["-O3", "-std=c++17", "-fno-math-errno", "-Xpreprocessor", "-fopenmp"], ["-lomp"]
    return ["-O3", "-std=c++17", "-fno-math-errno", "-fopenmp"], ["-fopenmp"]


class build_ext(_build_ext):
    """Build the C++ backend as a required extension.

    The default workflow uses the compiled anomaly grid and the canonical
    SciPy-based fitter API, so the package should fail during install if the
    compiled backend cannot be built instead of installing a package that
    later fails at runtime.
    """

    def build_extensions(self) -> None:
        if not CPP_GRID_SOURCE.exists():
            raise RuntimeError(
                f"Required C++ source file is missing from the source distribution: {CPP_GRID_SOURCE}."
            )

        compile_args, link_args = _compile_and_link_args()
        for ext in self.extensions:
            ext.extra_compile_args = list(ext.extra_compile_args or []) + compile_args
            ext.extra_link_args = list(ext.extra_link_args or []) + link_args

        try:
            super().build_extensions()
        except Exception as exc:
            raise RuntimeError(
                "Failed to build the required jacscanomaly._cpp_grid extension. "
                "The default PSPL survey workflow needs this compiled backend. "
                "Make sure a C++17 compiler and OpenMP runtime are available, then reinstall. "
                "For a source build from PyPI, use: "
                "python -m pip install --no-binary jacscanomaly jacscanomaly"
            ) from exc


extensions = [
        Extension(
            "jacscanomaly._cpp_grid",
            [str(CPP_GRID_SOURCE)],
            include_dirs=[np.get_include()],
            language="c++",
            depends=[str(CPP_GRID_SOURCE)],
        )
]

setup(
    ext_modules=extensions,
    cmdclass={"build_ext": build_ext},
)
