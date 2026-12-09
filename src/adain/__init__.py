"""Arbitrary style transfer with Adaptive Instance Normalization."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("adain-style-transfer")
except PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = ["__version__"]
