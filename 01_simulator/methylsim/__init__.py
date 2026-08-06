"""methylsim — universal methylation read generator.

Stages: build truth reference (SNPs + per-CpG methylation) -> simulate reads (ART) ->
overlay a universal conversion logic (TAPS / WGBS / EM-seq / oxBS) -> validate.
"""
from .config import (
    RunConfig,
    ConversionProtocol,
    MethylationModel,
    SnpModel,
    SimConfig,
    make_protocol,
    BUILTIN_PROTOCOLS,
)
from .pipeline import run_pipeline
from .validate import validate

__all__ = [
    "RunConfig",
    "ConversionProtocol",
    "MethylationModel",
    "SnpModel",
    "SimConfig",
    "make_protocol",
    "BUILTIN_PROTOCOLS",
    "run_pipeline",
    "validate",
]
__version__ = "0.1.0"
