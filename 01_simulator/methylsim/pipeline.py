"""Orchestrate stages 1-3 and emit a run manifest (truth.json)."""
from __future__ import annotations

import json
import os
import time

import numpy as np

from .config import RunConfig
from .reference import build_modified_reference
from .methylation import assign_methylation
from .simulate import run_art
from .conversion import ConversionEngine
from .utils import spawn_rng, ensure_dir


def _methylsim_version() -> str:
    # Lazy import: this module is imported during methylsim/__init__ before __version__
    # is bound, so a top-level `from . import __version__` would fail.
    try:
        from . import __version__
        return __version__
    except Exception:
        return "unknown"


def run_pipeline(run: RunConfig, keep_unconverted: bool = True,
                 keep_intermediates: bool = True) -> dict:
    """Build truth reference, simulate reads, overlay conversion. Returns a summary dict.

    ``keep_unconverted`` also writes the pre-conversion FASTQs (a second full read set).
    ``keep_intermediates`` keeps ART's raw ``art.sam`` / ``art*.fq`` after conversion;
    set it False on chromosome-scale runs to reclaim tens of GB (the converted SAM and
    ``reads_*.fq`` fully supersede them).
    """
    ensure_dir(run.outdir)
    t0 = time.time()

    # ----- stage 1a: modified reference + SNP truth ---------------------------------
    ref_rng = spawn_rng(run.seed, "reference")
    refinfo = build_modified_reference(run, ref_rng)

    # ----- stage 1b: per-CpG methylation truth --------------------------------------
    meth_rng = spawn_rng(run.seed, "methylation")
    methinfo = assign_methylation(
        seq=refinfo["seq"],
        model=run.methylation,
        rng=meth_rng,
        chrom=refinfo["chrom"],
        start0=refinfo["start0"],
        contig=refinfo["contig"],
        outdir=run.outdir,
    )

    # ----- stage 2: simulate reads (ART) --------------------------------------------
    sim_prefix = run.path("art")
    artout = run_art(refinfo["paths"]["modified_ref"], sim_prefix, run.sim, run.seed)

    # ----- stage 3: overlay conversion ----------------------------------------------
    conv_rng = spawn_rng(run.seed, "conversion")
    engine = ConversionEngine(
        protocol=run.protocol,
        betas=methinfo["betas"],
        modified_ref_fa=refinfo["paths"]["modified_ref"],
        rng=conv_rng,
        betas_bot=methinfo.get("betas_bot"),
        ob_fraction=run.sim.ob_fraction,
    )
    fq1 = run.path("reads_1.fq")
    fq2 = run.path("reads_2.fq") if run.sim.paired else None
    converted_sam = run.path("converted.sam")
    unconv = (run.path("unconverted_1.fq"), run.path("unconverted_2.fq") if run.sim.paired else None) if keep_unconverted else None
    conv_stats = engine.convert_sam(
        sam_in=artout["sam"],
        fq1_out=fq1,
        fq2_out=fq2,
        converted_sam_out=converted_sam,
        paired=run.sim.paired,
        keep_unconverted_fastq=unconv,
        progress_every=100_000,
    )

    # ----- cleanup: drop ART intermediates the converted outputs supersede ----------
    art_sam_path = artout["sam"]
    if not keep_intermediates:
        for tmp in (artout["sam"], artout["fq1"], artout.get("fq2")):
            if tmp:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        art_sam_path = None

    # ----- manifest ------------------------------------------------------------------
    # Absolute paths so the run directory is re-validatable from any cwd.
    cfg = run.to_dict()
    cfg["reference"] = os.path.abspath(run.reference)
    summary = {
        "config": cfg,
        "reference": {
            "contig": refinfo["contig"],
            "chrom": refinfo["chrom"],
            "start0": refinfo["start0"],
            "end0": refinfo["end0"],
            "length": refinfo["length"],
            "n_snps": len(refinfo["snps"]),
        },
        "methylation": {"n_cpg": methinfo["n_cpg"]},
        "conversion": conv_stats,
        "art": {"cmd": artout["cmd"], "version": artout.get("version"),
                "bin": artout.get("bin")},
        "versions": {"numpy": np.__version__, "methylsim": _methylsim_version()},
        "paths": {
            k: (os.path.abspath(v) if v else v)
            for k, v in {
                **refinfo["paths"],
                **methinfo["paths"],
                "art_sam": art_sam_path,
                "reads_1": fq1,
                "reads_2": fq2,
                "converted_sam": converted_sam,
                "unconverted_1": unconv[0] if unconv else None,
                "unconverted_2": unconv[1] if unconv else None,
            }.items()
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(run.path("truth.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    return summary
