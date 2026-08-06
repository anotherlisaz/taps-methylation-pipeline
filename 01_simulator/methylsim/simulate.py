"""Stage 2: wrap the ART Illumina read simulator (methylation-blind, realistic errors)."""
from __future__ import annotations

import os
import shutil
import subprocess
from typing import Optional

from .config import SimConfig


def resolve_art_bin(art_bin: str) -> str:
    """Find the ART binary on PATH or in a local conda env, else raise."""
    found = shutil.which(art_bin)
    if found:
        return found
    if os.path.isabs(art_bin) and os.path.exists(art_bin):
        return art_bin
    # common local fallbacks
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for cand in (
        os.path.join(here, "envs", "methylsim", "bin", "art_illumina"),
        os.path.join(os.getcwd(), "envs", "methylsim", "bin", "art_illumina"),
    ):
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(
        f"ART binary {art_bin!r} not found on PATH or in ./envs/methylsim/bin. "
        "Install with: CONDA_SUBDIR=osx-64 conda create -p ./envs/methylsim -c bioconda -c conda-forge art"
    )


# ART flags the engine controls; extra_args may not override them (input/output/length/
# coverage/seed/paired/SAM are all managed here, so a stray -o would silently redirect
# output outside outdir).
_RESERVED_ART_FLAGS = {
    "-i", "-o", "-l", "-f", "-rs", "-p", "-m", "-s", "-sam", "-na", "-ss",
    "-1", "-2", "-O",
}


def _art_version(art_path: str) -> Optional[str]:
    """Best-effort ART version string (never raises) for the run manifest."""
    try:
        p = subprocess.run([art_path], capture_output=True, text=True, timeout=15)
        for line in (p.stdout + p.stderr).splitlines():
            if "ersion" in line:  # matches "Version" / "version"
                return line.strip()
    except Exception:
        return None
    return None


def run_art(modified_ref_fa: str, out_prefix: str, sim: SimConfig, seed: int) -> dict:
    """Run ART and return ``{sam, fq1, fq2(optional), cmd, stdout, version, bin}``."""
    art = resolve_art_bin(sim.art_bin)
    rs = sim.seed if sim.seed else seed
    bad = [a for a in sim.extra_args if str(a).split("=", 1)[0] in _RESERVED_ART_FLAGS]
    if bad:
        flags = sorted({b.split("=", 1)[0] for b in bad})
        raise ValueError(
            f"sim.extra_args may not set engine-managed ART flags {flags}; these "
            f"(input/output/length/coverage/seed/paired/SAM) are controlled by methylsim. "
            f"extra_args is for tuning only."
        )
    cmd = [
        art,
        "-ss", sim.profile,
        "-sam", "-na",
        "-i", modified_ref_fa,
        "-l", str(sim.read_len),
        "-f", str(sim.coverage),
        "-o", out_prefix,
        "-rs", str(rs),
    ]
    if sim.paired:
        cmd += ["-p", "-m", str(sim.frag_mean), "-s", str(sim.frag_sd)]
    cmd += list(sim.extra_args)

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ART failed (exit {proc.returncode}).\nCMD: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    sam = out_prefix + ".sam"
    if sim.paired:
        fq1, fq2 = out_prefix + "1.fq", out_prefix + "2.fq"
    else:
        fq1, fq2 = out_prefix + ".fq", None
    for required in [sam, fq1] + ([fq2] if fq2 else []):
        if not os.path.exists(required):
            raise RuntimeError(f"ART did not produce expected output {required!r}\nSTDOUT:\n{proc.stdout}")
    return {"sam": sam, "fq1": fq1, "fq2": fq2, "cmd": cmd, "stdout": proc.stdout,
            "version": _art_version(art), "bin": art}
