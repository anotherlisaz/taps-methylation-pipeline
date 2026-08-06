"""Stage 1b: assign a methylation level to every CpG (bimodal model or real profile)."""
from __future__ import annotations

from typing import Optional

import numpy as np

from .config import MethylationModel, RunConfig
from .utils import ensure_dir


def find_cpg_positions(seq: str) -> np.ndarray:
    """0-based positions of the C in every ``CG`` dinucleotide (top strand)."""
    positions = []
    start = 0
    while True:
        i = seq.find("CG", start)
        if i == -1:
            break
        positions.append(i)
        start = i + 1  # allow overlapping search (CGCG -> 0 and 2)
    return np.asarray(positions, dtype=np.int64)


def _sample_bimodal(n: int, model: MethylationModel, rng: np.random.Generator) -> np.ndarray:
    """Draw ``n`` betas from a two-component Beta mixture with peaks near 0 and 1."""
    if n == 0:
        return np.empty(0, dtype=float)
    is_high = rng.random(n) < model.w_high
    hi = rng.beta(model.a_hi, model.b_hi, size=n)
    lo = rng.beta(model.a_lo, model.b_lo, size=n)
    return np.where(is_high, hi, lo)


def _load_profile(path: str, chrom: Optional[str] = None) -> dict[int, float]:
    """Load a methylation profile into ``{genomic_pos1 -> beta}`` keyed by the top-strand C.

    Formats auto-detected per row:

    * Bismark **cytosine report** (7 cols, strand-aware):
      ``chrom pos strand n_meth n_unmeth context tri``. ``+`` rows key the top-strand C
      at ``pos``; ``-`` rows key it at ``pos-1`` (the bottom-strand C of a CpG sits one
      base 3' of the top-strand C), so both strands fold onto the same CpG. ``beta =
      n_meth / (n_meth + n_unmeth)``; zero-coverage rows are skipped.
    * Bismark **coverage .cov** (6 cols): ``chrom start1 end1 meth% n_meth n_unmeth``.
      Column 4 is a **percentage** by spec and is always divided by 100.
    * **bedGraph** (4-5 cols): ``chrom start0 end1 value``. Treated as a fraction unless
      *any* value in the file exceeds 1.0, in which case the whole file is read as percent.

    ``chrom`` (when given) restricts rows to that contig, so a genome-wide profile cannot
    leak a position from another chromosome into the simulated region. Malformed rows
    (non-numeric / NA / header lines) are skipped rather than aborting the whole load.

    Note: a plain per-strand ``.cov`` (no strand column) only carries the top-strand C of
    each CpG; for bottom-strand coverage to be used, supply a cytosine report (or merge
    strands with ``coverage2cytosine --merge_CpG``). Uncovered top-strand loci fall back
    to the bimodal draw.
    """
    out: dict[int, float] = {}
    bedgraph_rows: list[tuple[int, float]] = []
    bedgraph_percent = False
    with open(path) as fh:
        for line in fh:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            f = line.split()
            if chrom is not None and f and f[0] != chrom:
                continue
            try:
                if len(f) >= 7 and f[2] in ("+", "-"):  # Bismark cytosine report
                    n_meth, n_unmeth = int(f[3]), int(f[4])
                    denom = n_meth + n_unmeth
                    if denom == 0:
                        continue  # no coverage at this cytosine
                    pos = int(f[1])
                    pos1 = pos if f[2] == "+" else pos - 1  # fold onto the top-strand C
                    out[pos1] = max(0.0, min(1.0, n_meth / denom))
                elif len(f) >= 6:  # Bismark coverage: 1-based C, col 4 is a percentage
                    val = float(f[3])
                    if val != val:  # NaN
                        continue
                    out[int(f[1])] = max(0.0, min(1.0, val / 100.0))
                elif len(f) >= 4:  # bedGraph: 0-based start, C at start0+1
                    val = float(f[3])
                    if val != val:  # NaN
                        continue
                    if val > 1.0:
                        bedgraph_percent = True
                    bedgraph_rows.append((int(f[1]) + 1, val))
                else:
                    continue
            except ValueError:
                continue  # skip header / NA / non-numeric rows
    # Apply the per-file bedGraph scale decision once all rows are seen.
    for pos1, val in bedgraph_rows:
        if bedgraph_percent:
            val /= 100.0
        out[pos1] = max(0.0, min(1.0, val))
    return out


def assign_methylation(
    seq: str,
    model: MethylationModel,
    rng: np.random.Generator,
    chrom: str,
    start0: int,
    contig: str,
    outdir: str,
) -> dict:
    """Assign betas to all CpGs. Returns ``{betas, n_cpg, paths}``.

    ``betas`` maps the 0-based local C position to its methylation level in [0,1].
    Methylation is symmetric, so the same beta describes both strands of the CpG.
    """
    ensure_dir(outdir)
    cpg = find_cpg_positions(seq)
    betas_arr = _sample_bimodal(cpg.size, model, rng)

    if model.mode == "file" and model.profile_path:
        profile = _load_profile(model.profile_path, chrom)
        n_from_file = 0
        for k, local_c in enumerate(cpg):
            genomic_pos1 = start0 + int(local_c) + 1
            if genomic_pos1 in profile:
                betas_arr[k] = profile[genomic_pos1]
                n_from_file += 1
        # CpGs absent from the profile keep their bimodal fallback draw.

    betas = {int(p): float(b) for p, b in zip(cpg, betas_arr)}

    tsv = f"{outdir}/cpg_methylation.tsv"
    bg = f"{outdir}/cpg_methylation.bedGraph"
    with open(tsv, "w") as fh:
        fh.write("contig\tlocal_c_pos0\tgenomic_chrom\tgenomic_c_pos1\tbeta\tcontext\n")
        for p in cpg:
            gp = start0 + int(p) + 1
            fh.write(f"{contig}\t{int(p)}\t{chrom}\t{gp}\t{betas[int(p)]:.4f}\tCpG\n")
    with open(bg, "w") as fh:
        fh.write(f'track type=bedGraph name="methylsim_truth"\n')
        for p in cpg:
            gp0 = start0 + int(p)
            fh.write(f"{chrom}\t{gp0}\t{gp0 + 1}\t{betas[int(p)]:.4f}\n")

    return {
        "betas": betas,
        "n_cpg": int(cpg.size),
        "paths": {"methylation_tsv": tsv, "methylation_bedgraph": bg},
    }
