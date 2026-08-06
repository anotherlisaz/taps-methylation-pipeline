"""Stage 1a: extract a region, insert ground-truth SNPs, write the modified reference."""
from __future__ import annotations

import difflib
import os
import re
import sys
from typing import Optional

import numpy as np
import pysam

from .config import RunConfig, SnpModel
from .utils import write_fasta, ensure_dir, ensure_faidx

_TRANSITION = {"A": "G", "G": "A", "C": "T", "T": "C"}
_BASES = ("A", "C", "G", "T")
_REGION_RE = re.compile(r"^(?P<chrom>[^:]+)(?::(?P<start>[\d,]+)-(?P<end>[\d,]+))?$")


def parse_region(region: str, fasta: pysam.FastaFile) -> tuple[str, int, int]:
    """Return ``(chrom, start0, end0)`` half-open, 0-based.

    Accepts ``chrom`` (whole sequence) or ``chrom:start-end`` (1-based, inclusive).
    """
    m = _REGION_RE.match(region.strip())
    if not m:
        raise ValueError(f"cannot parse region {region!r}")
    chrom = m.group("chrom")
    if chrom not in fasta.references:
        near = difflib.get_close_matches(chrom, list(fasta.references), n=3, cutoff=0.4)
        hint = f" did you mean {near}?" if near else ""
        raise ValueError(
            f"contig {chrom!r} not in reference "
            f"({len(fasta.references)} contigs, e.g. {list(fasta.references[:3])}).{hint} "
            f"Note GRCh38 uses versioned RefSeq accessions like 'NC_000019.10', not 'chr19'."
        )
    full_len = fasta.get_reference_length(chrom)
    if m.group("start") is None:
        return chrom, 0, full_len
    start1 = int(m.group("start").replace(",", ""))
    end1 = int(m.group("end").replace(",", ""))
    if start1 < 1 or end1 < start1 or end1 > full_len:
        raise ValueError(f"region {region!r} out of bounds (contig length {full_len})")
    return chrom, start1 - 1, end1


def _choose_snp_positions(seq: str, model: SnpModel, rng: np.random.Generator) -> list[int]:
    """Pick 0-based positions among unambiguous ACGT bases."""
    valid = np.fromiter((1 if b in "ACGT" else 0 for b in seq), dtype=np.int8)
    valid_idx = np.flatnonzero(valid)
    if valid_idx.size == 0:
        return []
    if model.mode == "count":
        n = min(int(model.count), valid_idx.size)
    else:
        n = int(rng.binomial(valid_idx.size, model.rate))
    if n <= 0:
        return []
    chosen = rng.choice(valid_idx, size=n, replace=False)
    return sorted(int(x) for x in chosen)


def _pick_alt(ref_base: str, model: SnpModel, rng: np.random.Generator) -> tuple[str, str]:
    """Return ``(alt_base, kind)`` where kind is ``'ti'`` or ``'tv'``."""
    p_ti = model.ti_tv / (model.ti_tv + 1.0)
    if rng.random() < p_ti:
        return _TRANSITION[ref_base], "ti"
    tv = [b for b in _BASES if b != ref_base and b != _TRANSITION[ref_base]]
    return tv[int(rng.integers(len(tv)))], "tv"


def build_modified_reference(run: RunConfig, rng: np.random.Generator) -> dict:
    """Extract the region, insert SNPs, write modified FASTA + truth files.

    Returns a dict describing the modified contig and the SNP truth set.
    """
    ensure_dir(run.outdir)
    ref_to_open = ensure_faidx(run.reference, run.outdir)
    with pysam.FastaFile(ref_to_open) as fasta:
        chrom, start0, end0 = parse_region(run.region, fasta)
        seq = fasta.fetch(chrom, start0, end0).upper()

    # Surface a no-signal region (e.g. a centromeric/telomeric N-gap) at stage 1 rather
    # than letting it fail opaquely at validation with all-None metrics.
    n_acgt = sum(seq.count(b) for b in "ACGT")
    if n_acgt == 0:
        print(
            f"WARNING: region {chrom}:{start0 + 1}-{end0} has no A/C/G/T bases "
            f"(all-N gap); no SNPs or CpGs will be generated",
            file=sys.stderr,
        )

    contig = f"{chrom}_{start0 + 1}_{end0}"
    seq_arr = list(seq)

    positions = _choose_snp_positions(seq, run.snp, rng)
    snps = []
    for p in positions:
        ref_base = seq_arr[p]
        alt, kind = _pick_alt(ref_base, run.snp, rng)
        seq_arr[p] = alt
        snps.append(
            {
                "local_pos": p,                 # 0-based within region
                "genomic_pos": start0 + p + 1,  # 1-based genomic
                "ref": ref_base,
                "alt": alt,
                "kind": kind,
            }
        )
    mod_seq = "".join(seq_arr)

    paths = {
        "modified_ref": run.path("modified_reference.fa"),
        "truth_snps_tsv": run.path("truth_snps.tsv"),
        "truth_snps_vcf": run.path("truth_snps.vcf"),
    }
    write_fasta(paths["modified_ref"], contig, mod_seq)
    pysam.faidx(paths["modified_ref"])
    _write_snp_truth(paths, snps, chrom, contig)

    return {
        "contig": contig,
        "chrom": chrom,
        "start0": start0,
        "end0": end0,
        "length": len(mod_seq),
        "seq": mod_seq,
        "snps": snps,
        "paths": paths,
    }


def _write_snp_truth(paths: dict, snps: list, chrom: str, contig: str) -> None:
    with open(paths["truth_snps_tsv"], "w") as fh:
        fh.write("contig\tlocal_pos0\tgenomic_chrom\tgenomic_pos1\tref\talt\tkind\n")
        for s in snps:
            fh.write(
                f"{contig}\t{s['local_pos']}\t{chrom}\t{s['genomic_pos']}\t"
                f"{s['ref']}\t{s['alt']}\t{s['kind']}\n"
            )
    with open(paths["truth_snps_vcf"], "w") as fh:
        fh.write("##fileformat=VCFv4.2\n")
        fh.write(f"##source=methylsim\n")
        fh.write('##INFO=<ID=KIND,Number=1,Type=String,Description="ti or tv">\n')
        fh.write('##INFO=<ID=LP,Number=1,Type=Integer,Description="0-based local position">\n')
        fh.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
        for s in snps:
            fh.write(
                f"{chrom}\t{s['genomic_pos']}\t.\t{s['ref']}\t{s['alt']}\t.\tPASS\t"
                f"KIND={s['kind']};LP={s['local_pos']}\n"
            )
