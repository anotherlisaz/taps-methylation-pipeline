"""Low-level helpers: sequence ops, FASTA IO, RNG management."""
from __future__ import annotations

import os
import re
from typing import Iterator, Optional

import numpy as np
import pysam

# Full IUPAC-aware complement (unknowns map to N).
_COMPLEMENT = bytes.maketrans(
    b"ACGTNacgtnRYSWKMBDHVryswkmbdhv",
    b"TGCANtgcanYRSWMKVHDByrswmkvhdb",
)


def revcomp(seq: str) -> str:
    """Reverse complement of an ASCII DNA string."""
    return seq.translate(_COMPLEMENT)[::-1]


def comp_base(base: str) -> str:
    return base.translate(_COMPLEMENT)


def write_fasta(path: str, name: str, seq: str, width: int = 60) -> None:
    """Write a single-record FASTA with line wrapping."""
    with open(path, "w") as fh:
        fh.write(f">{name}\n")
        for i in range(0, len(seq), width):
            fh.write(seq[i : i + width])
            fh.write("\n")


def stable_hash(s: str) -> int:
    """Platform-stable 64-bit FNV-1a hash of a string (reproducible across runs/hosts)."""
    acc = 0xCBF29CE484222325
    for ch in s.encode("utf-8"):
        acc ^= ch
        acc = (acc * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return acc


def fragment_strand(qname: str) -> str:
    """Strand of origin of a read *fragment* (read pair), keyed by its QNAME.

    Returns ``"+"`` for an original-top (OT) fragment, ``"-"`` for original-bottom (OB),
    ~50/50 and deterministic. Both mates of a pair share the QNAME, so they get the SAME
    strand. TAPS conversion is then applied per *fragment* (OT: reference C->T on both
    mates; OB: reference G->A on both mates), exactly as a real directional library —
    rather than per read FLAG, which would make the two mates of one fragment carry
    inconsistent conversion and look like ~50% conversion to standard callers.
    """
    return "-" if (stable_hash(qname) & 1) else "+"


def fragment_strand_biased(qname: str, ob_fraction: float = 0.5) -> str:
    """Like :func:`fragment_strand` but with a tunable OB (``"-"``) probability.

    ``ob_fraction`` is P(original-bottom). At the default ``0.5`` this returns the exact
    same value as :func:`fragment_strand` (same ``& 1`` bit), so existing runs stay
    byte-identical. Lowering it biases the library toward OT (``"+"``) fragments, which
    thins the OPPOSITE (genotyping) strand at reference-C CpGs — used to stress callers
    that genotype only from the opposite strand (e.g. rastair: a variant covered only on
    the methylated strand is forced to HomRef). Deterministic per QNAME.
    """
    h = stable_hash(qname)
    if ob_fraction == 0.5:
        return "-" if (h & 1) else "+"
    # A uniform in [0,1) from high bits (independent of the &1 legacy bit).
    u = ((h >> 11) & 0xFFFFFFFF) / 4294967296.0
    return "-" if u < ob_fraction else "+"


def spawn_rng(seed: int, *labels: str) -> np.random.Generator:
    """Deterministic independent sub-stream from a master seed and string labels.

    Using a stable hash of the labels as spawn keys means every named stage
    (``"reference"``, ``"methylation"``, ``"conversion"``) gets its own reproducible
    stream that does not depend on call order between stages.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    # Stable, platform-independent integer from the labels.
    acc = 0
    for lab in labels:
        for ch in lab.encode("utf-8"):
            acc = (acc * 1000003 + ch) & 0xFFFFFFFFFFFFFFFF
    ss = np.random.SeedSequence(entropy=seed, spawn_key=(acc,))
    return np.random.default_rng(ss)


_CIGAR_RE = re.compile(r"(\d+)([MIDNSHP=X])")


def cigar_to_tuples(cigar: str) -> list[tuple[str, int]]:
    """Parse a CIGAR string into ``[(op, length), ...]``. Handles ``=``/``X``/``M``/etc.

    Malformed CIGARs (an op with no length prefix, stray characters, unknown ops) are
    rejected by returning ``[]`` rather than raising, so a single bad SAM record cannot
    abort a whole pass. ``*`` (no alignment) also yields ``[]``.
    """
    if cigar == "*" or not cigar:
        return []
    out: list[tuple[str, int]] = []
    consumed = 0
    for m in _CIGAR_RE.finditer(cigar):
        out.append((m.group(2), int(m.group(1))))
        consumed += len(m.group(0))
    if consumed != len(cigar):  # leftover characters => malformed
        return []
    return out


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def ensure_faidx(reference: str, outdir: str) -> str:
    """Return a FASTA path that has a ``.fai`` index, building it if necessary.

    ``pysam.faidx`` can only write the index next to its input FASTA. On a server the
    genome often lives in a shared, read-only directory, so a plain ``pysam.faidx`` would
    abort the whole run. This helper keeps the happy path identical (index in place when
    writable, or already present) and otherwise falls back to indexing a symlink placed in
    the writable ``outdir``. The returned path is the one to open with ``pysam.FastaFile``
    (it always has a sibling ``.fai`` and the same contig headers as ``reference``).
    """
    if os.path.exists(reference + ".fai"):
        return reference
    # Only attempt to index in place when the genome's directory is writable; otherwise
    # skip straight to the fallback so pysam/htslib does not print a permission-denied
    # error to stderr for what is an expected, handled case.
    ref_dir = os.path.dirname(os.path.abspath(reference)) or "."
    if os.access(ref_dir, os.W_OK):
        try:
            pysam.faidx(reference)
            return reference
        except Exception:
            pass  # fall through to the writable-symlink fallback
    ensure_dir(outdir)
    link = os.path.join(outdir, os.path.basename(reference))
    try:
        if not os.path.exists(link):
            os.symlink(os.path.abspath(reference), link)
        pysam.faidx(link)
        return link
    except Exception as e:
        raise RuntimeError(
            f"reference {reference!r} is not indexed and neither its directory nor "
            f"{outdir!r} is writable; pre-index it with `samtools faidx {reference}`"
        ) from e


# CIGAR ops that consume the query (read) and/or the reference.
_CONSUMES_QUERY = set("MIS=X")
_CONSUMES_REF = set("MDN=X")
_ALIGNED_OPS = set("M=X")  # both query and ref advance and bases are aligned


def iter_aligned_pairs(
    pos0: int, cigar: list[tuple[str, int]], seq_len: Optional[int] = None
) -> Iterator[tuple[int, int]]:
    """Yield ``(read_index, ref_pos0)`` for every aligned base.

    ``pos0`` is the 0-based reference start. Soft clips / insertions consume the read
    only; deletions/skips consume the reference only; M/=/X advance both and are the
    aligned positions we care about for conversion. When ``seq_len`` is given, aligned
    positions whose read index falls outside ``[0, seq_len)`` are skipped, so a CIGAR
    whose query span exceeds the SEQ length cannot trigger an out-of-range access.
    """
    qi = 0
    rp = pos0
    for op, length in cigar:
        if op in _ALIGNED_OPS:
            for k in range(length):
                q = qi + k
                if seq_len is not None and q >= seq_len:
                    return
                yield q, rp + k
            qi += length
            rp += length
        else:
            if op in _CONSUMES_QUERY:
                qi += length
            if op in _CONSUMES_REF:
                rp += length
