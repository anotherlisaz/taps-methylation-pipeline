"""Stage 3: the universal conversion engine — overlay conversion onto simulated reads.

Works entirely in forward-reference (SAM SEQ) space:

* forward-origin read (FLAG & 0x10 == 0): a reference **C** read as ``C`` may convert C->T.
* reverse-origin read (FLAG & 0x10 != 0): a reference **G** read as ``G`` may convert G->A
  (a bottom-strand C->T seen in forward-reference orientation).

CpG methylation is symmetric; ``betas`` is keyed by the top-strand C position ``j`` of
each CpG. For a forward C at ``j`` the level is ``betas[j]``; for a reverse G at ``p`` the
partner C is at ``p-1`` so the level is ``betas[p-1]``. Non-CpG cytosines use
``protocol.noncpg_level``.
"""
from __future__ import annotations

import os
import sys
from typing import Optional

import numpy as np
import pysam

from .config import ConversionProtocol
from .utils import revcomp, cigar_to_tuples, iter_aligned_pairs, fragment_strand, fragment_strand_biased

# SAM FLAG bits
_F_UNMAPPED = 0x4
_F_REVERSE = 0x10
_F_READ2 = 0x80
_F_SECONDARY = 0x100
_F_SUPPLEMENTARY = 0x800


class ConversionEngine:
    def __init__(
        self,
        protocol: ConversionProtocol,
        betas: dict[int, float],
        modified_ref_fa: str,
        rng: np.random.Generator,
        betas_bot: Optional[dict[int, float]] = None,
        ob_fraction: float = 0.5,
    ) -> None:
        self.protocol = protocol
        # P(original-bottom). 0.5 == legacy balanced library (byte-identical). Lower ->
        # OT-biased -> thin opposite strand at ref-C CpGs (stresses opposite-strand genotyping).
        self.ob_fraction = ob_fraction
        self.betas = betas  # TOP-strand levels (CpG C at j)
        # BOTTOM-strand levels (CpG C at j read via the G at j+1). Defaults to the top
        # levels => symmetric methylation (the historical behaviour). When a separate
        # bottom map is supplied (hemimethylation), the two strands convert independently.
        self.betas_bot = betas_bot if betas_bot is not None else betas
        self.rng = rng
        with pysam.FastaFile(modified_ref_fa) as fa:
            if len(fa.references) != 1:
                raise ValueError("modified reference must contain exactly one contig")
            self.contig = fa.references[0]
            self.ref = fa.fetch(self.contig).upper()
        self.L = len(self.ref)
        self.noncpg_level = protocol.noncpg_level

    # ----- methylation level lookup --------------------------------------------------
    def methyl_level(self, ref_pos: int, strand: str) -> float:
        """Methylation level of the cytosine read at ``ref_pos`` on the given strand."""
        if strand == "+":  # reference C; CpG iff next base is G
            if ref_pos + 1 < self.L and self.ref[ref_pos + 1] == "G":
                return self.betas.get(ref_pos, self.noncpg_level)
            return self.noncpg_level
        else:  # reference G; partner C is at ref_pos-1 (bottom-strand C of the CpG)
            if ref_pos - 1 >= 0 and self.ref[ref_pos - 1] == "C":
                return self.betas_bot.get(ref_pos - 1, self.noncpg_level)
            return self.noncpg_level

    # ----- per-read conversion -------------------------------------------------------
    def _convert_seq(self, seq: str, pos0: int, cigar, strand: str, stats: dict) -> str:
        """Apply conversion to one read aligned at ``pos0``.

        ``strand`` is the read's *fragment* strand of origin: ``"+"`` (original-top, OT)
        converts reference C->T; ``"-"`` (original-bottom, OB) converts reference G->A.
        Both mates of a fragment pass the same ``strand``.
        """
        ref = self.ref
        L = self.L
        if strand == "-":
            from_base, to_base = "G", "A"
        else:
            from_base, to_base = "C", "T"

        # Collect eligible read indices and their per-base conversion probability.
        idxs: list[int] = []
        probs: list[float] = []
        cpg_flags: list[bool] = []
        for qi, rp in iter_aligned_pairs(pos0, cigar, len(seq)):
            if rp < 0 or rp >= L:
                continue
            if ref[rp] != from_base or seq[qi] != from_base:
                continue
            m = self.methyl_level(rp, strand)
            idxs.append(qi)
            probs.append(self.protocol.prob_convert(m))
            # CpG context flag for stats
            if strand == "+":
                cpg_flags.append(rp + 1 < L and ref[rp + 1] == "G")
            else:
                cpg_flags.append(rp - 1 >= 0 and ref[rp - 1] == "C")

        if not idxs:
            return seq

        draws = self.rng.random(len(idxs))
        s = list(seq)
        for k, qi in enumerate(idxs):
            stats["eligible"] += 1
            if cpg_flags[k]:
                stats["eligible_cpg"] += 1
            if draws[k] < probs[k]:
                s[qi] = to_base
                stats["converted"] += 1
                if cpg_flags[k]:
                    stats["converted_cpg"] += 1
        return "".join(s)

    # ----- whole-SAM driver ----------------------------------------------------------
    def convert_sam(
        self,
        sam_in: str,
        fq1_out: str,
        converted_sam_out: str,
        fq2_out: Optional[str] = None,
        paired: bool = True,
        keep_unconverted_fastq: Optional[tuple[str, Optional[str]]] = None,
        progress_every: int = 0,
    ) -> dict:
        """Apply conversion to every read in ``sam_in``.

        Writes converted FASTQ(s) and a converted SAM (forward-ref SEQ replaced). If
        ``keep_unconverted_fastq`` is given as ``(fq1, fq2)`` the pre-conversion reads are
        also written there (useful for differential validation).
        """
        stats = {
            "reads": 0,
            "reads_skipped": 0,
            "eligible": 0,
            "converted": 0,
            "eligible_cpg": 0,
            "converted_cpg": 0,
        }
        # Write to temp files and atomically rename on success, so a mid-loop failure
        # never leaves truncated FASTQ/SAM behind for a downstream stage to consume.
        final = {fq1_out: fq1_out + ".tmp", converted_sam_out: converted_sam_out + ".tmp"}
        f1 = open(final[fq1_out], "w")
        csam = open(final[converted_sam_out], "w")
        f2 = u1 = u2 = None
        if paired and fq2_out:
            final[fq2_out] = fq2_out + ".tmp"; f2 = open(final[fq2_out], "w")
        if keep_unconverted_fastq:
            final[keep_unconverted_fastq[0]] = keep_unconverted_fastq[0] + ".tmp"
            u1 = open(final[keep_unconverted_fastq[0]], "w")
            if paired and keep_unconverted_fastq[1]:
                final[keep_unconverted_fastq[1]] = keep_unconverted_fastq[1] + ".tmp"
                u2 = open(final[keep_unconverted_fastq[1]], "w")
        ok = False
        try:
            with open(sam_in) as sam:
                for line in sam:
                    if line.startswith("@"):
                        csam.write(line)
                        continue
                    fields = line.rstrip("\n").split("\t")
                    if len(fields) < 11:
                        stats["reads_skipped"] += 1
                        continue
                    try:
                        flag = int(fields[1])
                        pos0 = int(fields[3]) - 1
                    except ValueError:  # malformed FLAG/POS -> skip the record
                        stats["reads_skipped"] += 1
                        continue
                    if flag & (_F_UNMAPPED | _F_SECONDARY | _F_SUPPLEMENTARY):
                        stats["reads_skipped"] += 1
                        continue
                    qname = fields[0]
                    cigar = cigar_to_tuples(fields[5])
                    seq = fields[9]
                    qual = fields[10]
                    if seq == "*" or not cigar:
                        stats["reads_skipped"] += 1
                        continue
                    is_reverse = bool(flag & _F_REVERSE)  # FLAG: sequencing orientation
                    is_read2 = bool(flag & _F_READ2)
                    stats["reads"] += 1

                    # Conversion is per FRAGMENT strand of origin (both mates the same),
                    # not per read FLAG, so the read pair is internally consistent.
                    frag_strand = fragment_strand_biased(qname, self.ob_fraction)
                    is_ob = frag_strand == "-"
                    new_seq = self._convert_seq(seq, pos0, cigar, frag_strand, stats)

                    # converted SAM record (SEQ field replaced; forward-ref, for validation)
                    fields[9] = new_seq
                    csam.write("\t".join(fields) + "\n")

                    # FASTQ output. To emit a real DIRECTIONAL library, an OB ('-') fragment
                    # must MAP REVERSE (so a caller reads its strand from orientation, not
                    # from the sparse TAPS conversion pattern). We therefore flip both the
                    # mapping orientation and the R1/R2 role for OB fragments: OT -> R1
                    # forward / R2 reverse (Watson_C2T pair); OB -> R1 reverse / R2 forward
                    # (Crick_G2A pair). FLAG bits are only ART's sequencing orientation.
                    # A real DIRECTIONAL library encodes the strand in the MAPPING
                    # ORIENTATION (OT -> forward, OB -> reverse). For single-end we must set
                    # orientation purely from the fragment strand and DISCARD ART's random
                    # per-read sequencing orientation: ART simulates single-end reads from
                    # both genomic strands, so `is_reverse` is a ~50/50 coin INDEPENDENT of
                    # fragment_strand. XORing the two independent coins makes the written
                    # orientation statistically independent of the conversion direction, so a
                    # caller that reads strand from orientation pools OT and OB and collapses
                    # to ~50% (2x dilution) at methylated CpGs. (Paired-end keeps the FLAG-
                    # based flip, where is_reverse encodes the mate role; PE directionality is
                    # handled separately — see ШАГ 8.)
                    if paired:
                        out_reverse = is_reverse ^ is_ob  # which way this read aligns
                        out_read2 = is_read2 ^ is_ob      # which mate file it belongs to
                    else:
                        out_reverse = is_ob               # SE: orientation == fragment strand
                        out_read2 = False
                    if out_reverse:
                        out_seq, out_qual = revcomp(new_seq), qual[::-1]
                        raw_seq, raw_qual = revcomp(seq), qual[::-1]
                    else:
                        out_seq, out_qual = new_seq, qual
                        raw_seq, raw_qual = seq, qual
                    suffix = "/2" if (paired and out_read2) else "/1"
                    tgt = f2 if (paired and out_read2 and f2) else f1
                    tgt.write(f"@{qname}{suffix}\n{out_seq}\n+\n{out_qual}\n")
                    if u1 is not None:
                        utgt = u2 if (paired and out_read2 and u2) else u1
                        utgt.write(f"@{qname}{suffix}\n{raw_seq}\n+\n{raw_qual}\n")

                    # Progress for long whole-chromosome runs (stderr only, so no
                    # artifact is polluted and determinism is unaffected).
                    if progress_every and stats["reads"] % progress_every == 0:
                        print(f"[methylsim] conversion: {stats['reads']} reads processed",
                              file=sys.stderr, flush=True)
            ok = True
        finally:
            for fh in (f1, f2, csam, u1, u2):
                if fh:
                    fh.close()
            if ok:
                for dest, tmp in final.items():
                    os.replace(tmp, dest)
            else:  # clean up partial temp files
                for tmp in final.values():
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass

        stats["conversion_rate"] = (
            stats["converted"] / stats["eligible"] if stats["eligible"] else 0.0
        )
        stats["cpg_conversion_rate"] = (
            stats["converted_cpg"] / stats["eligible_cpg"] if stats["eligible_cpg"] else 0.0
        )
        return stats
