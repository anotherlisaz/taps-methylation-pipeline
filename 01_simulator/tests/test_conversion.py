"""Tests for the universal ConversionEngine and the conversion math.

These tests are fully synthetic: a tiny hand-written ``modified_reference.fa`` and a
hand-written SAM are built in ``tmp_path`` so no ART run, no network, and no large
genome FASTA are needed. The conversion RNG is always a fixed-seed
``numpy.random.default_rng`` so converted output is deterministic.

Coverage:
  * ``ConversionProtocol.prob_convert`` for TAPS (methylated target) and WGBS
    (unmethylated target), including the residual term.
  * Strand-aware application: forward C->T and reverse G->A in forward-reference
    (SAM SEQ) space.
  * CpG context detection and the ``betas[p-1]`` lookup for reverse-strand G.
  * Non-CpG cytosines using ``protocol.noncpg_level`` rather than a CpG beta.
  * CIGAR walking via ``iter_aligned_pairs`` over =, X, I, D, S ops.
  * FASTQ orientation (revcomp SEQ + reversed QUAL for reverse-origin reads) and
    converted-SAM forward-reference SEQ replacement.
  * Robustness gaps that are confirmed-but-unfixed are pinned with
    ``pytest.mark.xfail`` so the correct behavior is documented and the test flips to
    a pass the moment the bug is fixed.

NOTE: this file only exercises public behavior; it does not modify methylsim.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

import methylsim
from methylsim.config import ConversionProtocol, make_protocol, MethylationModel, RunConfig
from methylsim.conversion import ConversionEngine
from methylsim.utils import (
    revcomp,
    cigar_to_tuples,
    iter_aligned_pairs,
    write_fasta,
)
import methylsim.methylation as methmod


SEED = 20240607


# --------------------------------------------------------------------------------------
# Fixtures / helpers
# --------------------------------------------------------------------------------------
def _rng():
    return np.random.default_rng(SEED)


def _write_ref(tmp_path, seq, name="contig1"):
    """Write a single-record FASTA and return its path."""
    fa = os.path.join(str(tmp_path), "modified_reference.fa")
    write_fasta(fa, name, seq)
    return fa


def _deterministic_protocol(target_state="methylated", noncpg_level=0.0):
    """efficiency=1, residual=0 -> prob_convert is exactly 0 or 1, so conversion is
    deterministic regardless of the RNG draw (a draw in [0,1) is < 1.0 and never < 0.0).
    """
    return make_protocol(
        dict(
            name="det",
            target_state=target_state,
            efficiency=1.0,
            residual=0.0,
            noncpg_level=noncpg_level,
        )
    )


def _full_cigar(seq):
    return cigar_to_tuples(f"{len(seq)}M")


def _engine(tmp_path, ref, betas, protocol=None, name="contig1"):
    fa = _write_ref(tmp_path, ref, name=name)
    proto = protocol if protocol is not None else _deterministic_protocol()
    return ConversionEngine(proto, betas, fa, _rng())


def _empty_stats():
    return {
        "reads": 0,
        "reads_skipped": 0,
        "eligible": 0,
        "converted": 0,
        "eligible_cpg": 0,
        "converted_cpg": 0,
    }


# --------------------------------------------------------------------------------------
# prob_convert: TAPS (methylated target) vs WGBS (unmethylated target)
# --------------------------------------------------------------------------------------
class TestProbConvert:
    def test_taps_targets_methylated(self):
        # P = m*eff + (1-m)*resid
        p = ConversionProtocol(name="taps", target_state="methylated",
                               efficiency=0.995, residual=0.004)
        assert p.prob_convert(1.0) == pytest.approx(0.995)   # fully methylated -> eff
        assert p.prob_convert(0.0) == pytest.approx(0.004)   # unmethylated -> residual
        assert p.prob_convert(0.5) == pytest.approx(0.5 * 0.995 + 0.5 * 0.004)

    def test_wgbs_targets_unmethylated(self):
        # opposite polarity: P = (1-m)*eff + m*resid
        p = ConversionProtocol(name="wgbs", target_state="unmethylated",
                               efficiency=0.995, residual=0.004)
        assert p.prob_convert(0.0) == pytest.approx(0.995)   # unmethylated -> eff
        assert p.prob_convert(1.0) == pytest.approx(0.004)   # methylated -> residual
        assert p.prob_convert(0.5) == pytest.approx(0.5 * 0.995 + 0.5 * 0.004)

    def test_taps_and_wgbs_are_mirror_images(self):
        taps = make_protocol("taps")
        wgbs = make_protocol("wgbs")
        # Same eff/resid in the builtins -> prob_convert(m) under TAPS == prob_convert(1-m) under WGBS.
        assert taps.efficiency == wgbs.efficiency
        assert taps.residual == wgbs.residual
        for m in (0.0, 0.2, 0.5, 0.8, 1.0):
            assert taps.prob_convert(m) == pytest.approx(wgbs.prob_convert(1.0 - m))

    def test_residual_is_the_noise_floor(self):
        # With residual=0 the unmethylated cytosine never converts; with eff<1 the
        # methylated cytosine converts below 1.
        p = ConversionProtocol(name="x", target_state="methylated",
                               efficiency=0.99, residual=0.0)
        assert p.prob_convert(0.0) == pytest.approx(0.0)
        assert p.prob_convert(1.0) == pytest.approx(0.99)

    def test_prob_convert_bounds(self):
        p = make_protocol("emseq")  # target unmethylated, eff 0.998 resid 0.003
        for m in (0.0, 0.3, 0.7, 1.0):
            v = p.prob_convert(m)
            assert 0.0 <= v <= 1.0


# --------------------------------------------------------------------------------------
# methyl_level: CpG context + betas[p-1] for reverse, non-CpG -> noncpg_level
# --------------------------------------------------------------------------------------
class TestMethylLevel:
    def test_forward_cpg_uses_beta_at_c(self, tmp_path):
        # CpG C at index 1 (ref 'A C G ...'); non-CpG C at index 6 ('...A C A...')
        ref = "ACGTTACAAA"
        # find_cpg_positions documents the top-strand C of every CG dinucleotide.
        cpgs = methmod.find_cpg_positions(ref)
        assert 1 in cpgs and 6 not in cpgs
        betas = {1: 0.83}
        eng = _engine(tmp_path, ref, betas, protocol=_deterministic_protocol(noncpg_level=0.01))
        # forward C at the CpG -> its beta
        assert eng.methyl_level(1, "+") == pytest.approx(0.83)
        # forward C that is NOT a CpG (index 6, followed by A) -> noncpg_level
        assert ref[6] == "C"
        assert eng.methyl_level(6, "+") == pytest.approx(0.01)

    def test_reverse_g_uses_beta_at_p_minus_1(self, tmp_path):
        # CpG at C index 1 means G is at index 2; the reverse-strand G partner C is p-1.
        ref = "ACGTTACAAA"
        betas = {1: 0.77}
        eng = _engine(tmp_path, ref, betas, protocol=_deterministic_protocol(noncpg_level=0.02))
        # reverse G at index 2 -> betas[2-1] = betas[1]
        assert ref[2] == "G"
        assert eng.methyl_level(2, "-") == pytest.approx(0.77)

    def test_reverse_g_not_in_cpg_uses_noncpg(self, tmp_path):
        # A G whose preceding base is not C is not a CpG G -> noncpg_level.
        ref = "AAGTTACAAA"
        eng = _engine(tmp_path, ref, {}, protocol=_deterministic_protocol(noncpg_level=0.03))
        assert ref[2] == "G" and ref[1] != "C"
        assert eng.methyl_level(2, "-") == pytest.approx(0.03)

    def test_forward_c_at_end_of_ref_is_not_cpg(self, tmp_path):
        # trailing C with no following base -> cannot be a CpG -> noncpg_level
        ref = "AAAAATTTAC"
        eng = _engine(tmp_path, ref, {}, protocol=_deterministic_protocol(noncpg_level=0.04))
        assert ref[-1] == "C"
        assert eng.methyl_level(len(ref) - 1, "+") == pytest.approx(0.04)

    def test_reverse_g_at_start_of_ref_is_not_cpg(self, tmp_path):
        # leading G with no preceding base -> noncpg_level
        ref = "GATTTACAAA"
        eng = _engine(tmp_path, ref, {}, protocol=_deterministic_protocol(noncpg_level=0.05))
        assert ref[0] == "G"
        assert eng.methyl_level(0, "-") == pytest.approx(0.05)

    def test_missing_beta_in_cpg_falls_back_to_noncpg(self, tmp_path):
        # A genuine CpG C whose position is absent from betas falls back to noncpg_level.
        ref = "ACGTTACAAA"
        eng = _engine(tmp_path, ref, {}, protocol=_deterministic_protocol(noncpg_level=0.06))
        assert 1 in methmod.find_cpg_positions(ref)
        assert eng.methyl_level(1, "+") == pytest.approx(0.06)


# --------------------------------------------------------------------------------------
# Strand-aware single-read conversion (deterministic eff=1, resid=0)
# --------------------------------------------------------------------------------------
class TestStrandAwareConversion:
    def test_forward_converts_cpg_c_to_t(self, tmp_path):
        # CpG C at 1 and 5; both methylated -> both convert to T on a forward read.
        ref = "ACGTTCGAAA"  # CG at 1 and at 5
        assert list(methmod.find_cpg_positions(ref)) == [1, 5]
        eng = _engine(tmp_path, ref, {1: 1.0, 5: 1.0})
        out = eng._convert_seq(ref, 0, _full_cigar(ref), is_reverse=False, stats=_empty_stats())
        assert out == "ATGTTTGAAA"  # only the two CpG Cs flipped to T

    def test_reverse_converts_cpg_g_to_a(self, tmp_path):
        # Same ref; reverse-origin read converts the partner G (G@2->A, G@6->A).
        ref = "ACGTTCGAAA"
        eng = _engine(tmp_path, ref, {1: 1.0, 5: 1.0})
        out = eng._convert_seq(ref, 0, _full_cigar(ref), is_reverse=True, stats=_empty_stats())
        assert out == "ACATTCAAAA"  # the two CpG Gs flipped to A

    def test_forward_does_not_touch_g(self, tmp_path):
        # A forward read never converts G; a reverse read never converts C.
        ref = "ACGTTCGAAA"
        eng = _engine(tmp_path, ref, {1: 1.0, 5: 1.0})
        fwd = eng._convert_seq(ref, 0, _full_cigar(ref), is_reverse=False, stats=_empty_stats())
        assert "G" in ref and fwd.count("G") == ref.count("G")  # Gs untouched on forward
        rev = eng._convert_seq(ref, 0, _full_cigar(ref), is_reverse=True, stats=_empty_stats())
        assert rev.count("C") == ref.count("C")  # Cs untouched on reverse

    def test_only_read_base_matching_ref_converts(self, tmp_path):
        # If the READ base at a ref-C is not C (e.g. a sequencing mismatch), no conversion.
        ref = "ACGTTCGAAA"
        eng = _engine(tmp_path, ref, {1: 1.0, 5: 1.0})
        # read has 'A' where ref has the CpG C at index 1
        read = "AAGTTCGAAA"
        out = eng._convert_seq(read, 0, _full_cigar(read), is_reverse=False, stats=_empty_stats())
        # index 1 stays A (read != from_base); index 5 still converts C->T
        assert out[1] == "A"
        assert out[5] == "T"

    def test_unmethylated_cpg_does_not_convert_under_taps(self, tmp_path):
        # TAPS converts methylated; an unmethylated CpG (beta=0, resid=0) stays C.
        ref = "ACGTTCGAAA"
        eng = _engine(tmp_path, ref, {1: 0.0, 5: 0.0})
        out = eng._convert_seq(ref, 0, _full_cigar(ref), is_reverse=False, stats=_empty_stats())
        assert out == ref  # no conversion

    def test_wgbs_converts_unmethylated(self, tmp_path):
        # WGBS polarity: unmethylated CpG (beta=0) converts C->T; methylated stays.
        ref = "ACGTTCGAAA"
        proto = make_protocol(dict(name="w", target_state="unmethylated",
                                   efficiency=1.0, residual=0.0, noncpg_level=0.0))
        eng = _engine(tmp_path, ref, {1: 0.0, 5: 1.0}, protocol=proto)
        out = eng._convert_seq(ref, 0, _full_cigar(ref), is_reverse=False, stats=_empty_stats())
        # C@1 (beta 0) converts; C@5 (beta 1) stays
        assert out[1] == "T"
        assert out[5] == "C"

    def test_noncpg_c_converts_at_noncpg_level(self, tmp_path):
        # Non-CpG C should convert with prob = noncpg_level. With noncpg_level=1 and
        # eff=resid irrelevant (prob_convert(1.0) under methylated target = eff=1).
        ref = "AACATTTTTT"  # C at index 2; next base A -> not a CpG
        assert 2 not in methmod.find_cpg_positions(ref)
        proto = make_protocol(dict(name="d", target_state="methylated",
                                   efficiency=1.0, residual=0.0, noncpg_level=1.0))
        eng = _engine(tmp_path, ref, {}, protocol=proto)
        out = eng._convert_seq(ref, 0, _full_cigar(ref), is_reverse=False, stats=_empty_stats())
        assert out[2] == "T"  # non-CpG C converted because noncpg_level=1

    def test_noncpg_c_does_not_convert_when_noncpg_level_zero(self, tmp_path):
        ref = "AACATTTTTT"
        eng = _engine(tmp_path, ref, {}, protocol=_deterministic_protocol(noncpg_level=0.0))
        out = eng._convert_seq(ref, 0, _full_cigar(ref), is_reverse=False, stats=_empty_stats())
        assert out == ref  # non-CpG C left alone

    def test_stats_count_eligible_and_cpg(self, tmp_path):
        ref = "ACGTTCGAAA"  # two CpG Cs
        eng = _engine(tmp_path, ref, {1: 1.0, 5: 1.0}, protocol=_deterministic_protocol(noncpg_level=0.0))
        st = _empty_stats()
        eng._convert_seq(ref, 0, _full_cigar(ref), is_reverse=False, stats=st)
        assert st["eligible"] == 2
        assert st["eligible_cpg"] == 2
        assert st["converted"] == 2
        assert st["converted_cpg"] == 2

    def test_position_offset_pos0_shifts_ref_lookup(self, tmp_path):
        # A read aligned at pos0>0: the ref context is taken at pos0+qi, not qi.
        ref = "TTTTACGTTT"  # CpG C at index 5
        assert 5 in methmod.find_cpg_positions(ref)
        eng = _engine(tmp_path, ref, {5: 1.0})
        # read of length 5 aligned starting at ref pos 4 ("ACGTT")
        read = ref[4:9]  # "ACGTT"
        out = eng._convert_seq(read, 4, _full_cigar(read), is_reverse=False, stats=_empty_stats())
        # ref index 5 == read index 1 -> that C converts to T
        assert read[1] == "C"
        assert out[1] == "T"
        assert out == "ATGTT"

    def test_efficiency_fraction_converts_with_fixed_rng(self, tmp_path):
        # With eff in (0,1) the per-base draw decides; assert it is deterministic for a
        # fixed seed and that the conversion fraction is close to eff over many sites.
        n = 4000
        ref = "CG" * n  # n CpGs (every C at even index, G at odd)
        betas = {2 * i: 1.0 for i in range(n)}  # all fully methylated
        proto = make_protocol(dict(name="p", target_state="methylated",
                                   efficiency=0.9, residual=0.0, noncpg_level=0.0))
        eng = _engine(tmp_path, ref, betas, protocol=proto)
        st = _empty_stats()
        out = eng._convert_seq(ref, 0, _full_cigar(ref), is_reverse=False, stats=st)
        frac = st["converted"] / st["eligible"]
        assert st["eligible"] == n
        assert frac == pytest.approx(0.9, abs=0.02)
        # determinism: same seed -> identical output
        eng2 = _engine(tmp_path, ref, betas, protocol=proto)
        out2 = eng2._convert_seq(ref, 0, _full_cigar(ref), is_reverse=False, stats=_empty_stats())
        assert out == out2


# --------------------------------------------------------------------------------------
# CIGAR walking via iter_aligned_pairs: =, X, I, D, S
# --------------------------------------------------------------------------------------
class TestCigarWalking:
    def test_match_only(self):
        assert list(iter_aligned_pairs(10, cigar_to_tuples("3M"))) == [(0, 10), (1, 11), (2, 12)]

    def test_equal_and_mismatch_ops(self):
        # '=' and 'X' both consume query and ref and are aligned positions.
        pairs = list(iter_aligned_pairs(5, cigar_to_tuples("2=1X1=")))
        assert pairs == [(0, 5), (1, 6), (2, 7), (3, 8)]

    def test_soft_clip_consumes_query_only(self):
        # 2S then 3M: query indices 0,1 are clipped (consumed, not aligned); ref unchanged.
        pairs = list(iter_aligned_pairs(20, cigar_to_tuples("2S3M")))
        assert pairs == [(2, 20), (3, 21), (4, 22)]

    def test_insertion_consumes_query_only(self):
        # 2M 2I 2M: insertion advances the query cursor but not the ref.
        pairs = list(iter_aligned_pairs(0, cigar_to_tuples("2M2I2M")))
        assert pairs == [(0, 0), (1, 1), (4, 2), (5, 3)]

    def test_deletion_consumes_ref_only(self):
        # 2M 2D 2M: deletion advances the ref cursor but not the query.
        pairs = list(iter_aligned_pairs(0, cigar_to_tuples("2M2D2M")))
        assert pairs == [(0, 0), (1, 1), (2, 4), (3, 5)]

    def test_full_mixed_cigar(self):
        # 2S 3= 1X 2I 2D 2= aligned at ref 10 (verified against the engine semantics).
        pairs = list(iter_aligned_pairs(10, cigar_to_tuples("2S3=1X2I2D2=")))
        assert pairs == [(2, 10), (3, 11), (4, 12), (5, 13), (8, 16), (9, 17)]

    def test_conversion_through_insertion_and_deletion(self, tmp_path):
        # Build a read with an insertion so query and ref indices diverge, and check the
        # engine converts the correct READ index for a ref CpG C past the indel.
        #   ref:  A C G T A C G T   (CpG C at index 1 and index 5)
        ref = "ACGTACGT"
        assert list(methmod.find_cpg_positions(ref)) == [1, 5]
        eng = _engine(tmp_path, ref, {1: 1.0, 5: 1.0})
        # read = ref[0:4] + 2 inserted bases ("NN") + ref[4:8]
        #   CIGAR: 4M 2I 4M ; read indices: 0..3 align ref 0..3, 4..5 insertion, 6..9 align ref 4..7
        read = "ACGT" + "AA" + "ACGT"
        cig = cigar_to_tuples("4M2I4M")
        out = eng._convert_seq(read, 0, cig, is_reverse=False, stats=_empty_stats())
        # ref CpG C@1 -> read index 1 ; ref CpG C@5 -> read index 7
        assert read[1] == "C" and read[7] == "C"
        assert out[1] == "T"
        assert out[7] == "T"
        # inserted bases (indices 4,5) untouched
        assert out[4:6] == "AA"

    def test_x_op_aligned_base_converts(self, tmp_path):
        # A base reported under an 'X' (mismatch) op is still aligned; if it is a ref-C
        # CpG and the read base is C it should convert.
        ref = "ACGTT"
        eng = _engine(tmp_path, ref, {1: 1.0})
        # CIGAR 1=1X3= : index 1 is under 'X' but still aligned to ref pos 1
        read = "ACGTT"
        cig = cigar_to_tuples("1=1X3=")
        out = eng._convert_seq(read, 0, cig, is_reverse=False, stats=_empty_stats())
        assert out[1] == "T"


# --------------------------------------------------------------------------------------
# convert_sam: FASTQ orientation + converted-SAM SEQ replacement
# --------------------------------------------------------------------------------------
def _write_sam(path, contig, length, records):
    """records: list of (qname, flag, pos1, cigar, seq, qual)."""
    with open(path, "w") as fh:
        fh.write("@HD\tVN:1.6\n")
        fh.write(f"@SQ\tSN:{contig}\tLN:{length}\n")
        for qname, flag, pos1, cigar, seq, qual in records:
            fh.write(f"{qname}\t{flag}\t{contig}\t{pos1}\t60\t{cigar}\t*\t0\t0\t{seq}\t{qual}\n")


def _read_fastq(path):
    """Return list of (header, seq, qual)."""
    out = []
    with open(path) as fh:
        lines = [l.rstrip("\n") for l in fh]
    for i in range(0, len(lines), 4):
        out.append((lines[i], lines[i + 1], lines[i + 3]))
    return out


def _sam_records(path):
    recs = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("@"):
                continue
            recs.append(line.rstrip("\n").split("\t"))
    return recs


class TestConvertSam:
    CONTIG = "contig1"

    def _engine(self, tmp_path, ref, betas, protocol=None):
        return _engine(tmp_path, ref, betas, protocol=protocol, name=self.CONTIG)

    def test_forward_read_fastq_and_sam(self, tmp_path):
        ref = "ACGTTCGAAA"  # CpG Cs at 1,5
        eng = self._engine(tmp_path, ref, {1: 1.0, 5: 1.0})
        qual = "ABCDEFGHIJ"
        sam_in = os.path.join(str(tmp_path), "in.sam")
        _write_sam(sam_in, self.CONTIG, len(ref), [("r1", 0, 1, "10M", ref, qual)])
        fq1 = os.path.join(str(tmp_path), "r1.fq")
        csam = os.path.join(str(tmp_path), "c.sam")
        stats = eng.convert_sam(sam_in, fq1, csam, fq2_out=None, paired=False)

        # converted SAM keeps forward-reference SEQ (C->T applied in place)
        recs = _sam_records(csam)
        assert len(recs) == 1
        assert recs[0][9] == "ATGTTTGAAA"
        # FASTQ: forward read -> SEQ unchanged orientation, QUAL unchanged
        fq = _read_fastq(fq1)
        assert fq == [("@r1/1", "ATGTTTGAAA", "ABCDEFGHIJ")]
        assert stats["reads"] == 1

    def test_reverse_read_fastq_is_revcomp_and_qual_reversed(self, tmp_path):
        ref = "ACGTTCGAAA"
        eng = self._engine(tmp_path, ref, {1: 1.0, 5: 1.0})
        qual = "ABCDEFGHIJ"
        sam_in = os.path.join(str(tmp_path), "in.sam")
        _write_sam(sam_in, self.CONTIG, len(ref), [("r2", 16, 1, "10M", ref, qual)])
        fq1 = os.path.join(str(tmp_path), "r1.fq")
        csam = os.path.join(str(tmp_path), "c.sam")
        eng.convert_sam(sam_in, fq1, csam, fq2_out=None, paired=False)

        # converted SAM SEQ is in forward-reference space: reverse read converts G->A.
        recs = _sam_records(csam)
        assert recs[0][9] == "ACATTCAAAA"
        # FASTQ restores sequencing orientation: revcomp(SEQ) and reversed QUAL.
        fq = _read_fastq(fq1)
        assert fq == [("@r2/1", revcomp("ACATTCAAAA"), qual[::-1])]

    def test_paired_read2_goes_to_fq2(self, tmp_path):
        ref = "ACGTTCGAAA"
        eng = self._engine(tmp_path, ref, {1: 1.0, 5: 1.0})
        qual = "ABCDEFGHIJ"
        sam_in = os.path.join(str(tmp_path), "in.sam")
        # read1 forward (flag 0x40=64 -> read1, not reverse); read2 reverse+read2 (0x80|0x10 = 144)
        _write_sam(sam_in, self.CONTIG, len(ref), [
            ("p", 65, 1, "10M", ref, qual),    # 0x1 paired | 0x40 read1
            ("p", 145, 1, "10M", ref, qual),   # 0x1 paired | 0x80 read2 | 0x10 reverse
        ])
        fq1 = os.path.join(str(tmp_path), "r1.fq")
        fq2 = os.path.join(str(tmp_path), "r2.fq")
        csam = os.path.join(str(tmp_path), "c.sam")
        eng.convert_sam(sam_in, fq1, csam, fq2_out=fq2, paired=True)

        f1 = _read_fastq(fq1)
        f2 = _read_fastq(fq2)
        assert len(f1) == 1 and len(f2) == 1
        assert f1[0][0] == "@p/1"
        assert f1[0][1] == "ATGTTTGAAA"  # forward read1
        assert f2[0][0] == "@p/2"
        assert f2[0][1] == revcomp("ACATTCAAAA")  # reverse read2 revcomp'd

    def test_unmapped_and_star_seq_skipped(self, tmp_path):
        ref = "ACGTTCGAAA"
        eng = self._engine(tmp_path, ref, {1: 1.0, 5: 1.0})
        qual = "ABCDEFGHIJ"
        sam_in = os.path.join(str(tmp_path), "in.sam")
        _write_sam(sam_in, self.CONTIG, len(ref), [
            ("u", 4, 0, "*", "*", "*"),          # unmapped, * SEQ
            ("ok", 0, 1, "10M", ref, qual),      # mapped
        ])
        fq1 = os.path.join(str(tmp_path), "r1.fq")
        csam = os.path.join(str(tmp_path), "c.sam")
        stats = eng.convert_sam(sam_in, fq1, csam, fq2_out=None, paired=False)
        assert stats["reads"] == 1
        assert stats["reads_skipped"] >= 1
        fq = _read_fastq(fq1)
        assert len(fq) == 1 and fq[0][0] == "@ok/1"

    def test_sam_header_preserved(self, tmp_path):
        ref = "ACGTTCGAAA"
        eng = self._engine(tmp_path, ref, {1: 1.0, 5: 1.0})
        sam_in = os.path.join(str(tmp_path), "in.sam")
        _write_sam(sam_in, self.CONTIG, len(ref), [("r1", 0, 1, "10M", ref, "A" * 10)])
        csam = os.path.join(str(tmp_path), "c.sam")
        eng.convert_sam(sam_in, os.path.join(str(tmp_path), "r1.fq"), csam,
                        fq2_out=None, paired=False)
        with open(csam) as fh:
            head = [l for l in fh if l.startswith("@")]
        assert any(l.startswith("@HD") for l in head)
        assert any(l.startswith("@SQ") for l in head)

    def test_keep_unconverted_fastq(self, tmp_path):
        ref = "ACGTTCGAAA"
        eng = self._engine(tmp_path, ref, {1: 1.0, 5: 1.0})
        qual = "ABCDEFGHIJ"
        sam_in = os.path.join(str(tmp_path), "in.sam")
        _write_sam(sam_in, self.CONTIG, len(ref), [("r1", 0, 1, "10M", ref, qual)])
        fq1 = os.path.join(str(tmp_path), "r1.fq")
        csam = os.path.join(str(tmp_path), "c.sam")
        u1 = os.path.join(str(tmp_path), "u1.fq")
        eng.convert_sam(sam_in, fq1, csam, fq2_out=None, paired=False,
                        keep_unconverted_fastq=(u1, None))
        # converted has the C->T flips; unconverted is the raw ART sequence.
        assert _read_fastq(fq1)[0][1] == "ATGTTTGAAA"
        assert _read_fastq(u1)[0][1] == ref


# --------------------------------------------------------------------------------------
# Robustness: CIGAR parsing and bounds. These pin the CORRECT behavior; where the
# confirmed bug is still present they are marked xfail so they document the contract and
# flip to a pass once fixed.
# --------------------------------------------------------------------------------------
class TestCigarRobustness:
    def test_cigar_to_tuples_basic(self):
        assert cigar_to_tuples("10M") == [("M", 10)]
        assert cigar_to_tuples("2S3=1X") == [("S", 2), ("=", 3), ("X", 1)]
        assert cigar_to_tuples("*") == []
        assert cigar_to_tuples("") == []

    def test_cigar_to_tuples_no_length_does_not_crash(self):
        # A malformed CIGAR op without a length must not raise; it is rejected (-> [])
        # so a single bad SAM record cannot abort the whole pass. (fixed bug F3)
        assert cigar_to_tuples("M") == []
        assert cigar_to_tuples("10M5") == []   # trailing length, no op
        assert cigar_to_tuples("10Z") == []    # unknown op

    def test_iter_aligned_pairs_qi_bounded_against_seq_len(self, tmp_path):
        # Without seq_len the walk is unbounded (back-compat); with seq_len it stops
        # before any out-of-range read index, so a CIGAR query span > SEQ cannot crash.
        unbounded = list(iter_aligned_pairs(0, cigar_to_tuples("200M")))
        assert max(qi for qi, _ in unbounded) == 199
        bounded = list(iter_aligned_pairs(0, cigar_to_tuples("200M"), seq_len=40))
        assert max(qi for qi, _ in bounded) == 39

    def test_convert_seq_cigar_longer_than_seq_does_not_crash(self, tmp_path):
        ref = "C" * 200  # all ref-C so every aligned pair is eligible
        eng = _engine(tmp_path, ref, {})
        # 200M claims 200 query bases but SEQ is only 4 chars -> seq[qi] out of range
        eng._convert_seq("CCCC", 0, cigar_to_tuples("200M"), is_reverse=False,
                         stats=_empty_stats())


# --------------------------------------------------------------------------------------
# Validation conversion-aware caller: real C>T / G>A SNP signal must survive (fixed).
# The mask now gates on the MODIFIED ref base (only genuine, non-variant convertible
# C/G positions are masked); at a SNP site the modified base is the alt, so no
# subtraction happens and the real variant is recovered.
# --------------------------------------------------------------------------------------
class TestConversionAwareSnpCaller:
    def test_naive_caller_recovers_real_ct_snp(self):
        # Sanity: a genuine C>T SNP with strong support is trivially called by the naive
        # caller. (This is the baseline the aware caller should not fall below.)
        from methylsim.validate import _snp_report_pileup
        L = 3
        ref_orig = "ACA"  # original ref base at pos 1 is C
        ref_mod = "ATA"   # modified ref carries the alt (C>T) at pos 1
        snps = [{"local_pos": 1, "ref": "C", "alt": "T", "kind": "transition"}]
        cnt_fwd = np.zeros((L, 4), dtype=np.int32)
        cnt_rev = np.zeros((L, 4), dtype=np.int32)
        T = 3
        cnt_fwd[1, T] = 9
        cnt_rev[1, T] = 1
        rep = _snp_report_pileup(ref_orig, ref_mod, snps, cnt_fwd, cnt_rev, vaf_thr=0.2, min_depth=6)
        assert rep["naive"]["tp"] == 1
        assert rep["naive"]["recall"] == 1.0

    def test_aware_caller_recovers_real_ct_snp(self):
        from methylsim.validate import _snp_report_pileup
        L = 3
        ref_orig = "ACA"  # original ref base at pos 1 is C; truth SNP C->T
        ref_mod = "ATA"   # modified base is already T -> engine did NOT convert here
        snps = [{"local_pos": 1, "ref": "C", "alt": "T", "kind": "transition"}]
        cnt_fwd = np.zeros((L, 4), dtype=np.int32)
        cnt_rev = np.zeros((L, 4), dtype=np.int32)
        T = 3
        # The SNP allele T appears on BOTH strands (it is a real variant, not conversion).
        cnt_fwd[1, T] = 9
        cnt_rev[1, T] = 1
        rep = _snp_report_pileup(ref_orig, ref_mod, snps, cnt_fwd, cnt_rev, vaf_thr=0.2, min_depth=6)
        # Correct behavior: the real C>T SNP is recovered by the conversion-aware caller.
        assert rep["conversion_aware"]["tp"] == 1
        assert rep["conversion_aware"]["fn"] == 0

    def test_aware_caller_recovers_real_ga_snp(self):
        from methylsim.validate import _snp_report_pileup
        L = 3
        ref_orig = "AGA"  # original ref base at pos 1 is G; truth SNP G->A
        ref_mod = "AAA"   # modified base is already A -> no conversion at the SNP site
        snps = [{"local_pos": 1, "ref": "G", "alt": "A", "kind": "transition"}]
        cnt_fwd = np.zeros((L, 4), dtype=np.int32)
        cnt_rev = np.zeros((L, 4), dtype=np.int32)
        A = 0
        cnt_rev[1, A] = 9
        cnt_fwd[1, A] = 1
        rep = _snp_report_pileup(ref_orig, ref_mod, snps, cnt_fwd, cnt_rev, vaf_thr=0.2, min_depth=6)
        assert rep["conversion_aware"]["tp"] == 1
        assert rep["conversion_aware"]["fn"] == 0

    def test_aware_caller_suppresses_pure_conversion_signal(self):
        # Control: at a NON-variant ref-C in a convertible context, forward T's are
        # genuine conversion artifacts. The aware caller should NOT call a SNP there,
        # even though the naive caller does. This is the legitimate purpose of the mask.
        from methylsim.validate import _snp_report_pileup
        L = 3
        ref_orig = "ACA"  # pos 1 is a real C, NOT a SNP -> truth set empty
        ref_mod = "ACA"   # original == modified == C: a genuine convertible site
        snps = []  # no truth SNP at pos 1
        cnt_fwd = np.zeros((L, 4), dtype=np.int32)
        cnt_rev = np.zeros((L, 4), dtype=np.int32)
        T = 3
        # all T's are forward-strand conversion product (no reverse-strand T support)
        cnt_fwd[1, T] = 20
        rep = _snp_report_pileup(ref_orig, ref_mod, snps, cnt_fwd, cnt_rev, vaf_thr=0.2, min_depth=6)
        # naive caller is fooled into a false-positive C>T call
        assert rep["naive"]["fp"] >= 1
        # conversion-aware caller correctly suppresses it (no false positive)
        assert rep["conversion_aware"]["fp"] == 0


# --------------------------------------------------------------------------------------
# Config robustness around the protocol the engine uses (noncpg ownership / from_dict).
# --------------------------------------------------------------------------------------
class TestConfigForEngine:
    def test_protocol_noncpg_flows_to_engine(self, tmp_path):
        # The engine reads protocol.noncpg_level; confirm a configured value is honored.
        proto = make_protocol(dict(name="d", target_state="methylated",
                                   efficiency=1.0, residual=0.0, noncpg_level=0.42))
        eng = _engine(tmp_path, "AACATTTTTT", {}, protocol=proto)
        assert eng.noncpg_level == pytest.approx(0.42)

    def test_from_dict_accepts_methylation_model_instance(self):
        # from_dict must accept a MethylationModel instance (not only a dict) without
        # crashing on a membership test. (fixed config bug)
        rc = RunConfig.from_dict({
            "reference": "x", "region": "c", "outdir": "o",
            "methylation": MethylationModel(noncpg_level=0.02),
        })
        assert rc.methylation.noncpg_level == pytest.approx(0.02)
        assert rc.protocol.noncpg_level == pytest.approx(0.02)  # synced into the engine's owner

    def test_from_dict_protocol_noncpg_not_silently_overwritten(self):
        # The protocol is the authoritative owner the engine reads; an explicit protocol
        # value must win over a methylation-block value, never be silently dropped.
        rc = RunConfig.from_dict({
            "reference": "x", "region": "c", "outdir": "o",
            "protocol": dict(name="t", target_state="methylated", noncpg_level=0.02),
            "methylation": dict(noncpg_level=0.07),
        })
        assert rc.protocol.noncpg_level == pytest.approx(0.02)
        assert rc.methylation.noncpg_level == pytest.approx(0.02)
