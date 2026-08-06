"""Tests for methylsim.reference and methylsim.methylation.

Covers reference.build_modified_reference (SNP count/rate, ti/tv split, truth TSV/VCF
correctness, modified-FASTA alt alleles, local<->genomic coordinate mapping, region
parsing) and methylation.assign_methylation (CpG detection incl. overlapping/boundary,
bimodal sampling range, betas keyed by the top-strand C, and the Bismark .cov / bedGraph
file-profile loader incl. percent scaling).

These tests build their own tiny in-memory FASTAs with pysam so they never touch the
huge shipped genome and never hit the network. RNG is always a fixed
``numpy.random.default_rng(seed)`` for determinism.

Confirmed-but-unfixed bugs are pinned with ``pytest.mark.xfail(strict=True)`` so the
suite documents the *correct* behavior and will flip to a hard failure once the bug is
fixed (telling the maintainer to drop the xfail).
"""
from __future__ import annotations

import os

import numpy as np
import pysam
import pytest

import methylsim
from methylsim import RunConfig, MethylationModel, SnpModel
from methylsim.reference import (
    build_modified_reference,
    parse_region,
    _TRANSITION,
    _BASES,
)
from methylsim.methylation import (
    assign_methylation,
    find_cpg_positions,
    _load_profile,
)
from methylsim.utils import write_fasta


SEED = 20240607


# --------------------------------------------------------------------------------------
# Fixtures / helpers
# --------------------------------------------------------------------------------------
def _write_ref(path: str, name: str, seq: str) -> str:
    """Write a single-record FASTA and index it; return the FASTA path."""
    write_fasta(path, name, seq)
    pysam.faidx(path)
    return path


@pytest.fixture
def rng():
    return np.random.default_rng(SEED)


@pytest.fixture
def small_fasta(tmp_path):
    """A 300bp all-ACGT reference (no N, deterministic content)."""
    seq = "ACGTTGCA" * 37 + "ACGT"  # 300bp, plenty of every base, several CpGs
    assert len(seq) == 300
    fa = _write_ref(str(tmp_path / "ref.fa"), "chr1", seq)
    return fa, seq


def _make_run(fa, outdir, region="chr1", **snp_kw):
    snp_kw.setdefault("mode", "count")
    snp_kw.setdefault("count", 30)
    snp_kw.setdefault("ti_tv", 2.0)
    return RunConfig(
        reference=fa,
        region=region,
        outdir=str(outdir),
        seed=SEED,
        snp=SnpModel(**snp_kw),
    )


def _read_modified_seq(path: str) -> str:
    fa = pysam.FastaFile(path)
    try:
        return fa.fetch(fa.references[0]).upper()
    finally:
        fa.close()


# --------------------------------------------------------------------------------------
# region parsing
# --------------------------------------------------------------------------------------
class TestParseRegion:
    def _fasta(self, tmp_path, length=120):
        seq = ("ACGT" * ((length // 4) + 1))[:length]
        fa = _write_ref(str(tmp_path / "r.fa"), "chrX", seq)
        return pysam.FastaFile(fa), length

    def test_chrom_only_returns_full_sequence(self, tmp_path):
        f, L = self._fasta(tmp_path)
        try:
            chrom, start0, end0 = parse_region("chrX", f)
        finally:
            f.close()
        assert chrom == "chrX"
        assert (start0, end0) == (0, L)  # whole sequence, half-open 0-based

    def test_chrom_start_end_is_1based_inclusive(self, tmp_path):
        f, _ = self._fasta(tmp_path)
        try:
            # "chrX:5-20" -> 1-based inclusive [5,20] -> 0-based half-open [4,20)
            chrom, start0, end0 = parse_region("chrX:5-20", f)
        finally:
            f.close()
        assert (chrom, start0, end0) == ("chrX", 4, 20)
        assert end0 - start0 == 16  # 20 - 5 + 1 bases

    def test_commas_in_coordinates_are_stripped(self, tmp_path):
        f, _ = self._fasta(tmp_path)
        try:
            chrom, start0, end0 = parse_region("chrX:1-1,0,0", f)  # 100
        finally:
            f.close()
        assert (start0, end0) == (0, 100)

    def test_whitespace_is_tolerated(self, tmp_path):
        f, L = self._fasta(tmp_path)
        try:
            assert parse_region("  chrX  ", f) == ("chrX", 0, L)
        finally:
            f.close()

    def test_unknown_contig_raises(self, tmp_path):
        f, _ = self._fasta(tmp_path)
        try:
            with pytest.raises(ValueError, match="not in reference"):
                parse_region("nope", f)
        finally:
            f.close()

    def test_end_past_contig_length_out_of_bounds(self, tmp_path):
        f, L = self._fasta(tmp_path)
        try:
            with pytest.raises(ValueError, match="out of bounds"):
                parse_region(f"chrX:1-{L + 1}", f)
        finally:
            f.close()

    def test_start_below_one_out_of_bounds(self, tmp_path):
        f, _ = self._fasta(tmp_path)
        try:
            with pytest.raises(ValueError, match="out of bounds"):
                parse_region("chrX:0-10", f)
        finally:
            f.close()

    def test_end_before_start_out_of_bounds(self, tmp_path):
        f, _ = self._fasta(tmp_path)
        try:
            with pytest.raises(ValueError, match="out of bounds"):
                parse_region("chrX:20-5", f)
        finally:
            f.close()


# --------------------------------------------------------------------------------------
# build_modified_reference
# --------------------------------------------------------------------------------------
class TestBuildModifiedReferenceBasics:
    def test_count_mode_inserts_exact_count(self, small_fasta, tmp_path, rng):
        fa, seq = small_fasta
        run = _make_run(fa, tmp_path / "o", count=25)
        res = build_modified_reference(run, rng)
        assert len(res["snps"]) == 25
        assert res["snps"] == sorted(res["snps"], key=lambda s: s["local_pos"])
        # positions are unique
        positions = [s["local_pos"] for s in res["snps"]]
        assert len(set(positions)) == len(positions)

    def test_count_clamped_to_valid_base_count(self, tmp_path, rng):
        # All-N except a handful of ACGT bases; count exceeds available -> clamp.
        seq = "N" * 50 + "ACGTAC" + "N" * 44  # 6 valid bases out of 100
        fa = _write_ref(str(tmp_path / "rn.fa"), "c", seq)
        run = _make_run(fa, tmp_path / "o", count=1000, region="c")
        res = build_modified_reference(run, rng)
        assert len(res["snps"]) == 6  # cannot place more SNPs than valid bases

    def test_no_snps_placed_in_N_runs(self, tmp_path, rng):
        seq = "ACGT" * 10 + "N" * 40 + "ACGT" * 10  # N block in the middle
        fa = _write_ref(str(tmp_path / "rn.fa"), "c", seq)
        run = _make_run(fa, tmp_path / "o", count=80, region="c")
        res = build_modified_reference(run, rng)
        for s in res["snps"]:
            assert seq[s["local_pos"]] in "ACGT"  # never an N
            assert s["ref"] != "N"

    def test_rate_mode_count_in_binomial_ballpark(self, tmp_path, rng):
        seq = "ACGT" * 2500  # 10000 valid bases
        fa = _write_ref(str(tmp_path / "rr.fa"), "c", seq)
        run = _make_run(fa, tmp_path / "o", mode="rate", count=None, rate=0.05, region="c")
        res = build_modified_reference(run, rng)
        n = len(res["snps"])
        # Expected ~500; a generous window keeps the test deterministic-yet-robust.
        assert 380 < n < 620, n

    def test_alt_differs_from_ref_and_is_acgt(self, small_fasta, tmp_path, rng):
        fa, seq = small_fasta
        run = _make_run(fa, tmp_path / "o", count=40)
        res = build_modified_reference(run, rng)
        for s in res["snps"]:
            assert s["ref"] == seq[s["local_pos"]]
            assert s["alt"] in _BASES
            assert s["alt"] != s["ref"]

    def test_ti_tv_kind_consistency(self, small_fasta, tmp_path, rng):
        fa, seq = small_fasta
        run = _make_run(fa, tmp_path / "o", count=40)
        res = build_modified_reference(run, rng)
        for s in res["snps"]:
            is_transition = _TRANSITION[s["ref"]] == s["alt"]
            assert (s["kind"] == "ti") == is_transition, s
            if s["kind"] == "tv":
                # a transversion must NOT be the transition partner
                assert s["alt"] != _TRANSITION[s["ref"]]

    def test_ti_tv_split_matches_configured_ratio(self, tmp_path, rng):
        # Large valid sequence + many SNPs so the empirical ti/tv ratio is stable.
        seq = "ACGT" * 5000
        fa = _write_ref(str(tmp_path / "big.fa"), "c", seq)
        run = _make_run(fa, tmp_path / "o", count=3000, ti_tv=2.0, region="c")
        res = build_modified_reference(run, rng)
        ti = sum(1 for s in res["snps"] if s["kind"] == "ti")
        tv = sum(1 for s in res["snps"] if s["kind"] == "tv")
        # Configured ratio 2.0 -> P(ti) = 2/3. Empirical ratio should be near 2.0.
        ratio = ti / tv
        assert 1.7 < ratio < 2.35, (ti, tv, ratio)

    def test_modified_fasta_carries_alt_alleles(self, small_fasta, tmp_path, rng):
        fa, seq = small_fasta
        run = _make_run(fa, tmp_path / "o", count=40)
        res = build_modified_reference(run, rng)
        modseq = _read_modified_seq(res["paths"]["modified_ref"])
        assert len(modseq) == len(seq)
        snp_pos = {s["local_pos"]: s for s in res["snps"]}
        for i, (orig, mod) in enumerate(zip(seq, modseq)):
            if i in snp_pos:
                assert mod == snp_pos[i]["alt"], i
                assert orig == snp_pos[i]["ref"], i
            else:
                assert mod == orig, i  # non-SNP positions unchanged

    def test_returned_seq_matches_written_fasta(self, small_fasta, tmp_path, rng):
        fa, _ = small_fasta
        run = _make_run(fa, tmp_path / "o", count=20)
        res = build_modified_reference(run, rng)
        assert res["seq"] == _read_modified_seq(res["paths"]["modified_ref"])

    def test_no_coordinate_shift_substitutions_only(self, small_fasta, tmp_path, rng):
        # SNPs are substitutions -> modified and original lengths are identical.
        fa, seq = small_fasta
        run = _make_run(fa, tmp_path / "o", count=30)
        res = build_modified_reference(run, rng)
        assert res["length"] == len(seq)
        assert len(_read_modified_seq(res["paths"]["modified_ref"])) == len(seq)


class TestBuildModifiedReferenceCoordinates:
    def test_contig_naming_and_offsets_whole_contig(self, small_fasta, tmp_path, rng):
        fa, seq = small_fasta
        run = _make_run(fa, tmp_path / "o", region="chr1", count=10)
        res = build_modified_reference(run, rng)
        assert res["chrom"] == "chr1"
        assert res["start0"] == 0
        assert res["end0"] == len(seq)
        assert res["contig"] == f"chr1_1_{len(seq)}"  # <chrom>_<start1>_<end>

    def test_local_to_genomic_mapping_whole_contig(self, small_fasta, tmp_path, rng):
        fa, _ = small_fasta
        run = _make_run(fa, tmp_path / "o", region="chr1", count=20)
        res = build_modified_reference(run, rng)
        for s in res["snps"]:
            assert s["genomic_pos"] == res["start0"] + s["local_pos"] + 1

    def test_local_to_genomic_mapping_with_offset_region(self, tmp_path, rng):
        # A sub-region: start0 should be (1-based start) - 1, and genomic coords shift.
        seq = "ACGT" * 100  # 400bp
        fa = _write_ref(str(tmp_path / "r.fa"), "chr1", seq)
        run = _make_run(fa, tmp_path / "o", region="chr1:51-150", count=15)
        res = build_modified_reference(run, rng)
        assert res["start0"] == 50          # 51 (1-based) - 1
        assert res["end0"] == 150
        assert res["length"] == 100
        assert res["contig"] == "chr1_51_150"
        for s in res["snps"]:
            # local position is within the region, genomic = start0 + local + 1
            assert 0 <= s["local_pos"] < 100
            assert s["genomic_pos"] == 50 + s["local_pos"] + 1
            # round-trip: genomic - 1 back to absolute 0-based, minus start0 -> local
            assert (s["genomic_pos"] - 1) - res["start0"] == s["local_pos"]
            # ref base equals the original genome base at that absolute coordinate
            assert s["ref"] == seq[res["start0"] + s["local_pos"]]


class TestTruthFiles:
    def _build(self, small_fasta, tmp_path, rng, count=30):
        fa, seq = small_fasta
        run = _make_run(fa, tmp_path / "o", count=count)
        res = build_modified_reference(run, rng)
        return res, seq

    def test_tsv_header_and_rows(self, small_fasta, tmp_path, rng):
        res, _ = self._build(small_fasta, tmp_path, rng)
        with open(res["paths"]["truth_snps_tsv"]) as fh:
            lines = fh.read().splitlines()
        assert lines[0].split("\t") == [
            "contig", "local_pos0", "genomic_chrom", "genomic_pos1", "ref", "alt", "kind"
        ]
        assert len(lines) - 1 == len(res["snps"])  # one row per SNP, no extras
        by_local = {s["local_pos"]: s for s in res["snps"]}
        for line in lines[1:]:
            f = line.split("\t")
            assert len(f) == 7
            contig, lp, gchrom, gp, ref, alt, kind = f
            s = by_local[int(lp)]
            assert contig == res["contig"]
            assert gchrom == res["chrom"]
            assert int(gp) == s["genomic_pos"]
            assert ref == s["ref"]
            assert alt == s["alt"]
            assert kind == s["kind"]

    def test_vcf_header_and_records(self, small_fasta, tmp_path, rng):
        res, _ = self._build(small_fasta, tmp_path, rng)
        with open(res["paths"]["truth_snps_vcf"]) as fh:
            lines = fh.read().splitlines()
        assert lines[0] == "##fileformat=VCFv4.2"
        header_idx = next(i for i, l in enumerate(lines) if l.startswith("#CHROM"))
        assert lines[header_idx].split("\t") == [
            "#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO"
        ]
        records = lines[header_idx + 1:]
        assert len(records) == len(res["snps"])
        by_gp = {s["genomic_pos"]: s for s in res["snps"]}
        for rec in records:
            f = rec.split("\t")
            assert len(f) == 8
            chrom, pos, vid, ref, alt, qual, filt, info = f
            s = by_gp[int(pos)]
            assert chrom == res["chrom"]   # VCF uses the genomic chrom, not the local contig
            assert vid == "."
            assert ref == s["ref"]
            assert alt == s["alt"]
            assert filt == "PASS"
            # INFO carries KIND and the 0-based local position
            assert f"KIND={s['kind']}" in info
            assert f"LP={s['local_pos']}" in info

    def test_vcf_pos_is_1based_and_matches_tsv(self, small_fasta, tmp_path, rng):
        res, _ = self._build(small_fasta, tmp_path, rng)
        # The TSV genomic_pos1 column and the VCF POS column must agree.
        with open(res["paths"]["truth_snps_tsv"]) as fh:
            next(fh)
            tsv_pos = sorted(int(l.split("\t")[3]) for l in fh if l.strip())
        with open(res["paths"]["truth_snps_vcf"]) as fh:
            vcf_pos = sorted(
                int(l.split("\t")[1]) for l in fh if l and not l.startswith("#")
            )
        assert tsv_pos == vcf_pos
        # All 1-based, so strictly positive.
        assert all(p >= 1 for p in vcf_pos)


# --------------------------------------------------------------------------------------
# CpG detection
# --------------------------------------------------------------------------------------
class TestFindCpgPositions:
    def test_simple(self):
        assert list(find_cpg_positions("ACGT")) == [1]

    def test_no_cpg(self):
        assert list(find_cpg_positions("AAATTT")) == []
        assert find_cpg_positions("").size == 0

    def test_overlapping_cgcg(self):
        # CGCG contains CpGs at index 0 and 2 (overlapping search).
        assert list(find_cpg_positions("CGCG")) == [0, 2]

    def test_repeated_overlap(self):
        assert list(find_cpg_positions("CGCGCG")) == [0, 2, 4]

    def test_returns_c_position_not_g(self):
        seq = "AACGTT"
        pos = find_cpg_positions(seq)
        assert list(pos) == [2]
        assert seq[pos[0]] == "C" and seq[pos[0] + 1] == "G"

    def test_trailing_c_at_boundary_is_not_a_cpg(self):
        # A C at the last position has no following G -> not a CpG, no IndexError.
        assert list(find_cpg_positions("AAAAC")) == []

    def test_leading_g_is_not_a_cpg(self):
        # A leading G (no preceding C) must not be reported.
        assert list(find_cpg_positions("GATTACA")) == []

    def test_cg_spanning_only_when_adjacent(self):
        # C and G separated by another base is not a CpG.
        assert list(find_cpg_positions("CAG")) == []
        assert list(find_cpg_positions("CG")) == [0]


# --------------------------------------------------------------------------------------
# assign_methylation
# --------------------------------------------------------------------------------------
def _assign(seq, model, rng, tmp_path, chrom="chr1", start0=0):
    contig = f"{chrom}_{start0 + 1}_{start0 + len(seq)}"
    return assign_methylation(
        seq, model, rng, chrom, start0, contig, str(tmp_path / "m")
    )


class TestAssignMethylationBimodal:
    def test_betas_keyed_by_top_strand_c(self, tmp_path, rng):
        seq = "AA" + "CG" + "TT" + "CG" + "AA"  # CpGs at local 2 and 6
        res = _assign(seq, MethylationModel(mode="bimodal"), rng, tmp_path)
        assert set(res["betas"].keys()) == {2, 6}
        for c in res["betas"]:
            assert seq[c] == "C" and seq[c + 1] == "G"  # the key is the top-strand C
        assert res["n_cpg"] == 2

    def test_betas_in_unit_interval(self, tmp_path, rng):
        seq = ("CG" + "A" * 8) * 50  # 50 CpGs
        res = _assign(seq, MethylationModel(mode="bimodal"), rng, tmp_path)
        assert len(res["betas"]) == 50
        for b in res["betas"].values():
            assert 0.0 <= b <= 1.0

    def test_bimodal_is_actually_bimodal(self, tmp_path, rng):
        # With w_high=0.75 and the default Beta peaks, most mass sits near 0 or 1.
        seq = ("CG" + "A" * 4) * 400  # 400 CpGs
        res = _assign(seq, MethylationModel(mode="bimodal", w_high=0.75), rng, tmp_path)
        vals = np.array(list(res["betas"].values()))
        near_extremes = np.mean((vals < 0.2) | (vals > 0.8))
        assert near_extremes > 0.7, near_extremes  # clearly bimodal, little middle mass
        # And the high component dominates (~75% of CpGs near 1).
        frac_high = np.mean(vals > 0.8)
        assert 0.6 < frac_high < 0.9, frac_high

    def test_overlapping_cgcg_each_get_a_beta(self, tmp_path, rng):
        seq = "AA" + "CGCG" + "AA"  # CpGs at local 2 and 4
        res = _assign(seq, MethylationModel(mode="bimodal"), rng, tmp_path)
        assert set(res["betas"].keys()) == {2, 4}

    def test_boundary_cpg_at_sequence_start(self, tmp_path, rng):
        seq = "CG" + "A" * 10  # CpG at the very first position
        res = _assign(seq, MethylationModel(mode="bimodal"), rng, tmp_path)
        assert set(res["betas"].keys()) == {0}

    def test_no_cpg_yields_empty_betas(self, tmp_path, rng):
        seq = "AATTAATT"
        res = _assign(seq, MethylationModel(mode="bimodal"), rng, tmp_path)
        assert res["betas"] == {}
        assert res["n_cpg"] == 0

    def test_deterministic_with_fixed_seed(self, tmp_path):
        seq = ("CG" + "A" * 6) * 30
        m = MethylationModel(mode="bimodal")
        a = _assign(seq, m, np.random.default_rng(SEED), tmp_path / "a")
        b = _assign(seq, m, np.random.default_rng(SEED), tmp_path / "b")
        assert a["betas"] == b["betas"]


class TestAssignMethylationFiles:
    def test_tsv_output_matches_betas(self, tmp_path, rng):
        seq = "AA" + "CG" + "TTT" + "CG" + "A"  # CpGs at 2 and 7
        start0 = 100
        res = _assign(seq, MethylationModel(mode="bimodal"), rng, tmp_path, start0=start0)
        with open(res["paths"]["methylation_tsv"]) as fh:
            lines = fh.read().splitlines()
        assert lines[0].split("\t") == [
            "contig", "local_c_pos0", "genomic_chrom", "genomic_c_pos1", "beta", "context"
        ]
        rows = lines[1:]
        assert len(rows) == len(res["betas"])
        for row in rows:
            f = row.split("\t")
            assert len(f) == 6
            local = int(f[1])
            assert local in res["betas"]
            # genomic 1-based C position
            assert int(f[3]) == start0 + local + 1
            assert abs(float(f[4]) - res["betas"][local]) < 1e-4
            assert f[5] == "CpG"

    def test_bedgraph_uses_0based_c_position(self, tmp_path, rng):
        seq = "AA" + "CG" + "TT" + "CG"  # CpGs at local 2 and 6
        start0 = 1000
        res = _assign(seq, MethylationModel(mode="bimodal"), rng, tmp_path, start0=start0)
        with open(res["paths"]["methylation_bedgraph"]) as fh:
            lines = fh.read().splitlines()
        assert lines[0].startswith("track type=bedGraph")
        for line in lines[1:]:
            chrom, s, e, val = line.split("\t")
            s, e = int(s), int(e)
            assert e == s + 1                  # single-base interval
            local = s - start0                 # bedGraph start is 0-based genomic C
            assert local in res["betas"]
            assert abs(float(val) - res["betas"][local]) < 1e-4


class TestLoadProfile:
    def test_bismark_cov_fraction(self, tmp_path):
        # Bismark coverage: chrom start1 end1 meth% n_meth n_unmeth (position is 1-based C).
        p = tmp_path / "x.cov"
        p.write_text("chr1\t17\t17\t80\t8\t2\nchr1\t21\t21\t12.5\t1\t7\n")
        prof = _load_profile(str(p))
        assert prof == {17: 0.80, 21: 0.125}  # percent (>1) divided by 100

    def test_bismark_cov_column4_is_percent(self, tmp_path):
        # Bismark .cov column 4 is a PERCENTAGE by spec, so it is always /100. A row with
        # 5 meth / 5 unmeth is 50% methylated and Bismark writes it as `50` -> beta 0.5.
        # (A literal `0.5` in column 4 means 0.5% methylation -> beta 0.005, NOT 0.5;
        # the old magnitude heuristic mis-read low percentages as fractions.)
        p = tmp_path / "frac.cov"
        p.write_text("chr1\t9\t9\t50\t5\t5\n")
        assert _load_profile(str(p)) == {9: 0.5}
        p2 = tmp_path / "low.cov"
        p2.write_text("chr1\t9\t9\t0.5\t1\t199\n")  # 0.5% methylated
        assert _load_profile(str(p2)) == {9: 0.005}

    def test_cytosine_report_is_strand_aware(self, tmp_path):
        # Bismark cytosine report: chrom pos strand n_meth n_unmeth context tri.
        # '+' row keys the top-strand C at pos; '-' row keys it at pos-1 so both strands
        # of a CpG fold onto the same top-strand C key.
        p = tmp_path / "rep.txt"
        p.write_text(
            "chr1\t100\t+\t9\t1\tCG\tCGT\n"   # top-strand C at 100 -> 9/10 = 0.9
            "chr1\t201\t-\t1\t3\tCG\tCGA\n"   # bottom-strand C at 201 -> key 200 -> 0.25
            "chr1\t300\t+\t0\t0\tCG\tCGG\n"   # zero coverage -> skipped
        )
        assert _load_profile(str(p)) == {100: 0.9, 200: 0.25}

    def test_contig_filter_excludes_other_chromosomes(self, tmp_path):
        # A genome-wide profile must not leak another chromosome's position into the
        # region: position 1,000,000 exists on both chr1 and chr19.
        p = tmp_path / "genome.cov"
        p.write_text(
            "chr1\t1000000\t1000000\t90\t9\t1\n"
            "chr19\t1000000\t1000000\t10\t1\t9\n"
        )
        assert _load_profile(str(p), chrom="chr19") == {1000000: 0.10}
        assert _load_profile(str(p), chrom="chr1") == {1000000: 0.90}

    def test_skips_non_numeric_and_header_rows(self, tmp_path):
        # NA values, a column-header row, and float positions are skipped, not fatal.
        p = tmp_path / "messy.cov"
        p.write_text(
            "chrom\tstart\tend\tpct\tnm\tnu\n"   # header row -> int('start') fails -> skip
            "chr1\t10\t10\tNA\t0\t0\n"            # NA value -> float('NA') fails -> skip
            "chr1\t11\t11\t80\t8\t2\n"            # good row
        )
        assert _load_profile(str(p)) == {11: 0.80}

    def test_percent_clamped_to_one(self, tmp_path):
        p = tmp_path / "y.cov"
        p.write_text("chr1\t5\t5\t150\t9\t0\n")  # 150% -> 1.5 -> clamp to 1.0
        assert _load_profile(str(p)) == {5: 1.0}

    def test_bedgraph_start_is_0based(self, tmp_path):
        # bedGraph: chrom start0 end1 value; the C is at start0+1 (1-based key).
        p = tmp_path / "x.bedGraph"
        p.write_text(
            'track type=bedGraph name="t"\n'
            "chr1\t16\t17\t0.95\n"
            "chr1\t20\t21\t0.10\n"
        )
        assert _load_profile(str(p)) == {17: 0.95, 21: 0.10}

    def test_bedgraph_percent_values_rescaled(self, tmp_path):
        p = tmp_path / "pct.bedGraph"
        p.write_text("chr1\t16\t17\t95\n")  # 95 (>1) -> 0.95
        assert _load_profile(str(p)) == {17: 0.95}

    def test_comment_track_browser_and_blank_lines_skipped(self, tmp_path):
        p = tmp_path / "c.bedGraph"
        p.write_text(
            "# a comment\n"
            "browser position chr1\n"
            'track type=bedGraph\n'
            "\n"
            "chr1\t16\t17\t0.40\n"
        )
        assert _load_profile(str(p)) == {17: 0.40}

    def test_file_mode_overrides_bimodal_for_covered_cpgs(self, tmp_path):
        # Build a ref with two CpGs; cover only the first via a profile.
        seq = "CG" + "A" * 20 + "CG"  # CpGs at local 0 and 22
        start0 = 10
        # local 0 -> genomic 1-based start0+0+1 = 11
        prof = tmp_path / "prof.cov"
        prof.write_text("chr1\t11\t11\t90\t9\t1\n")
        model = MethylationModel(mode="file", profile_path=str(prof))
        res = assign_methylation(
            seq, model, np.random.default_rng(SEED), "chr1", start0,
            f"chr1_{start0 + 1}_{start0 + len(seq)}", str(tmp_path / "o"),
        )
        assert res["betas"][0] == pytest.approx(0.90)   # came from the profile
        # The uncovered CpG keeps a valid bimodal fallback draw.
        assert 0 <= res["betas"][22] <= 1.0
        # Determinism: the fallback draw is reproducible.
        res2 = assign_methylation(
            seq, model, np.random.default_rng(SEED), "chr1", start0,
            f"chr1_{start0 + 1}_{start0 + len(seq)}", str(tmp_path / "o2"),
        )
        assert res2["betas"][22] == res["betas"][22]


# --------------------------------------------------------------------------------------
# Pinned confirmed bugs that surface while constructing configs for these stages.
# These are documented as xfail(strict=True): the assertion encodes the CORRECT behavior,
# so the test will fail loudly (telling the maintainer to remove the xfail) once fixed.
# --------------------------------------------------------------------------------------
def test_from_dict_accepts_methylation_model_instance():
    rc = RunConfig.from_dict(
        {
            "reference": "r",
            "region": "chr1",
            "outdir": "o",
            "methylation": MethylationModel(noncpg_level=0.02),
        }
    )
    assert rc.methylation.noncpg_level == 0.02


def test_protocol_noncpg_level_not_silently_overwritten():
    rc = RunConfig.from_dict(
        {
            "reference": "r",
            "region": "chr1",
            "outdir": "o",
            "protocol": {"base": "taps", "noncpg_level": 0.02},
            "methylation": {"noncpg_level": 0.07},
        }
    )
    # The protocol explicitly asked for 0.02; it must not be clobbered to 0.07.
    assert rc.protocol.noncpg_level == 0.02


# --------------------------------------------------------------------------------------
# A small integration check: reference + methylation coordinates agree on the same seq.
# --------------------------------------------------------------------------------------
def test_reference_and_methylation_share_local_coordinates(tmp_path):
    """CpG betas are keyed to the *modified* reference the reads are simulated from."""
    seq = "ACGT" * 50 + "CGCG" + "ACGT" * 50  # 404bp with a known CGCG cluster
    fa = _write_ref(str(tmp_path / "r.fa"), "chr1", seq)
    run = RunConfig(
        reference=fa, region="chr1", outdir=str(tmp_path / "o"), seed=SEED,
        snp=SnpModel(mode="count", count=0),  # no SNPs -> modified == original
    )
    res = build_modified_reference(run, np.random.default_rng(SEED))
    assert res["seq"] == seq  # count=0 leaves the sequence untouched
    mres = assign_methylation(
        res["seq"], MethylationModel(mode="bimodal"), np.random.default_rng(SEED),
        res["chrom"], res["start0"], res["contig"], str(tmp_path / "o"),
    )
    # Every beta key is genuinely a top-strand C of a CG in the modified reference.
    for c in mres["betas"]:
        assert res["seq"][c] == "C" and res["seq"][c + 1] == "G"
    # The CGCG cluster (local 200,202) is present and both CpGs are keyed.
    assert 200 in mres["betas"] and 202 in mres["betas"]
