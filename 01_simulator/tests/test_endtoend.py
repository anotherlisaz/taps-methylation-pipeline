"""End-to-end test for methylsim.

Runs the real pipeline + validator via ``python -m methylsim all`` on a small mouse
chr19 window (NC_000085.7:10000000-10050000) at low coverage, then asserts the
methylation-fidelity and SNP-recovery contract from SPEC.md (stage 4).

The end-to-end test SKIPS gracefully when either the ART binary or the GRCm39 genome
FASTA is absent, so the file is safe to run in a checkout without the heavy data.

Two ``xfail`` tests pin confirmed-but-unfixed bugs in the conversion-aware variant
caller (validate.py): it subtracts the converting-strand allele at *genuine* C>T / G>A
SNPs, where no conversion actually occurred (the modified-reference base is already the
alt), erasing real variant signal and inflating false negatives. Those tests assert the
*correct* behaviour and are expected to fail until the validator is fixed.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

import methylsim
from methylsim.config import make_protocol


# --------------------------------------------------------------------------------------
# Environment discovery (repo root, ART binary, genome FASTA) + graceful skip
# --------------------------------------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(methylsim.__file__)))
ART_BIN = os.path.join(REPO_ROOT, "envs", "methylsim", "bin", "art_illumina")
GENOME_FASTA = os.path.join(
    REPO_ROOT,
    "ncbi_dataset", "data", "GCF_000001635.27",
    "GCF_000001635.27_GRCm39_genomic.fna",
)

REGION = "NC_000085.7:10000000-10050000"
COVERAGE = 8
SEED = 2024  # fixed seed -> bit-reproducible converted reads (SPEC reproducibility note)

_missing = []
if not (os.path.exists(ART_BIN) and os.access(ART_BIN, os.X_OK)):
    _missing.append(f"ART binary ({ART_BIN})")
if not os.path.exists(GENOME_FASTA):
    _missing.append(f"genome FASTA ({GENOME_FASTA})")

requires_e2e = pytest.mark.skipif(
    bool(_missing),
    reason="end-to-end requirements absent: " + ", ".join(_missing),
)


def _write_config(path: str, outdir: str) -> None:
    """A taps RunConfig (absolute paths -> the run dir is validatable from any cwd)."""
    cfg = {
        "reference": GENOME_FASTA,
        "region": REGION,
        "outdir": outdir,
        "seed": SEED,
        "protocol": {
            "base": "taps",          # methylated C -> T (TAPS polarity)
            "efficiency": 0.995,
            "residual": 0.004,
            "noncpg_level": 0.005,
        },
        "methylation": {
            "mode": "bimodal",
            "w_high": 0.75,
            "a_hi": 8.0, "b_hi": 0.5,
            "a_lo": 0.5, "b_lo": 8.0,
            "noncpg_level": 0.005,
        },
        "snp": {"mode": "count", "count": 4000, "ti_tv": 2.1},
        "sim": {
            "simulator": "art",
            "art_bin": ART_BIN,
            "profile": "HS25",
            "read_len": 150,
            "coverage": COVERAGE,
            "paired": True,
            "frag_mean": 350,
            "frag_sd": 50,
        },
    }
    with open(path, "w") as fh:
        json.dump(cfg, fh, indent=2)


@pytest.fixture(scope="module")
def e2e_run(tmp_path_factory):
    """Run ``python -m methylsim all`` once for the whole module (it takes ~1s)."""
    if _missing:
        pytest.skip("end-to-end requirements absent: " + ", ".join(_missing))

    base = tmp_path_factory.mktemp("methylsim_e2e")
    outdir = os.path.join(str(base), "run")
    cfg_path = os.path.join(str(base), "config.json")
    _write_config(cfg_path, outdir)

    # Run from REPO_ROOT so ``-m methylsim`` resolves; use this interpreter so the
    # subprocess sees the same numpy/pysam.
    proc = subprocess.run(
        [sys.executable, "-m", "methylsim", "all", "--config", cfg_path],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        pytest.fail(
            "`methylsim all` failed (rc=%d)\nSTDOUT:\n%s\nSTDERR:\n%s"
            % (proc.returncode, proc.stdout[-2000:], proc.stderr[-2000:])
        )

    truth_path = os.path.join(outdir, "truth.json")
    report_path = os.path.join(outdir, "validation_report.json")
    with open(truth_path) as fh:
        truth = json.load(fh)
    with open(report_path) as fh:
        report = json.load(fh)

    return {
        "outdir": outdir,
        "truth": truth,
        "report": report,
        "truth_path": truth_path,
        "report_path": report_path,
    }


# --------------------------------------------------------------------------------------
# Required artifact + metric assertions
# --------------------------------------------------------------------------------------
@requires_e2e
def test_artifacts_exist(e2e_run):
    outdir = e2e_run["outdir"]
    for name in ("truth.json", "converted.sam", "validation_report.json"):
        path = os.path.join(outdir, name)
        assert os.path.exists(path), f"missing pipeline artifact: {name}"
        assert os.path.getsize(path) > 0, f"empty pipeline artifact: {name}"


@requires_e2e
def test_truth_manifest_shape(e2e_run):
    """The manifest records the contig, region and the configured TAPS polarity."""
    truth = e2e_run["truth"]
    assert truth["reference"]["chrom"] == "NC_000085.7"
    # region is 50 kbp -> length 50_000 (+0/1 depending on inclusivity); pin order of mag
    assert 40_000 <= truth["reference"]["length"] <= 60_000
    proto = truth["config"]["protocol"]
    assert proto["name"] == "taps"
    assert proto["target_state"] == "methylated"  # TAPS: methylated C -> T
    # conversion actually happened and was tallied
    assert truth["conversion"]["reads"] > 0
    assert truth["conversion"]["converted_cpg"] > 0


@requires_e2e
def test_methylation_pearson_convfrac_vs_beta(e2e_run):
    """Observed per-CpG conversion fraction should track the truth beta tightly."""
    mf = e2e_run["report"]["methylation_fidelity"]
    pearson = mf["pearson_convfrac_vs_beta"]
    assert pearson is not None
    assert pearson > 0.9, f"Pearson(convfrac, beta)={pearson} not > 0.9"


@requires_e2e
def test_methylation_fitted_residual_in_range(e2e_run):
    """The regression-fitted residual (conv_frac intercept at beta=0) is small."""
    mf = e2e_run["report"]["methylation_fidelity"]
    resid_fit = mf["realized_residual_fit"]
    assert resid_fit is not None
    assert 0.0 <= resid_fit <= 0.02, f"fitted residual {resid_fit} not in [0, 0.02]"


@requires_e2e
def test_methylation_fitted_efficiency_near_configured(e2e_run):
    """Fitted efficiency (conv_frac at beta=1) should sit near the configured 0.995."""
    mf = e2e_run["report"]["methylation_fidelity"]
    eff_fit = mf["realized_efficiency_fit"]
    proto = make_protocol("taps")
    assert eff_fit is not None
    assert abs(eff_fit - proto.efficiency) < 0.05, (
        f"fitted efficiency {eff_fit} far from configured {proto.efficiency}"
    )


@requires_e2e
def test_snp_naive_precision_below_conversion_aware(e2e_run):
    """A methylation-naive caller is fooled by conversion products; the conversion-aware
    caller must have strictly higher precision (the whole point of the benchmark)."""
    sr = e2e_run["report"]["snp_recovery"]
    naive_prec = sr["naive"]["precision"]
    aware_prec = sr["conversion_aware"]["precision"]
    assert naive_prec is not None and aware_prec is not None
    assert naive_prec < aware_prec, (
        f"naive precision {naive_prec} should be < conversion-aware {aware_prec}"
    )


@requires_e2e
def test_snp_conversion_aware_precision_high(e2e_run):
    sr = e2e_run["report"]["snp_recovery"]
    aware_prec = sr["conversion_aware"]["precision"]
    assert aware_prec is not None
    assert aware_prec > 0.9, f"conversion-aware precision {aware_prec} not > 0.9"


# --------------------------------------------------------------------------------------
# Confirmed-bug pins (xfail until validate.py is fixed)
# --------------------------------------------------------------------------------------
def _count_conversion_product_snps(outdir: str) -> tuple[int, int]:
    """Count truth C>T and G>A SNPs (the alleles a TAPS conversion also produces)."""
    ct = ga = 0
    with open(os.path.join(outdir, "truth_snps.tsv")) as fh:
        next(fh, None)
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) < 6:
                continue
            ref, alt = f[4], f[5]
            if ref == "C" and alt == "T":
                ct += 1
            elif ref == "G" and alt == "A":
                ga += 1
    return ct, ga


@requires_e2e
def test_conversion_product_snps_are_present(e2e_run):
    """Sanity: the region really does contain genuine C>T / G>A SNPs, which is the
    precondition for the conversion-aware caller's confirmed bug to bite."""
    ct, ga = _count_conversion_product_snps(e2e_run["outdir"])
    assert ct > 0 and ga > 0, (
        f"expected genuine C>T and G>A truth SNPs; got C>T={ct}, G>A={ga}"
    )


@requires_e2e
def test_conversion_aware_recall_not_below_naive(e2e_run):
    """Correct behaviour: masking conversion artifacts should not destroy recall of
    genuine variants. A fixed validator keeps real C>T/G>A SNPs callable, so the
    conversion-aware recall should be at least comparable to naive recall."""
    sr = e2e_run["report"]["snp_recovery"]
    naive_recall = sr["naive"]["recall"]
    aware_recall = sr["conversion_aware"]["recall"]
    assert naive_recall is not None and aware_recall is not None
    # A correct strand-aware mask must not lose more than a hair of recall vs naive.
    assert aware_recall >= naive_recall - 0.02, (
        f"conversion-aware recall {aware_recall} collapses below naive {naive_recall} "
        "because real C>T/G>A variant signal is being subtracted away"
    )


@requires_e2e
def test_conversion_aware_fn_not_worse_than_naive(e2e_run):
    """Correct behaviour: the conversion-aware caller should not have MORE missed truth
    variants (false negatives) than the naive caller. The bug makes aware FN > naive FN
    purely from the depth subtraction at real C>T / G>A SNPs."""
    sr = e2e_run["report"]["snp_recovery"]
    naive_fn = sr["naive"]["fn"]
    aware_fn = sr["conversion_aware"]["fn"]
    assert aware_fn <= naive_fn, (
        f"conversion-aware FN {aware_fn} exceeds naive FN {naive_fn}: the validator is "
        "subtracting genuine variant signal at C>T / G>A SNP sites"
    )


# --------------------------------------------------------------------------------------
# Lightweight, data-free reproducibility / contract checks (run even without ART/genome)
# --------------------------------------------------------------------------------------
def test_prob_convert_polarity_taps_vs_wgbs():
    """TAPS (methylated target) and WGBS (unmethylated target) have opposite polarity:
    a methylated C is converted with high prob under TAPS, low prob under WGBS."""
    taps = make_protocol("taps")
    wgbs = make_protocol("wgbs")
    # fully methylated cytosine
    assert taps.prob_convert(1.0) == pytest.approx(taps.efficiency)
    assert wgbs.prob_convert(1.0) == pytest.approx(wgbs.residual)
    # fully unmethylated cytosine
    assert taps.prob_convert(0.0) == pytest.approx(taps.residual)
    assert wgbs.prob_convert(0.0) == pytest.approx(wgbs.efficiency)
    # TAPS converts a methylated C far more readily than WGBS does
    assert taps.prob_convert(1.0) > wgbs.prob_convert(1.0)


def test_conversion_engine_is_deterministic_under_fixed_rng(tmp_path):
    """The conversion sub-stream is reproducible: the same fixed default_rng(seed)
    applied to the same SAM yields bit-identical converted output (SPEC reproducibility).
    Uses a tiny hand-built reference + SAM so it needs neither ART nor the genome."""
    import pysam
    from methylsim.conversion import ConversionEngine
    from methylsim.utils import write_fasta

    # A reference with a CpG at the C (pos 4) and a few other Cs; symmetric G for reverse.
    refseq = "AAAACGCCCGTTTTAAAACGGG"
    ref_fa = str(tmp_path / "ref.fa")
    write_fasta(ref_fa, "tinyctg", refseq)
    pysam.faidx(ref_fa)

    # CpG C positions (top-strand C of every CG): find them.
    betas = {i: 1.0 for i in range(len(refseq)) if refseq[i:i + 2] == "CG"}

    # forward + reverse aligned reads spanning the reference, no clips, full match.
    sam = str(tmp_path / "in.sam")
    with open(sam, "w") as fh:
        fh.write("@HD\tVN:1.6\tSO:unsorted\n")
        fh.write(f"@SQ\tSN:tinyctg\tLN:{len(refseq)}\n")
        qual = "I" * len(refseq)
        cig = f"{len(refseq)}M"
        # forward read (FLAG 0): converts ref-C -> T
        fh.write(f"r1\t0\ttinyctg\t1\t60\t{cig}\t*\t0\t0\t{refseq}\t{qual}\n")
        # reverse read (FLAG 16): SEQ is forward-ref, converts ref-G -> A
        fh.write(f"r2\t16\ttinyctg\t1\t60\t{cig}\t*\t0\t0\t{refseq}\t{qual}\n")

    proto = make_protocol("taps")

    def run_once(label):
        rng = np.random.default_rng(20240607)
        eng = ConversionEngine(proto, dict(betas), ref_fa, rng)
        f1 = str(tmp_path / f"{label}_1.fq")
        f2 = str(tmp_path / f"{label}_2.fq")
        csam = str(tmp_path / f"{label}.sam")
        stats = eng.convert_sam(sam_in=sam, fq1_out=f1, converted_sam_out=csam,
                                fq2_out=f2, paired=True)
        with open(csam) as fh:
            body = [ln for ln in fh if not ln.startswith("@")]
        return stats, body

    s1, body1 = run_once("a")
    s2, body2 = run_once("b")
    assert body1 == body2, "conversion not reproducible under a fixed RNG"
    assert s1 == s2
    assert s1["reads"] == 2
    assert s1["eligible_cpg"] > 0
