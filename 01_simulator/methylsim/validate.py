"""Stage 4: validate the generated data against the ground truth it was built from.

Three checks, all driven off the converted SAM (which carries the true alignment):

1. Methylation fidelity   — per-CpG observed conversion fraction vs. truth beta.
2. Conversion-rate check  — realized efficiency (beta~1) and residual (beta~0).
3. SNP recovery (oracle)  — naive vs. conversion-aware variant calling precision/recall,
   demonstrating why a methylation-aware caller is needed.
"""
from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np
import pysam

from .config import RunConfig, make_protocol
from .utils import cigar_to_tuples, iter_aligned_pairs, ensure_faidx, fragment_strand

_BASE_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
_F_UNMAPPED = 0x4
_F_REVERSE = 0x10
_F_SECONDARY = 0x100
_F_SUPPLEMENTARY = 0x800
_MAX_PILEUP_BP = 15_000_000  # above this, skip genome-wide precision scan (memory)

# Default pass/fail tolerances for _pass_fail. Loosened for the small/low-coverage
# regions used in quick runs; tighten via the `tol` argument for production checks.
DEFAULT_TOL = {
    "eff_abs": 0.02,
    "resid_abs": 0.01,
    "min_pearson": 0.90,
    "min_snp_recall": 0.90,
    "min_snp_precision": 0.90,
}


def _load_betas(tsv: str) -> dict[int, float]:
    betas = {}
    with open(tsv) as fh:
        next(fh, None)
        for line in fh:
            if not line.strip():
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 5:
                continue
            betas[int(f[1])] = float(f[4])
    return betas


def _load_snps(tsv: str) -> list[dict]:
    out = []
    with open(tsv) as fh:
        next(fh, None)
        for line in fh:
            if not line.strip():
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 7:
                continue
            out.append({"local_pos": int(f[1]), "ref": f[4], "alt": f[5], "kind": f[6]})
    return out


def _pearson(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def validate(run_dir: str, min_cov: int = 4, vaf_thr: float = 0.2, min_depth: int = 6,
             tol: Optional[dict] = None, reference_override: Optional[str] = None) -> dict:
    tol = {**DEFAULT_TOL, **(tol or {})}
    with open(os.path.join(run_dir, "truth.json")) as fh:
        manifest = json.load(fh)
    paths = manifest["paths"]
    proto = make_protocol(manifest["config"]["protocol"])

    # Modified reference: reads were simulated from this; used for methylation context.
    with pysam.FastaFile(paths["modified_ref"]) as fa:
        ref = fa.fetch(fa.references[0]).upper()
    L = len(ref)

    # Original reference (without the embedded SNPs): variant calling compares against
    # this, exactly as a real caller aligned to the unmodified genome would. The path is
    # an absolute path baked into truth.json; on a server it may have moved or be on a
    # read-only mount, so resolve it defensively with actionable errors.
    rinfo = manifest["reference"]
    orig_path = reference_override or manifest["config"]["reference"]
    if not os.path.exists(orig_path):
        raise FileNotFoundError(
            f"original reference {orig_path!r} (from {os.path.join(run_dir, 'truth.json')}) "
            f"not found; pass reference_override / --reference to point at the relocated genome"
        )
    orig_to_open = ensure_faidx(orig_path, run_dir)
    with pysam.FastaFile(orig_to_open) as ofa:
        ref_orig = ofa.fetch(rinfo["chrom"], rinfo["start0"], rinfo["end0"]).upper()
    if len(ref_orig) != L:
        raise RuntimeError("original/modified reference length mismatch")

    betas = _load_betas(paths["methylation_tsv"])
    snps = _load_snps(paths["truth_snps_tsv"])

    # per-CpG methylation observation
    cpg_conv: dict[int, int] = {}
    cpg_cov: dict[int, int] = {}
    # strand-resolved pileup for variant calling
    do_pileup = L <= _MAX_PILEUP_BP
    if do_pileup:
        cnt_fwd = np.zeros((L, 4), dtype=np.int32)
        cnt_rev = np.zeros((L, 4), dtype=np.int32)
    else:
        # truth-only base counts for recall when the region is too big to pileup fully
        truth_pos = {s["local_pos"] for s in snps}
        cnt_truth_fwd: dict[int, list] = {p: [0, 0, 0, 0] for p in truth_pos}
        cnt_truth_rev: dict[int, list] = {p: [0, 0, 0, 0] for p in truth_pos}

    with open(paths["converted_sam"]) as sam:
        for line in sam:
            if line.startswith("@"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 11:
                continue
            flag = int(f[1])
            if flag & (_F_UNMAPPED | _F_SECONDARY | _F_SUPPLEMENTARY):
                continue
            seq = f[9]
            if seq == "*":
                continue
            pos0 = int(f[3]) - 1
            cigar = cigar_to_tuples(f[5])
            # Strand of origin of the FRAGMENT (both mates share it), mirroring how the
            # conversion engine applied the chemistry: OT('+') reads inform the top-strand
            # C (C/T); OB('-') reads inform the bottom-strand C at the G (G/A).
            fstrand = fragment_strand(f[0])
            is_ot = fstrand == "+"
            for qi, rp in iter_aligned_pairs(pos0, cigar, len(seq)):
                if rp < 0 or rp >= L:
                    continue
                b = seq[qi]
                bi = _BASE_IDX.get(b)
                if bi is None:
                    continue
                # methylation observation at CpGs
                if is_ot and ref[rp] == "C" and rp + 1 < L and ref[rp + 1] == "G":
                    if b in "CT":
                        cpg_cov[rp] = cpg_cov.get(rp, 0) + 1
                        if b == "T":
                            cpg_conv[rp] = cpg_conv.get(rp, 0) + 1
                elif (not is_ot) and ref[rp] == "G" and rp - 1 >= 0 and ref[rp - 1] == "C":
                    j = rp - 1
                    if b in "GA":
                        cpg_cov[j] = cpg_cov.get(j, 0) + 1
                        if b == "A":
                            cpg_conv[j] = cpg_conv.get(j, 0) + 1
                # strand-resolved pileup for variant calling (OT -> cnt_fwd, OB -> cnt_rev)
                if do_pileup:
                    (cnt_fwd if is_ot else cnt_rev)[rp, bi] += 1
                elif rp in cnt_truth_fwd:
                    (cnt_truth_fwd if is_ot else cnt_truth_rev)[rp][bi] += 1

    meth_report = _methylation_report(betas, cpg_conv, cpg_cov, proto, min_cov)
    if do_pileup:
        snp_report = _snp_report_pileup(ref_orig, ref, snps, cnt_fwd, cnt_rev, vaf_thr, min_depth)
    else:
        snp_report = _snp_report_truth_only(ref_orig, ref, snps, cnt_truth_fwd, cnt_truth_rev, vaf_thr, min_depth)
        snp_report["note"] = f"region > {_MAX_PILEUP_BP} bp: genome-wide precision skipped, recall only"

    checks = _pass_fail(meth_report, snp_report, proto, do_pileup, tol)
    report = {
        "protocol": {"name": proto.name, "target_state": proto.target_state,
                     "efficiency": proto.efficiency, "residual": proto.residual},
        "methylation_fidelity": meth_report,
        "snp_recovery": snp_report,
        "checks": checks,
        "passed": bool(checks and all(v for v in checks.values() if v is not None)),
        "params": {"min_cov": min_cov, "vaf_thr": vaf_thr, "min_depth": min_depth, "tolerances": tol},
    }
    with open(os.path.join(run_dir, "validation_report.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    return report


def _pass_fail(meth, snp, proto, do_pileup, tol) -> dict:
    """Assert the realized metrics against the configured chemistry and tolerances."""
    eff_fit = meth.get("realized_efficiency_fit")
    resid_fit = meth.get("realized_residual_fit")
    pear = meth.get("pearson_estmeth_vs_beta")
    checks = {
        "methylation_pearson_ok": (pear is not None and pear >= tol["min_pearson"]),
        "efficiency_ok": (eff_fit is not None and abs(eff_fit - proto.efficiency) <= tol["eff_abs"]),
        "residual_ok": (resid_fit is not None and abs(resid_fit - proto.residual) <= tol["resid_abs"]),
    }
    aware = snp.get("conversion_aware") if do_pileup else snp.get("conversion_aware_recall_only")
    if aware:
        rec = aware.get("recall")
        checks["snp_aware_recall_ok"] = (rec is not None and rec >= tol["min_snp_recall"])
        if do_pileup:
            prec = aware.get("precision")
            checks["snp_aware_precision_ok"] = (prec is not None and prec >= tol["min_snp_precision"])
    return checks


def _methylation_report(betas, cpg_conv, cpg_cov, proto, min_cov) -> dict:
    bx, cf, mhat = [], [], []
    eff, resid = proto.efficiency, proto.residual
    denom = (eff - resid) if abs(eff - resid) > 1e-9 else 1.0
    hi_conv = hi_cov = lo_conv = lo_cov = 0
    for j, cov in cpg_cov.items():
        if cov < min_cov or j not in betas:
            continue
        conv = cpg_conv.get(j, 0)
        frac = conv / cov
        beta = betas[j]
        bx.append(beta)
        cf.append(frac)
        # invert P(convert)=beta*eff+(1-beta)*resid  (methylated-target chemistry)
        if proto.target_state == "methylated":
            est = (frac - resid) / denom
        else:
            est = 1.0 - (frac - resid) / denom
        mhat.append(min(1.0, max(0.0, est)))
        if beta >= 0.9:
            hi_conv += conv; hi_cov += cov
        elif beta <= 0.1:
            lo_conv += conv; lo_cov += cov
    bx = np.asarray(bx); cf = np.asarray(cf); mhat = np.asarray(mhat)
    # Linear fit conv_frac = slope*beta + intercept  =>  intercept = residual,
    # slope + intercept = conv_frac at beta=1 = efficiency.
    slope = intercept = None
    eff_fit = resid_fit = None
    if bx.size >= 2 and np.std(bx) > 0:
        slope, intercept = (float(x) for x in np.polyfit(bx, cf, 1))
        at_beta1 = slope + intercept  # conv_frac at beta=1
        at_beta0 = intercept          # conv_frac at beta=0
        # target-aware: for a methylated-target chemistry conv_frac@beta=1 is the
        # efficiency; for an unmethylated-target chemistry it is conv_frac@beta=0.
        if proto.target_state == "methylated":
            eff_fit, resid_fit = at_beta1, at_beta0
        else:
            eff_fit, resid_fit = at_beta0, at_beta1
    report = {
        "n_cpg_evaluated": int(bx.size),
        "pearson_convfrac_vs_beta": _pearson(cf, bx),
        "pearson_estmeth_vs_beta": _pearson(mhat, bx),
        "mae_estmeth_vs_beta": float(np.mean(np.abs(mhat - bx))) if bx.size else None,
        "regression_slope_convfrac_on_beta": slope,
        "realized_efficiency_fit": eff_fit,
        "realized_residual_fit": resid_fit,
        # mean conv fraction in the extreme-beta tails (descriptive, not the fitted rate)
        "mean_convfrac_betaHi(>=0.9)": (hi_conv / hi_cov) if hi_cov else None,
        "mean_convfrac_betaLo(<=0.1)": (lo_conv / lo_cov) if lo_cov else None,
    }
    if bx.size == 0:
        report["note"] = (
            f"no covered CpGs at min_cov={min_cov} (empty/all-N region or zero coverage); "
            f"methylation metrics are undefined"
        )
    return report


def _call_pos(ref_base, counts, vaf_thr, min_depth):
    """Return called alt base or None from a length-4 count vector."""
    depth = int(sum(counts))
    if depth < min_depth:
        return None, depth
    ri = _BASE_IDX.get(ref_base)
    best_b, best_c = None, 0
    for b, idx in _BASE_IDX.items():
        if idx == ri:
            continue
        if counts[idx] > best_c:
            best_c, best_b = counts[idx], b
    if best_b is not None and best_c / depth >= vaf_thr:
        return best_b, depth
    return None, depth


def _prec_recall(truth_set, called, with_precision: bool = True):
    """Precision/recall of ``called`` (pos -> alt) against ``truth_set`` (pos -> alt).

    A position called with the *wrong* allele is counted once as a false positive
    (a spurious call) and once as a false negative (the true allele was missed); this
    convention is intentional. ``with_precision=False`` nulls precision for the
    truth-only fallback, where ``called`` is restricted to truth positions and a
    genome-wide precision is therefore not defined.
    """
    tp = sum(1 for p, a in called.items() if truth_set.get(p) == a)
    fp = len(called) - tp
    fn = sum(1 for p in truth_set if called.get(p) != truth_set[p])
    precision = (tp / (tp + fp) if (tp + fp) else None) if with_precision else None
    recall = tp / (tp + fn) if (tp + fn) else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall}


def _convertible(ref_orig_base: str, ref_mod_base: str) -> str:
    """Return 'C' or 'G' if this position is a genuine, non-variant convertible site.

    The conversion engine only acts where the *modified* reference base is C/G, and a
    real variant caller compares against the *original* base. Conversion artefacts may
    therefore be masked only where the original and modified bases agree and are C/G;
    at a C>T (or G>A) SNP the modified base is already T/A, no conversion happened, and
    the observed T/A is the genuine variant allele that must NOT be subtracted.
    """
    if ref_orig_base == ref_mod_base and ref_orig_base in ("C", "G"):
        return ref_orig_base
    return ""


def _snp_report_pileup(ref_orig, ref_mod, snps, cnt_fwd, cnt_rev, vaf_thr, min_depth) -> dict:
    truth_set = {s["local_pos"]: s["alt"] for s in snps}
    total = cnt_fwd + cnt_rev
    covered = np.flatnonzero(total.sum(axis=1) >= min_depth)

    naive_calls: dict[int, str] = {}
    aware_calls: dict[int, str] = {}
    for p in covered:
        rb = ref_orig[p]  # variant calling is against the ORIGINAL reference
        if rb not in _BASE_IDX:
            continue
        # naive: use raw combined counts
        alt, _ = _call_pos(rb, total[p], vaf_thr, min_depth)
        if alt is not None:
            naive_calls[int(p)] = alt
        # conversion-aware: drop the conversion signature ONLY at genuine, non-variant
        # convertible C/G positions (where the engine actually performed conversion).
        aw = total[p].copy()
        conv = _convertible(rb, ref_mod[p])
        if conv == "C":      # forward C->T is conversion; reverse T (if any) is real
            aw[_BASE_IDX["T"]] -= int(cnt_fwd[p, _BASE_IDX["T"]])
        elif conv == "G":    # reverse G->A is conversion; forward A (if any) is real
            aw[_BASE_IDX["A"]] -= int(cnt_rev[p, _BASE_IDX["A"]])
        alt2, _ = _call_pos(rb, aw, vaf_thr, min_depth)
        if alt2 is not None:
            aware_calls[int(p)] = alt2

    return {
        "n_truth": len(truth_set),
        "n_positions_covered": int(covered.size),
        "naive": _prec_recall(truth_set, naive_calls),
        "conversion_aware": _prec_recall(truth_set, aware_calls),
    }


def _snp_report_truth_only(ref_orig, ref_mod, snps, cnt_fwd, cnt_rev, vaf_thr, min_depth) -> dict:
    truth_set = {s["local_pos"]: s["alt"] for s in snps}
    naive_calls, aware_calls = {}, {}
    for p, alt in truth_set.items():
        rb = ref_orig[p]
        total = [cnt_fwd[p][i] + cnt_rev[p][i] for i in range(4)]
        a, _ = _call_pos(rb, total, vaf_thr, min_depth)
        if a is not None:
            naive_calls[p] = a
        aw = list(total)
        conv = _convertible(rb, ref_mod[p])
        if conv == "C":
            aw[_BASE_IDX["T"]] -= cnt_fwd[p][_BASE_IDX["T"]]
        elif conv == "G":
            aw[_BASE_IDX["A"]] -= cnt_rev[p][_BASE_IDX["A"]]
        a2, _ = _call_pos(rb, aw, vaf_thr, min_depth)
        if a2 is not None:
            aware_calls[p] = a2
    return {
        "n_truth": len(truth_set),
        # precision is not genome-wide here (calls restricted to truth positions)
        "naive_recall_only": _prec_recall(truth_set, naive_calls, with_precision=False),
        "conversion_aware_recall_only": _prec_recall(truth_set, aware_calls, with_precision=False),
    }
