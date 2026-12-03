"""Shared CLI for the three historical TAPS caller entry points."""

import argparse
import csv
import gzip
import math
import sys

import pysam

from diploid_genotype import GenotypeCall, call_genotype, methylation_beta
from fragment_evidence import collect_evidence


HEADER = ["chrom", "pos", "strand", "mC", "unmC", "cov", "beta",
          "comp_ref", "comp_alt", "call", "genotype", "gt_quality",
          "alt_fraction", "beta_raw", "beta_status", "gt_status",
          "gt_model_pvalue", "comp_other"]


def open_text(path, mode):
    return gzip.open(path, mode + "t") if str(path).endswith(".gz") else open(path, mode)


def _arguments(allow_snps):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-I", "--bam", required=True)
    parser.add_argument("-G", "--ref", required=True)
    parser.add_argument("-O", "--out", required=True)
    parser.add_argument("--contig")
    parser.add_argument("--min-cov", type=int, default=5)
    parser.add_argument("-BQ", "--min-bq", type=int, default=None,
                        help="Minimum base quality (diploid:20; legacy:10)")
    parser.add_argument("-MQ", "--min-mq", type=int, default=20)
    parser.add_argument("--max-depth", type=int, default=8000,
                        help="Pileup cap; diploid sites reaching it are uncertain")
    parser.add_argument("--genotype-mode", choices=("diploid", "legacy"), default="diploid")
    parser.add_argument("--snp-min-cov", type=int, default=None,
                        help="Minimum opposite-strand coverage (diploid:10 independent fragments; legacy:3 reads)")
    parser.add_argument("--snp-g-fraction", type=float, default=None,
                        help="Legacy only: minimum ref fraction for methylation (default0.1)")
    parser.add_argument("--genotype-min-gq", type=float, default=20)
    parser.add_argument("--genotype-error-rate", type=float, default=0.01,
                        help="Effective ref/alt error floor; base/mapping qualities can raise it")
    parser.add_argument("--genotype-model-pvalue", type=float, default=0.01,
                        help="Reject genotype models with fit probability below this threshold")
    parser.add_argument("--max-other-fraction", type=float, default=0.05,
                        help="Maximum fraction of other alleles or complex CpG neighbour evidence")
    parser.add_argument("--strand-source", choices=("auto", "directional", "bismark"), default="auto",
                        help="auto: Bismark XG if present, else directional SE/PE; directional assumes R1 original strand")
    if allow_snps:
        parser.add_argument("--snps", help="Legacy fixed-variant context TSV only; not a diploid VCF")
    args = parser.parse_args()
    if args.min_bq is None:
        args.min_bq = 20 if args.genotype_mode == "diploid" else 10
    if args.snp_min_cov is None:
        args.snp_min_cov = 10 if args.genotype_mode == "diploid" else 3
    if args.genotype_mode == "diploid" and args.snp_g_fraction is not None:
        parser.error("--snp-g-fraction is only supported with --genotype-mode legacy")
    if args.snp_g_fraction is None:
        args.snp_g_fraction = 0.1
    if getattr(args, "snps", None) and args.genotype_mode != "legacy":
        parser.error("--snps replaces one reference sequence and cannot represent a heterozygote; use it only for fixed variants with --genotype-mode legacy")
    if min(args.min_cov, args.snp_min_cov, args.max_depth) < 1:
        parser.error("coverage thresholds and max-depth must be positive")
    if not 0 <= args.min_bq <= 93 or not 0 <= args.min_mq <= 254:
        parser.error("invalid base or mapping quality threshold")
    if (not math.isfinite(args.genotype_min_gq) or args.genotype_min_gq < 0
            or not 0 < args.genotype_error_rate < 0.5
            or not 0 < args.genotype_model_pvalue < 1
            or not 0 <= args.max_other_fraction < 1
            or not 0 <= args.snp_g_fraction <= 1):
        parser.error("invalid genotype threshold")
    return args


def _context_variants(path):
    result = {}
    if not path:
        return result
    with open_text(path, "r") as handle:
        next(handle, None)
        for line in handle:
            fields = line.rstrip().split("\t")
            if len(fields) < 6:
                raise ValueError("context SNP TSV requires at least six columns")
            chromosome, position, reference, alternate = fields[2:6]
            if len(reference) != 1 or len(alternate) != 1:
                raise ValueError("context patches support single-nucleotide fixed variants only")
            result.setdefault(chromosome, []).append((int(position) - 1, reference.upper(), alternate.upper()))
    return result


def _legacy_counts(column, side):
    bases = column.get_query_sequences(mark_matches=False, mark_ends=False, add_indels=False)
    unmodified, modified, reference, alternate = (("C", "T", "c", "t") if side == "+"
                                                 else ("g", "a", "G", "A"))
    return tuple(sum(b == target for b in bases) for target in (modified, unmodified, reference, alternate))


def _genotype_name(gt, side):
    alleles = ("C", "T") if side == "+" else ("G", "A")
    if gt == "./.":
        return gt
    return "/".join(alleles[int(index)] for index in gt.split("/"))


def _number(value):
    return f"{value:.8g}" if math.isfinite(value) else "nan"


def main(allow_snps=False):
    args = _arguments(allow_snps)
    patches = _context_variants(getattr(args, "snps", None))
    with pysam.AlignmentFile(args.bam, "rb") as bam, pysam.FastaFile(args.ref) as reference:
        if not bam.has_index():
            raise SystemExit("BAM requires an index (samtools index)")
        common = set(bam.references) & set(reference.references)
        if not common:
            raise SystemExit("BAM and FASTA have no common contigs")
        if args.contig and args.contig not in common:
            raise SystemExit("Requested contig is absent from BAM or FASTA")
        contigs = [args.contig] if args.contig else [c for c in bam.references if c in common]
        diploid = args.genotype_mode == "diploid"
        print(f"[info] mode={args.genotype_mode}; strand-source={args.strand_source}; "
              f"minimum opposite coverage={args.snp_min_cov}", file=sys.stderr)
        if diploid and args.strand_source != "bismark":
            print("[assumption] Untagged reads use a directional library: R1 determines original strand; overlapping mates count once.", file=sys.stderr)
        written = 0
        with open_text(args.out, "w") as handle:
            output = csv.writer(handle, delimiter="\t", lineterminator="\n")
            output.writerow(HEADER)
            for contig in contigs:
                sequence = reference.fetch(contig).upper()
                if patches.get(contig):
                    sequence = list(sequence)
                    for position, ref, alt in patches[contig]:
                        if not 0 <= position < len(sequence) or sequence[position] != ref:
                            raise ValueError("context SNP coordinate/reference mismatch")
                        sequence[position] = alt
                    sequence = "".join(sequence)
                for column in bam.pileup(contig=contig, truncate=True,
                                         min_base_quality=0 if diploid else args.min_bq,
                                         min_mapping_quality=0 if diploid else args.min_mq,
                                         ignore_overlaps=False, ignore_orphans=False,
                                         compute_baq=False, max_depth=args.max_depth,
                                         flag_filter=3844 if diploid else 1540):
                    position = column.reference_pos
                    if position + 1 >= len(sequence) or position < 1:
                        continue
                    if sequence[position:position + 2] == "CG":
                        side = "+"
                    elif sequence[position - 1:position + 1] == "CG":
                        side = "-"
                    else:
                        continue
                    if diploid:
                        evidence = collect_evidence(column, side, min_bq=args.min_bq, min_mq=args.min_mq,
                                                    strand_source=args.strand_source,
                                                    error_floor=args.genotype_error_rate)
                        modified, unmodified = evidence.modified, evidence.unmodified
                        comp_ref, comp_alt = len(evidence.ref_errors), len(evidence.alt_errors)
                        other = evidence.other
                    else:
                        modified, unmodified, comp_ref, comp_alt = _legacy_counts(column, side)
                        other = 0
                    coverage = modified + unmodified
                    if coverage < args.min_cov:
                        continue
                    if diploid:
                        genotype = call_genotype(comp_ref, comp_alt, ref_errors=evidence.ref_errors,
                                                 alt_errors=evidence.alt_errors, other_count=other,
                                                 error_rate=args.genotype_error_rate,
                                                 min_depth=args.snp_min_cov, min_gq=args.genotype_min_gq,
                                                 min_model_pvalue=args.genotype_model_pvalue,
                                                 max_other_fraction=args.max_other_fraction)
                        if column.nsegments >= args.max_depth:
                            genotype = GenotypeCall("./.", 0.0, genotype.alt_fraction, "depth_capped")
                        context_depth = evidence.partner_reference + evidence.partner_other
                        complex_context = (context_depth > 0 and evidence.partner_other / context_depth > args.max_other_fraction)
                        beta, raw_beta, beta_status = methylation_beta(
                            modified, unmodified, genotype, min_model_pvalue=args.genotype_model_pvalue,
                            complex_context=complex_context)
                        label = ({"0/0": "methylation", "0/1": "SNP", "1/1": "SNP"}.get(genotype.gt, "uncertain"))
                    else:
                        depth = comp_ref + comp_alt
                        label = ("uncertain" if depth < args.snp_min_cov else
                                 "methylation" if comp_ref / depth >= args.snp_g_fraction else "SNP")
                        beta = raw_beta = modified / coverage
                        beta_status = "legacy_uncorrected"
                        genotype = GenotypeCall("./.", math.nan, comp_alt / depth if depth else math.nan, "legacy")
                    output.writerow([contig, position + 1, side, modified, unmodified, coverage,
                                     _number(beta), comp_ref, comp_alt, label,
                                     _genotype_name(genotype.gt, side), _number(genotype.quality),
                                     _number(genotype.alt_fraction), _number(raw_beta), beta_status,
                                     genotype.status, _number(genotype.model_pvalue), other])
                    written += 1
        print(f"[done] wrote {written} strand-specific CpG rows", file=sys.stderr)
