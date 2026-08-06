"""Command-line interface: ``python -m methylsim {run,validate,all} ...``."""
from __future__ import annotations

import argparse
import json
import sys

from .config import RunConfig, make_protocol
from .pipeline import run_pipeline
from .validate import validate


def _add_run_overrides(p: argparse.ArgumentParser) -> None:
    p.add_argument("--reference", help="genome FASTA")
    p.add_argument("--region", help="chrom or chrom:start-end (1-based inclusive)")
    p.add_argument("--outdir", help="output directory")
    p.add_argument("--protocol", help="builtin protocol: taps|wgbs|emseq|oxbs")
    p.add_argument("--coverage", type=float, help="fold coverage")
    p.add_argument("--read-len", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--n-snps", type=int, help="number of SNPs (count mode)")
    p.add_argument("--single-end", action="store_true", help="simulate single-end reads")
    p.add_argument("--ob-fraction", type=float,
                   help="P(original-bottom fragment); 0.5=balanced (default), <0.5 biases "
                        "toward OT and thins the opposite/genotyping strand at ref-C CpGs")
    p.add_argument("--art-bin", help="path to art_illumina")


def _apply_overrides(run: RunConfig, args) -> RunConfig:
    if args.reference: run.reference = args.reference
    if args.region: run.region = args.region
    if args.outdir: run.outdir = args.outdir
    if args.protocol: run.protocol = make_protocol(args.protocol)
    if args.coverage is not None: run.sim.coverage = args.coverage
    if args.read_len is not None: run.sim.read_len = args.read_len
    if args.seed is not None: run.seed = args.seed
    if args.n_snps is not None:
        run.snp.mode = "count"; run.snp.count = args.n_snps
    if args.single_end: run.sim.paired = False
    if args.ob_fraction is not None: run.sim.ob_fraction = args.ob_fraction
    if args.art_bin: run.sim.art_bin = args.art_bin
    # Re-run the validators on the mutated subconfigs so an invalid override (e.g.
    # --read-len exceeding frag_mean for paired-end) fails fast at config time with the
    # friendly ValueError instead of producing a broken ART run.
    run.sim.__post_init__()
    run.snp.__post_init__()
    return run


def build_run_config(args) -> RunConfig:
    if args.config:
        run = RunConfig.load(args.config)
    else:
        if not (args.reference and args.region and args.outdir):
            raise SystemExit("without --config you must pass --reference, --region and --outdir")
        run = RunConfig(reference=args.reference, region=args.region, outdir=args.outdir)
    return _apply_overrides(run, args)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="methylsim", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def _add_output_flags(p):
        p.add_argument("--keep-unconverted", action="store_true",
                       help="also emit pre-conversion FASTQs (a second full read set)")
        p.add_argument("--keep-intermediates", action="store_true",
                       help="keep ART's raw art.sam/art*.fq after conversion "
                            "(off by default; saves tens of GB on whole-chromosome runs)")

    pr = sub.add_parser("run", help="build truth + simulate + overlay conversion")
    pr.add_argument("--config", help="JSON/YAML RunConfig")
    _add_run_overrides(pr)
    _add_output_flags(pr)

    pv = sub.add_parser("validate", help="validate a finished run directory")
    pv.add_argument("run_dir")
    pv.add_argument("--min-cov", type=int, default=4)
    pv.add_argument("--vaf-thr", type=float, default=0.2)
    pv.add_argument("--min-depth", type=int, default=6)
    pv.add_argument("--reference", help="re-point a relocated/moved original genome FASTA")

    pa = sub.add_parser("all", help="run then validate")
    pa.add_argument("--config")
    _add_run_overrides(pa)
    _add_output_flags(pa)
    pa.add_argument("--min-cov", type=int, default=4)
    pa.add_argument("--vaf-thr", type=float, default=0.2)
    pa.add_argument("--min-depth", type=int, default=6)

    args = parser.parse_args(argv)

    if args.cmd in ("run", "all"):
        run = build_run_config(args)
        summary = run_pipeline(
            run,
            keep_unconverted=getattr(args, "keep_unconverted", False),
            keep_intermediates=getattr(args, "keep_intermediates", False),
        )
        print(json.dumps(summary["conversion"], indent=2))
        print(f"[run] outdir={run.outdir}  contig={summary['reference']['contig']}  "
              f"snps={summary['reference']['n_snps']}  cpgs={summary['methylation']['n_cpg']}  "
              f"reads={summary['conversion']['reads']}  elapsed={summary['elapsed_sec']}s")
        if args.cmd == "all":
            rep = validate(run.outdir, min_cov=args.min_cov, vaf_thr=args.vaf_thr,
                           min_depth=args.min_depth)
            print(json.dumps(rep, indent=2))
            print(f"[validate] passed={rep['passed']}  checks={rep['checks']}")
        return 0

    if args.cmd == "validate":
        rep = validate(args.run_dir, min_cov=args.min_cov, vaf_thr=args.vaf_thr,
                       min_depth=args.min_depth, reference_override=args.reference)
        print(json.dumps(rep, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
