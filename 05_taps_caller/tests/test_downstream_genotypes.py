"""Regression tests for genotype metadata and unavailable methylation estimates.

Run with: python -m unittest discover -s 05_taps_caller/tests -p 'test_downstream_genotypes.py'
Only FASTA access is stubbed for the reporting-script tests; their actual parsers,
aggregation and SNP statistics execute against temporary TSV fixtures.
"""

import argparse
import contextlib
import csv
import gzip
import importlib.util
import io
import json
import math
from pathlib import Path
import runpy
import sys
import tempfile
import types
import unittest
from unittest import mock


CALLER_DIR = Path(__file__).resolve().parents[1]


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, CALLER_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    with mock.patch.object(sys, "path", [str(CALLER_DIR), *sys.path]):
        spec.loader.exec_module(module)
    return module


tree = load_module("taps_snp_tree")
validation = load_module("validate_snp_tree")
EXTRAS = ["genotype", "gt_quality", "alt_fraction", "beta_raw", "beta_status",
          "gt_status", "gt_model_pvalue", "comp_other"]
HEADER = tree.CALL_HEADER + EXTRAS


def record(pos, *, strand="+", beta="0.5", raw="0.75", call="SNP",
           genotype="C/T", status="accepted", beta_status="heterozygote_corrected"):
    values = ["chr1", str(pos), strand, "15", "5", "20", beta, "10", "10", call,
              genotype, "40", "0.5", raw, beta_status, status, "0.8", "0"]
    return dict(zip(HEADER, values))


def write_table(path, rows, header=HEADER):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, header, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def rastair_row(start, strand, beta, mod, unmod, genotype, status="REF"):
    fields = ["chr1", str(start), str(start + 1), "not-a-reference-base", str(beta),
              strand, str(unmod), str(mod), "0", "0", str(mod + unmod), genotype,
              "0.99", "0.99", status]
    return fields[:12] if status is None else fields


class DownstreamGenotypeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)

    def apply_tree(self, calls, output, label="methylation"):
        model = {
            "features": tree.FEATURES,
            "mode": "replace",
            "split": {"block": 100, "test_frac": 1.0, "seed": 42},
            "params": {"min_leaf_support": 1, "min_precision_lb": 0.0},
            "tree": {"leaf": True, "label": label, "n": 100,
                     "precision_snp": float(label == "SNP"),
                     "lb_snp": 1.0, "lb_meth": 1.0},
        }
        model_path = self.directory / "model.json"
        model_path.write_text(json.dumps(model))
        args = argparse.Namespace(model=str(model_path), calls=str(calls),
                                  out=str(output), depth_norm="sample", no_damp=True)
        with contextlib.redirect_stderr(io.StringIO()):
            tree.cmd_apply(args)

    def test_features_use_raw_beta_even_when_corrected_beta_is_nan(self):
        path = self.directory / "calls.tsv.gz"
        write_table(path, [record(2), record(5, beta="nan", raw="0.4",
                    call="uncertain", genotype="./.", status="low_coverage",
                    beta_status="genotype_uncertain")])
        rows = tree.read_calls(str(path))
        norm = tree.depth_norm(rows)
        features = [tree.featurise(row, norm) for row in rows]
        self.assertEqual([row[tree.FEATURES.index("beta")] for row in features], [0.75, 0.4])
        self.assertTrue(all(math.isfinite(value) for row in features for value in row))
        self.assertEqual(rows[0]["fields"]["genotype"], "C/T")

    def test_replace_preserves_accepted_genotypes_and_unresolved_beta(self):
        rows = [record(2), record(5, beta="0.2", raw="0.2", call="methylation",
                    genotype="C/C", beta_status="reference"),
                record(8, beta="nan", raw="1.0", genotype="T/T",
                    beta_status="no_reference_allele"),
                record(11, beta="nan", raw="0.7", call="uncertain", genotype="./.",
                    status="low_coverage", beta_status="genotype_uncertain")]
        source = self.directory / "calls.tsv"
        write_table(source, rows)
        for label in ["SNP", "methylation"]:
            with self.subTest(label=label):
                output = self.directory / f"{label}.tsv"
                self.apply_tree(source, output, label)
                observed = list(tree.iter_call_rows(str(output)))
                for before, after in zip(rows[:3], observed[:3]):
                    self.assertEqual({name: after[name] for name in HEADER}, before)
                self.assertEqual(observed[3]["call"], label)
                self.assertEqual(observed[3]["genotype"], "./.")
                self.assertEqual(observed[3]["gt_status"], "low_coverage")
                self.assertEqual(observed[3]["beta_raw"], "0.7")
                self.assertTrue(math.isnan(float(observed[3]["beta"])))
                self.assertEqual(observed[3]["beta_status"], "genotype_uncertain")

    def test_header_driven_split_and_reapply_preserve_extras(self):
        source = self.directory / "calls.tsv"
        write_table(source, [{**record(2), "future_metadata": "keep me"}], HEADER + ["future_metadata"])
        once, twice = self.directory / "once.tsv", self.directory / "twice.tsv"
        self.apply_tree(source, once)
        self.apply_tree(once, twice)
        header = tree.read_call_header(str(twice))
        self.assertEqual(header[:10], tree.CALL_HEADER)
        self.assertEqual(len(header), len(set(header)))
        self.assertEqual(next(tree.iter_call_rows(str(twice)))["future_metadata"], "keep me")
        rows = validation.read_calls(str(twice))
        self.assertEqual(rows[("chr1", 2, "+")]["split"], "test")
        self.assertEqual(rows[("chr1", 2, "+")]["gt_quality"], "40")

    def test_legacy_columns_and_empty_genotype_table_remain_readable(self):
        legacy = self.directory / "legacy.tsv"
        legacy_header = tree.CALL_HEADER[:7] + ["comp_G", "comp_A", "call"]
        legacy.write_text("\t".join(legacy_header) + "\nchr1\t2\t+\t6\t4\t10\t0.6\t3\t0\tmethylation\n")
        row = tree.read_calls(str(legacy))[0]
        self.assertEqual(row["beta_raw"], 0.6)
        self.assertEqual(row["comp_ref"], 3)
        empty, output = self.directory / "empty.tsv", self.directory / "empty_tree.tsv"
        write_table(empty, [])
        self.apply_tree(empty, output)
        self.assertEqual(tree.read_call_header(str(output)), HEADER + tree.TREE_HEADER)

    def test_validation_retains_snp_rows_but_excludes_missing_beta(self):
        source = self.directory / "calls.tsv"
        write_table(source, [record(2, beta="nan", genotype="T/T",
                    beta_status="no_reference_allele"),
                record(5, beta="0.2", call="methylation", genotype="C/C", beta_status="reference"),
                record(8, beta="nan", call="methylation", genotype="./.",
                    status="low_coverage", beta_status="genotype_uncertain")])
        rows = validation.read_calls(str(source))
        self.assertEqual(rows[("chr1", 2, "+")]["call"], "SNP")
        stats = validation.beta_stats(rows, list(rows), {("chr1", 5): 0.2, ("chr1", 8): 0.4})
        self.assertEqual(stats["n"], 1)
        self.assertEqual(stats["mae"], 0.0)

    def test_truncated_metadata_is_not_silently_treated_as_legacy(self):
        source = self.directory / "truncated.tsv"
        source.write_text("\t".join(HEADER) + "\n" +
                          "\t".join(record(2)[name] for name in tree.CALL_HEADER) + "\n")
        with self.assertRaisesRegex(ValueError, "expected 18 columns, got 10"):
            tree.read_calls(str(source))

    def run_report(self, script, calls_override=None, rastair_rows=None):
        calls = Path(calls_override) if calls_override is not None else self.directory / "calls.tsv"
        if calls_override is None:
            write_table(calls, [record(2), record(3, strand="-", beta="nan", raw="0.3",
                        call="uncertain", genotype="./.", status="low_coverage", beta_status="genotype_uncertain"),
                    record(5, beta="0.2", raw="0.2", call="methylation", genotype="C/C", beta_status="reference"),
                    record(8, beta="nan", raw="1.0", genotype="T/T", beta_status="no_reference_allele"),
                    record(11, beta="nan", raw="0.7", call="uncertain", genotype="./.",
                        status="low_coverage", beta_status="genotype_uncertain")])
        truth, snps, rastair = [self.directory / name for name in ["truth.tsv", "snps.tsv", "rastair.bed"]]
        truth.write_text("id\tlocal\tchrom\tpos\tbeta\tcontext\n" +
                         "\n".join(f"x\t0\tchr1\t{p}\t{b}\tCpG" for p,b in [(2,.5),(5,.2),(8,.4),(11,.6)]) + "\n")
        snps.write_text("id\tlocal\tchrom\tpos\tref\talt\tkind\n" +
                        "x\t0\tchr1\t2\tC\tT\tSNP\nx\t0\tchr1\t8\tC\tT\tSNP\n")
        if rastair_rows is None:
            rastair.write_text("chr1\t1\t2\t.\t0.5\t+\t10\t10\t0\t0\t20\tC/T\n"
                               "chr1\t2\t3\t.\tnan\t-\t10\t10\t0\t0\t20\tG/G\n"
                               "chr1\t4\t5\t.\t0.2\t+\t16\t4\t0\t0\t20\tC/C\n")
        else:
            rastair.write_text("\n".join("\t".join(row) for row in rastair_rows) + "\n")
        class FakeFasta:
            def __init__(self, path):
                pass
            def fetch(self, chrom):
                return "ACGACGACGACG"
        stdout = io.StringIO()
        argv = [script, "unused.fa", str(truth), str(snps), str(calls), str(rastair)]
        with mock.patch.object(sys, "argv", argv), \
             mock.patch.object(sys, "path", [str(CALLER_DIR), *sys.path]), \
             mock.patch.dict(sys.modules, {"pysam": types.SimpleNamespace(FastaFile=FakeFasta)}), \
             contextlib.redirect_stdout(stdout):
            result = runpy.run_path(str(CALLER_DIR / script), run_name="__main__")
        return result, stdout.getvalue()

    def test_comparison_separates_raw_corrected_and_present_sites(self):
        result, stdout = self.run_report("compare_snp.py")
        self.assertEqual(result["comp_beta"][2], (0.5, 10))
        self.assertAlmostEqual(result["comp_raw_beta"][2][0], 0.525)
        self.assertEqual(result["comp_snp_pos"], {2, 8})
        self.assertEqual(result["comp_seen"], {2, 5, 8, 11})
        self.assertEqual(set(result["comp_beta"]), {2, 5})
        self.assertEqual(result["ras_beta"][2], (0.5, 20))
        self.assertIn("dropout=    0/4", stdout)

    def test_weakspots_does_not_poison_beta_with_missing_opposite_strand(self):
        result, _ = self.run_report("rastair_weakspots.py")
        self.assertEqual(result["taps_beta"], {2: 0.5, 5: 0.2})
        self.assertEqual(result["comp_snp"], {2, 8})
        self.assertEqual(result["ras_beta"][2], 0.5)

    def test_corrected_strands_pool_by_effective_methylation_denominator(self):
        source = self.directory / "mixed_strands.tsv"
        heterozygote = record(2, beta="0.6", raw="0.8")
        heterozygote.update(mC="16", unmC="4", cov="20")
        reference = record(3, strand="-", beta="0.2", raw="0.2", call="methylation",
                           genotype="G/G", beta_status="reference")
        reference.update(mC="2", unmC="8", cov="10")
        write_table(source, [heterozygote, reference])
        comparison, _ = self.run_report("compare_snp.py", calls_override=source)
        self.assertAlmostEqual(comparison["comp_beta"][2][0], 0.4)
        self.assertEqual(comparison["comp_beta"][2][1], 20)
        self.assertAlmostEqual(comparison["comp_raw_beta"][2][0], 0.6)
        self.assertEqual(comparison["comp_raw_beta"][2][1], 30)
        weakspots, _ = self.run_report("rastair_weakspots.py", calls_override=source)
        self.assertAlmostEqual(weakspots["taps_beta"][2], 0.4)
        # This validation metric is per methylation-labelled row, not a pooled
        # CpG metric; the SNP-labelled heterozygote intentionally is not included.
        rows = validation.read_calls(str(source))
        stats = validation.beta_stats(rows, list(rows), {("chr1", 2): 0.4})
        self.assertEqual(stats["n"], 1)
        self.assertAlmostEqual(stats["mae"], 0.2)

    def test_full_rastair_ref_bed_pools_corrected_heterozygotes_on_both_strands(self):
        for strand, genotype in [("+", "C/T"), ("+", "T/C"), ("-", "G/A"), ("-", "A/G")]:
            with self.subTest(strand=strand, genotype=genotype):
                if strand == "+":
                    rows = [rastair_row(1, "+", .6, 16, 4, genotype),
                            rastair_row(2, "-", .2, 2, 8, "G/G")]
                else:
                    rows = [rastair_row(1, "+", .2, 2, 8, "C/C"),
                            rastair_row(2, "-", .6, 16, 4, genotype)]
                comparison, _ = self.run_report("compare_snp.py", rastair_rows=rows)
                self.assertAlmostEqual(comparison["ras_beta"][2][0], .4)
                self.assertEqual(comparison["ras_beta"][2][1], 20)
                weakspots, _ = self.run_report("rastair_weakspots.py", rastair_rows=rows)
                self.assertAlmostEqual(weakspots["ras_beta"][2], .4)

    def test_rastair_ref_hom_alt_has_no_methylation_weight_but_remains_observed(self):
        cases = [
            [rastair_row(1, "+", 0, 20, 0, "T/T"), rastair_row(2, "-", .2, 2, 8, "G/G")],
            [rastair_row(1, "+", .2, 2, 8, "C/C"), rastair_row(2, "-", 0, 20, 0, "A/A")],
        ]
        for rows in cases:
            with self.subTest(genotypes=[row[11] for row in rows]):
                comparison, _ = self.run_report("compare_snp.py", rastair_rows=rows)
                self.assertEqual(comparison["ras_beta"][2], (.2, 10))
                self.assertIn(2, comparison["ras_seen"])
                self.assertIn(2, comparison["ras_snp_pos"])
                weakspots, _ = self.run_report("rastair_weakspots.py", rastair_rows=rows)
                self.assertEqual(weakspots["ras_beta"][2], .2)
                self.assertIn(2, weakspots["ras_snp"])
        only_alt = [rastair_row(1, "+", 0, 20, 0, "T/T")]
        comparison, _ = self.run_report("compare_snp.py", rastair_rows=only_alt)
        self.assertNotIn(2, comparison["ras_beta"])
        self.assertIn(2, comparison["ras_seen"])
        self.assertIn(2, comparison["ras_snp_pos"])

    def test_rastair_unsupported_or_historical_contexts_keep_raw_weights(self):
        for status, genotype in [(None, "C/T"), ("NEW", "C/T"), ("REF", "C/A")]:
            with self.subTest(status=status, genotype=genotype):
                rows = [rastair_row(1, "+", .6, 16, 4, genotype, status),
                        rastair_row(2, "-", .2, 2, 8, "G/G")]
                comparison, _ = self.run_report("compare_snp.py", rastair_rows=rows)
                self.assertAlmostEqual(comparison["ras_beta"][2][0], 14 / 30)
                self.assertEqual(comparison["ras_beta"][2][1], 30)
        # A plausible genotype or BED name cannot substitute for FASTA context.
        row = rastair_row(1, "+", .6, 16, 4, "C/T")
        row[3] = "C"
        self.assertEqual(tree.rastair_methylation_denominator(row, "AGG"), 20)
        self.assertEqual(tree.rastair_methylation_denominator(row, "ACA"), 20)

    def test_explicit_18_column_legacy_mode_preserves_raw_beta(self):
        source, output = self.directory / "legacy18.tsv", self.directory / "legacy18_tree.tsv"
        legacy = record(2, beta="0.75", raw="0.75", call="methylation", genotype="./.",
                        status="legacy", beta_status="legacy_uncorrected")
        legacy.update(gt_quality="nan", gt_model_pvalue="nan")
        write_table(source, [legacy])
        self.assertEqual(len(tree.read_call_header(str(source))), 18)
        self.apply_tree(source, output, label="methylation")
        after = next(tree.iter_call_rows(str(output)))
        self.assertEqual({name: after[name] for name in HEADER}, legacy)
        for path in [source, output]:
            with self.subTest(path=path.name):
                rows = validation.read_calls(str(path))
                stats = validation.beta_stats(rows, list(rows), {("chr1", 2): 0.75})
                self.assertEqual(stats["n"], 1)
                self.assertEqual(stats["mae"], 0.0)
                comparison, stdout = self.run_report("compare_snp.py", calls_override=path)
                self.assertEqual(comparison["comp_beta"][2], (0.75, 20))
                self.assertEqual(comparison["comp_raw_beta"][2], (0.75, 20))
                self.assertFalse(comparison["has_genotypes"])
                self.assertNotIn("genotype-aware", stdout)
                weakspots, _ = self.run_report("rastair_weakspots.py", calls_override=path)
                self.assertEqual(weakspots["taps_beta"][2], 0.75)


if __name__ == "__main__":
    unittest.main()
