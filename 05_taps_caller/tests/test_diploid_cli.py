"""Black-box diploid TAPS caller regressions using tiny, indexed BAMs.

Run with ``python -m unittest discover -s 05_taps_caller/tests`` in an
environment containing pysam. No caller implementation is imported: fixtures
encode known alleles, molecule origins and CpG contexts, and assertions inspect
the actual command-line output.
"""

from __future__ import annotations

import csv
import gzip
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pysam


CALLER_DIR = Path(__file__).resolve().parents[1]
ENTRY_POINTS = (
    "taps_caller_compstrand.py", "taps_caller.py", "taps_caller_compstrand_gt.py",
)
EXPECTED_COLUMNS = [
    "chrom", "pos", "strand", "mC", "unmC", "cov", "beta",
    "comp_ref", "comp_alt", "call", "genotype", "gt_quality",
    "alt_fraction", "beta_raw", "beta_status", "gt_status",
    "gt_model_pvalue", "comp_other",
]
CHROM = "tiny"
REFERENCE = "A" * 40 + "CG" + "A" * 118
TARGET = {"+": 40, "-": 41}  # BAM coordinates, zero-based.
REF_BASE = {"+": "C", "-": "G"}
ALT_BASE = {"+": "T", "-": "A"}
NEIGHBOUR = {"+": 41, "-": 40}


class DiploidCallerCLI(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="taps-cli-test-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.reference = self.directory / "reference.fa"
        self.reference.write_text(f">{CHROM}\n{REFERENCE}\n")
        pysam.faidx(str(self.reference))
        self.invocations = 0

    def read(
        self, name, origin, changes=None, *, span=(20, 80), paired=False,
        read2=False, reverse=None, mate_start=None, xg=None, read_group=None,
    ):
        """BAM SEQ is reference-oriented even for reverse alignments.

        Directional R1 and R2 from one original strand have opposite alignment
        orientations: original Crick is ``is_reverse XOR is_read2``.
        """
        start, end = span
        sequence = list(REFERENCE[start:end])
        for position, base in (changes or {}).items():
            if start <= position < end:
                sequence[position - start] = base
        if reverse is None:
            reverse = (origin == "-") ^ read2
        segment = pysam.AlignedSegment()
        segment.query_name = name
        segment.query_sequence = "".join(sequence)
        segment.flag = 16 if reverse else 0
        if paired:
            segment.flag |= 1 | 2 | (128 if read2 else 64)
            if not reverse:
                segment.flag |= 32
            segment.next_reference_id = 0
            segment.next_reference_start = start if mate_start is None else mate_start
        segment.reference_id = 0
        segment.reference_start = start
        segment.mapping_quality = 60
        segment.cigartuples = [(0, end - start)]
        segment.query_qualities = pysam.qualitystring_to_array("I" * (end - start))
        if xg is not None:
            segment.set_tag("XG", xg)
        if read_group is not None:
            segment.set_tag("RG", read_group)
        return segment

    def pair(
        self, name, origin, changes, *, second_changes=None,
        first_span=(20, 80), second_span=(25, 85),
    ):
        first = self.read(
            name, origin, changes, paired=True, span=first_span,
            mate_start=second_span[0],
        )
        second = self.read(
            name, origin, changes if second_changes is None else second_changes,
            paired=True, read2=True, span=second_span,
            mate_start=first_span[0],
        )
        length = max(first_span[1], second_span[1]) - min(first_span[0], second_span[0])
        first.template_length = length if first_span[0] <= second_span[0] else -length
        second.template_length = -first.template_length
        return [first, second]

    def context_indel_read(self, name, strand, indel):
        """Retain the focal base but delete its neighbor or split C/G by I."""
        read = self.read(name, strand, {TARGET[strand]: ALT_BASE[strand]})
        sequence = read.query_sequence
        if indel == "deletion":
            offset = NEIGHBOUR[strand] - read.reference_start
            read.query_sequence = sequence[:offset] + sequence[offset + 1:]
            read.cigartuples = [(0, offset), (2, 1), (0, len(sequence) - offset - 1)]
        elif indel == "insertion":
            offset = min(TARGET[strand], NEIGHBOUR[strand]) + 1 - read.reference_start
            read.query_sequence = sequence[:offset] + "A" + sequence[offset:]
            read.cigartuples = [(0, offset), (1, 1), (0, len(sequence) - offset)]
        else:
            raise ValueError(f"Unknown fixture indel: {indel}")
        # Assigning SEQ clears QUAL in pysam; restore the Q40 evidence.
        read.query_qualities = pysam.qualitystring_to_array("I" * len(read.query_sequence))
        return read

    def pileup_reads(
        self, *, strand="+", methylated=5, unmethylated=5,
        opposite_ref=5, opposite_alt=5, opposite_other=0, paired=False,
    ):
        reads = []
        opposite_origin = "-" if strand == "+" else "+"
        groups = [
            ("methylated", methylated, strand, ALT_BASE[strand]),
            ("unmethylated", unmethylated, strand, REF_BASE[strand]),
            ("opposite_ref", opposite_ref, opposite_origin, REF_BASE[strand]),
            ("opposite_alt", opposite_alt, opposite_origin, ALT_BASE[strand]),
            ("opposite_other", opposite_other, opposite_origin,
             "A" if strand == "+" else "T"),
        ]
        for label, count, origin, base in groups:
            for index in range(count):
                name = f"{label}_{index}"
                changes = {TARGET[strand]: base}
                if paired:
                    reads.extend(self.pair(name, origin, changes))
                else:
                    reads.append(self.read(name, origin, changes))
        return reads

    def run_caller(
        self, reads, entry_point=ENTRY_POINTS[0], *, extra_args=(), expected_error_words=(),
    ):
        self.invocations += 1
        bam = self.directory / f"reads_{self.invocations}.bam"
        output = self.directory / f"calls_{self.invocations}.tsv.gz"
        header = {
            "HD": {"VN": "1.6", "SO": "coordinate"},
            "SQ": [{"SN": CHROM, "LN": len(REFERENCE)}],
            "RG": [{"ID": "rg1", "SM": "sample"}, {"ID": "rg2", "SM": "sample"}],
        }
        with pysam.AlignmentFile(str(bam), "wb", header=header) as handle:
            for read in sorted(
                reads, key=lambda read: (read.reference_id, read.reference_start,
                                        read.query_name, read.flag)
            ):
                handle.write(read)
        pysam.index(str(bam))
        command = [
            sys.executable, str(CALLER_DIR / entry_point),
            "-I", str(bam), "-G", str(self.reference), "-O", str(output),
        ]
        command.extend(extra_args)
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        if expected_error_words:
            self.assertNotEqual(result.returncode, 0, "Invalid diploid arguments were accepted")
            for word in expected_error_words:
                self.assertIn(word.lower(), result.stderr.lower(), result.stderr)
            return result
        self.assertEqual(
            result.returncode, 0,
            f"{entry_point} failed:\n{result.stdout}\n{result.stderr}",
        )
        with gzip.open(output, "rt") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            self.assertEqual(reader.fieldnames, EXPECTED_COLUMNS)
            rows = {}
            for row in reader:
                key = (row["chrom"], int(row["pos"]), row["strand"])
                self.assertNotIn(key, rows, f"Duplicate output locus: {key}")
                rows[key] = row
        return rows

    def site(self, rows, strand="+"):
        key = (CHROM, TARGET[strand] + 1, strand)
        self.assertIn(key, rows, f"Expected covered CpG {key} in {rows}")
        return rows[key]

    def assert_counts(self, row, methylated, unmethylated, ref, alt, other=0):
        self.assertEqual(int(row["mC"]), methylated)
        self.assertEqual(int(row["unmC"]), unmethylated)
        self.assertEqual(int(row["cov"]), methylated + unmethylated)
        self.assertEqual(int(row["comp_ref"]), ref)
        self.assertEqual(int(row["comp_alt"]), alt)
        self.assertEqual(int(row["comp_other"]), other)

    def assert_call(self, row, genotype, call, raw_beta, beta):
        self.assertEqual(row["genotype"], genotype)
        self.assertEqual(row["call"], call)
        self.assertAlmostEqual(float(row["beta_raw"]), raw_beta, places=4)
        if beta is None:
            self.assertTrue(math.isnan(float(row["beta"])), row)
        else:
            self.assertAlmostEqual(float(row["beta"]), beta, places=4)
        self.assertTrue(row["beta_status"], "Methylation status must be explicit")
        self.assertTrue(row["gt_status"], "Genotype status must be explicit")
        if genotype != "./.":
            self.assertGreaterEqual(float(row["gt_quality"]), 20.0)
            self.assertTrue(0 <= float(row["gt_model_pvalue"]) <= 1)

    def test_ct_heterozygote_corrects_raw_beta(self):
        for methylated, expected_beta in [(5, 0.0), (8, 0.6), (10, 1.0)]:
            with self.subTest(methylated=methylated):
                row = self.site(self.run_caller(self.pileup_reads(
                    methylated=methylated, unmethylated=10 - methylated,
                )))
                self.assert_counts(row, methylated, 10 - methylated, 5, 5)
                self.assert_call(row, "C/T", "SNP", methylated / 10, expected_beta)
                self.assertAlmostEqual(float(row["alt_fraction"]), 0.5)

    def test_ga_heterozygote_is_symmetric(self):
        for methylated, expected_beta in [(5, 0.0), (8, 0.6), (10, 1.0)]:
            with self.subTest(methylated=methylated):
                row = self.site(self.run_caller(self.pileup_reads(
                    strand="-", methylated=methylated, unmethylated=10 - methylated,
                )), "-")
                self.assert_counts(row, methylated, 10 - methylated, 5, 5)
                self.assert_call(row, "G/A", "SNP", methylated / 10, expected_beta)

    def test_fully_methylated_homozygous_reference_is_not_a_snp(self):
        for strand, genotype in [("+", "C/C"), ("-", "G/G")]:
            with self.subTest(strand=strand):
                row = self.site(self.run_caller(self.pileup_reads(
                    strand=strand, methylated=10, unmethylated=0,
                    opposite_ref=10, opposite_alt=0,
                )), strand)
                self.assert_counts(row, 10, 0, 10, 0)
                self.assert_call(row, genotype, "methylation", 1.0, 1.0)

    def test_homozygous_alternate_has_no_methylation_estimate(self):
        for strand, genotype in [("+", "T/T"), ("-", "A/A")]:
            with self.subTest(strand=strand):
                row = self.site(self.run_caller(self.pileup_reads(
                    strand=strand, methylated=10, unmethylated=0,
                    opposite_ref=0, opposite_alt=10,
                )), strand)
                self.assert_counts(row, 10, 0, 0, 10)
                self.assert_call(row, genotype, "SNP", 1.0, None)

    def test_default_requires_ten_opposite_molecules(self):
        row = self.site(self.run_caller(self.pileup_reads(
            methylated=8, unmethylated=2, opposite_ref=9, opposite_alt=0,
        )))
        self.assert_counts(row, 8, 2, 9, 0)
        self.assert_call(row, "./.", "uncertain", 0.8, None)

    def test_default_rejects_genotype_quality_below_twenty(self):
        row = self.site(self.run_caller(self.pileup_reads(opposite_ref=9, opposite_alt=1)))
        self.assert_call(row, "./.", "uncertain", 0.5, None)
        self.assertLess(float(row["gt_quality"]), 20.0)

    def test_high_depth_incompatible_allele_fractions_are_unresolved(self):
        # Ten percent alt is far above Q40 sequencing noise, and 25% alt is
        # not a balanced diploid heterozygote at this depth.
        for opposite_ref, opposite_alt in [(90, 10), (75, 25)]:
            with self.subTest(ref=opposite_ref, alt=opposite_alt):
                row = self.site(self.run_caller(self.pileup_reads(
                    opposite_ref=opposite_ref, opposite_alt=opposite_alt,
                )))
                self.assert_counts(row, 5, 5, opposite_ref, opposite_alt)
                self.assert_call(row, "./.", "uncertain", 0.5, None)

    def test_third_bases_prevent_a_biallelic_call(self):
        for strand in ["+", "-"]:
            with self.subTest(strand=strand):
                row = self.site(self.run_caller(self.pileup_reads(
                    strand=strand, opposite_ref=10, opposite_alt=0, opposite_other=10,
                )), strand)
                self.assert_counts(row, 5, 5, 10, 0, 10)
                self.assert_call(row, "./.", "uncertain", 0.5, None)

    def test_read2_keeps_its_original_strand_when_read1_does_not_cover_cpg(self):
        for strand, genotype in [("+", "C/C"), ("-", "G/G")]:
            with self.subTest(strand=strand):
                reads = self.pileup_reads(
                    strand=strand, methylated=0, unmethylated=0,
                    opposite_ref=10, opposite_alt=0,
                )
                for index in range(10):
                    reads.extend(self.pair(
                        f"r2_only_{index}", strand,
                        {TARGET[strand]: ALT_BASE[strand]},
                        first_span=(0, 10) if strand == "+" else (75, 85),
                        second_span=(30, 70),
                    ))
                row = self.site(self.run_caller(reads), strand)
                self.assert_counts(row, 10, 0, 10, 0)
                self.assert_call(row, genotype, "methylation", 1.0, 1.0)

    def test_overlapping_mates_count_once_on_both_original_strands(self):
        for strand, genotype in [("+", "C/T"), ("-", "G/A")]:
            with self.subTest(strand=strand):
                row = self.site(self.run_caller(self.pileup_reads(
                    strand=strand, methylated=8, unmethylated=2, paired=True,
                )), strand)
                self.assert_counts(row, 8, 2, 5, 5)
                self.assert_call(row, genotype, "SNP", 0.8, 0.6)

    def test_overlapping_mates_cannot_inflate_genotype_coverage(self):
        reads = self.pileup_reads(opposite_ref=0, opposite_alt=0)
        for index in range(5):
            reads.extend(self.pair(f"opposite_pair_{index}", "-", {40: "C"}))
        row = self.site(self.run_caller(reads))
        self.assert_counts(row, 5, 5, 5, 0)
        self.assert_call(row, "./.", "uncertain", 0.5, None)

    def test_high_quality_discordant_mates_are_dropped(self):
        reads = self.pileup_reads(opposite_ref=10, opposite_alt=0)
        for origin, name in [("+", "discordant_methylation"), ("-", "discordant_genotype")]:
            reads.extend(self.pair(name, origin, {40: "C"}, second_changes={40: "T"}))
        row = self.site(self.run_caller(reads))
        self.assert_counts(row, 5, 5, 10, 0)
        self.assert_call(row, "C/C", "methylation", 0.5, 0.5)

    def test_neighbour_snp_excludes_only_invalid_methylation_contexts(self):
        for strand in ["+", "-"]:
            with self.subTest(strand=strand):
                reads = self.pileup_reads(strand=strand, opposite_ref=10, opposite_alt=0)
                for index in range(10):
                    reads.append(self.read(
                        f"broken_cpg_{index}", strand,
                        {TARGET[strand]: ALT_BASE[strand],
                         NEIGHBOUR[strand]: "A" if strand == "+" else "T"},
                    ))
                row = self.site(self.run_caller(reads), strand)
                self.assert_counts(row, 5, 5, 10, 0)
                self.assertAlmostEqual(float(row["beta_raw"]), 0.5)
                # Complex contexts may conservatively suppress corrected beta.
                # Their excluded reads must never change the raw CpG counts.

    def test_cpg_neighbour_must_be_covered_in_the_same_read(self):
        for strand in ["+", "-"]:
            with self.subTest(strand=strand):
                reads = self.pileup_reads(strand=strand, opposite_ref=10, opposite_alt=0)
                for index in range(10):
                    reads.append(self.read(
                        f"missing_neighbour_{index}", strand,
                        {TARGET[strand]: ALT_BASE[strand]},
                        span=(20, 41) if strand == "+" else (41, 80),
                    ))
                row = self.site(self.run_caller(reads), strand)
                self.assert_counts(row, 5, 5, 10, 0)
                self.assertAlmostEqual(float(row["beta_raw"]), 0.5)

    def test_linked_context_indels_suppress_heterozygote_beta(self):
        for strand, genotype in [("+", "C/T"), ("-", "G/A")]:
            for indel in ["deletion", "insertion"]:
                with self.subTest(strand=strand, indel=indel):
                    # The 10 REF-allele molecules have intact CpG context:
                    # seven are modified, three are unmodified. All 10 ALT-
                    # allele molecules instead carry a linked context indel.
                    # The opposite strand establishes a balanced genotype.
                    reads = self.pileup_reads(
                        strand=strand, methylated=7, unmethylated=3,
                        opposite_ref=10, opposite_alt=10,
                    )
                    for index in range(10):
                        reads.append(self.context_indel_read(
                            f"linked_alt_indel_{index}", strand, indel,
                        ))
                    row = self.site(self.run_caller(reads), strand)
                    self.assert_counts(row, 7, 3, 10, 10)
                    # Raw 0.7 is measured only on the intact REF haplotype.
                    # Applying the global 0.5 ALT fraction would falsely
                    # report 0.4. Observed complex context must block beta.
                    self.assert_call(row, genotype, "SNP", 0.7, None)

    def test_read_ends_do_not_count_as_observed_complex_context(self):
        for strand, genotype in [("+", "C/T"), ("-", "G/A")]:
            with self.subTest(strand=strand):
                # Retained evidence is balanced: five ALT molecules plus
                # five REF molecules, of which two are modified and three
                # unmodified. This gives raw 0.7 and REF-allele beta 0.4.
                reads = self.pileup_reads(
                    strand=strand, methylated=7, unmethylated=3,
                    opposite_ref=10, opposite_alt=10,
                )
                for base in [REF_BASE[strand], ALT_BASE[strand]]:
                    for index in range(5):
                        reads.append(self.read(
                            f"read_end_{base}_{index}", strand,
                            {TARGET[strand]: base},
                            span=(20, 41) if strand == "+" else (41, 80),
                        ))
                row = self.site(self.run_caller(reads), strand)
                self.assert_counts(row, 7, 3, 10, 10)
                self.assert_call(row, genotype, "SNP", 0.7, 0.4)

    def test_low_quality_neighbour_does_not_count_as_observed_complex_context(self):
        for strand, genotype in [("+", "C/T"), ("-", "G/A")]:
            with self.subTest(strand=strand):
                # As in the read-end control, both the retained molecules
                # and the extra unavailable-neighbor observations contain
                # both alleles. Unknown context must not become an indel.
                reads = self.pileup_reads(
                    strand=strand, methylated=7, unmethylated=3,
                    opposite_ref=10, opposite_alt=10,
                )
                for base in [REF_BASE[strand], ALT_BASE[strand]]:
                    for index in range(5):
                        read = self.read(
                            f"low_quality_neighbour_{base}_{index}", strand,
                            {TARGET[strand]: base,
                             NEIGHBOUR[strand]: "A" if strand == "+" else "T"},
                        )
                        qualities = read.query_qualities
                        qualities[NEIGHBOUR[strand] - read.reference_start] = 10
                        read.query_qualities = qualities
                        reads.append(read)
                row = self.site(self.run_caller(reads), strand)
                self.assert_counts(row, 7, 3, 10, 10)
                self.assert_call(row, genotype, "SNP", 0.7, 0.4)

    def test_no_site_when_every_methylation_read_has_a_broken_cpg(self):
        for strand in ["+", "-"]:
            with self.subTest(strand=strand):
                reads = self.pileup_reads(
                    strand=strand, methylated=0, unmethylated=0,
                    opposite_ref=10, opposite_alt=0,
                )
                for index in range(10):
                    reads.append(self.read(
                        f"broken_cpg_{index}", strand,
                        {TARGET[strand]: ALT_BASE[strand], NEIGHBOUR[strand]: "A"},
                    ))
                rows = self.run_caller(reads)
                self.assertNotIn((CHROM, TARGET[strand] + 1, strand), rows)

    def test_bismark_xg_tags_override_alignment_orientation(self):
        for strand, genotype in [("+", "C/T"), ("-", "G/A")]:
            with self.subTest(strand=strand):
                reads = self.pileup_reads(strand=strand, methylated=8, unmethylated=2)
                for read in reads:
                    original_reverse = read.is_reverse
                    read.set_tag("XG", "GA" if original_reverse else "CT")
                    read.is_reverse = not original_reverse
                row = self.site(self.run_caller(reads), strand)
                self.assert_counts(row, 8, 2, 5, 5)
                self.assert_call(row, genotype, "SNP", 0.8, 0.6)

    def test_matching_query_names_in_different_read_groups_are_distinct(self):
        reads = self.pileup_reads(opposite_ref=0, opposite_alt=0)
        for read_group in ["rg1", "rg2"]:
            for index in range(5):
                reads.append(self.read(
                    f"same_name_{index}", "-", {40: "C"}, read_group=read_group,
                ))
        row = self.site(self.run_caller(reads))
        self.assert_counts(row, 5, 5, 10, 0)
        self.assert_call(row, "C/C", "methylation", 0.5, 0.5)

    def test_all_entry_points_share_the_diploid_default(self):
        for strand, genotype in [("+", "C/T"), ("-", "G/A")]:
            with self.subTest(strand=strand):
                reads = self.pileup_reads(strand=strand, methylated=8, unmethylated=2)
                results = [self.run_caller(reads, entry) for entry in ENTRY_POINTS]
                self.assertEqual(results[0], results[1])
                self.assertEqual(results[0], results[2])
                self.assert_call(self.site(results[0], strand), genotype, "SNP", 0.8, 0.6)

    def test_legacy_preserves_compstrand_classification_and_raw_beta(self):
        # Original compstrand default: ref fraction >= 0.1 means methylation,
        # even when the opposite strand is a 50/50 ref/alt heterozygote.
        for strand in ["+", "-"]:
            with self.subTest(strand=strand):
                row = self.site(self.run_caller(
                    self.pileup_reads(strand=strand, methylated=8, unmethylated=2),
                    extra_args=("--genotype-mode", "legacy"),
                ), strand)
                self.assert_counts(row, 8, 2, 5, 5)
                self.assert_call(row, "./.", "methylation", 0.8, 0.8)
                self.assertEqual(row["gt_status"], "legacy")

    def test_diploid_rejects_legacy_snp_fraction_option(self):
        self.run_caller(
            self.pileup_reads(), extra_args=("--snp-g-fraction", "0.1"),
            expected_error_words=("--snp-g-fraction", "legacy"),
        )

    def test_diploid_rejects_fixed_reference_snp_patch(self):
        variants = self.directory / "fixed_context.tsv"
        variants.write_text(
            "id\tsample\tchrom\tpos\tref\talt\n"
            f"v1\tsample\t{CHROM}\t41\tC\tT\n"
        )
        self.run_caller(
            self.pileup_reads(), entry_point="taps_caller_compstrand_gt.py",
            extra_args=("--snps", str(variants)),
            expected_error_words=("--snps", "heterozygote", "legacy"),
        )

    def test_reaching_max_depth_suppresses_genotype_and_corrected_beta(self):
        for strand in ["+", "-"]:
            with self.subTest(strand=strand):
                # Exactly 20 reads reach the cap. Enough own-strand evidence
                # remains for raw beta, but truncation cannot be ruled out.
                row = self.site(self.run_caller(
                    self.pileup_reads(strand=strand, methylated=8, unmethylated=2),
                    extra_args=("--max-depth", "20"),
                ), strand)
                self.assert_counts(row, 8, 2, 5, 5)
                self.assert_call(row, "./.", "uncertain", 0.8, None)
                self.assertIn("depth", row["gt_status"])


if __name__ == "__main__":
    unittest.main()
