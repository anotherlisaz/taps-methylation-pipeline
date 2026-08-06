#!/usr/bin/env python3
"""
TAPS methylation caller с SNP-фильтрацией через комплементарную strand.

Логика TAPS на CpG (Watson C, Crick G):
  Watson-риды: C = unmethylated, T = methylated (mC->T конверсия)
  Crick-риды:  g = unmethylated, a = methylated  (mC->T на opposite strand)

SNP-различение через комплементарную strand:
  - на Watson C-позиции смотрим Crick-риды (lowercase g/a)
  - если есть g (комплемент сохранён) → метилирование
  - если только a, без g → C→T SNP
"""

import argparse
import gzip
import sys
import pysam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-I", "--bam", required=True)
    ap.add_argument("-G", "--ref", required=True)
    ap.add_argument("-O", "--out", required=True)
    ap.add_argument("--min-cov", type=int, default=5)
    ap.add_argument("-BQ", "--min-bq", type=int, default=10)
    ap.add_argument("-MQ", "--min-mq", type=int, default=20)
    ap.add_argument("--contig", default=None,
                    help="Process only one contig (for testing)")
    ap.add_argument("--snp-min-cov", type=int, default=3,
                    help="Min opposite-strand coverage for SNP call")
    ap.add_argument("--snp-g-fraction", type=float, default=0.1,
                    help="If G/(G+A) on opposite >= this, call methylation")
    args = ap.parse_args()

    # ===== Открытие файлов с проверками =====
    try:
        bam = pysam.AlignmentFile(args.bam, "rb")
    except Exception as e:
        sys.exit(f"FATAL: Cannot open BAM: {e}")

    if not bam.has_index():
        sys.exit(f"FATAL: BAM has no index. Run: samtools index {args.bam}")

    try:
        fa = pysam.FastaFile(args.ref)
    except Exception as e:
        sys.exit(f"FATAL: Cannot open FASTA: {e}")

    # ===== Проверка совпадения контигов =====
    bam_ctgs = set(bam.references)
    fa_ctgs = set(fa.references)
    common = bam_ctgs & fa_ctgs

    print(f"[info] BAM contigs: {len(bam_ctgs)}, FASTA contigs: {len(fa_ctgs)}, "
          f"common: {len(common)}", file=sys.stderr)

    if not common:
        sys.exit(f"FATAL: NO common contigs between BAM and FASTA!\n"
                 f"  BAM first 3: {list(bam_ctgs)[:3]}\n"
                 f"  FASTA first 3: {list(fa_ctgs)[:3]}")

    if args.contig:
        if args.contig not in common:
            sys.exit(f"FATAL: contig {args.contig} not in both BAM and FASTA")
        contigs_to_process = [args.contig]
    else:
        contigs_to_process = [c for c in bam.references if c in common]

    # ===== Основной цикл =====
    out = gzip.open(args.out, "wt")
    out.write("chrom\tpos\tstrand\tmC\tunmC\tcov\tbeta\tcomp_G\tcomp_A\tcall\n")

    total_written = 0

    for contig in contigs_to_process:
        try:
            seq = fa.fetch(contig).upper()
        except Exception as e:
            print(f"[warn] skip {contig}: {e}", file=sys.stderr)
            continue

        ctg_len = len(seq)
        written_here = 0

        for pcol in bam.pileup(contig=contig,
                               min_base_quality=args.min_bq,
                               min_mapping_quality=args.min_mq,
                               ignore_overlaps=False,
                               flag_filter=1540,
                               truncate=True):
            p = pcol.reference_pos
            if p + 1 >= ctg_len or p < 1:
                continue

            ref_here = seq[p]
            ref_next = seq[p + 1]
            ref_prev = seq[p - 1]

            # ----- CpG на Watson: C на p, G на p+1 -----
            if ref_here == "C" and ref_next == "G":
                strand_role = "+"
                try:
                    bases = pcol.get_query_sequences(
                        mark_matches=False, mark_ends=False, add_indels=False)
                except Exception:
                    continue

                # Watson-риды (Uppercase): C/T = основной сигнал
                unmC   = sum(1 for b in bases if b == "C")
                modC   = sum(1 for b in bases if b == "T")
                # Crick-риды (lowercase): для SNP-проверки
                comp_G = sum(1 for b in bases if b == "g")
                comp_A = sum(1 for b in bases if b == "a")

            # ----- CpG на Crick: G на p, C на p-1 -----
            elif ref_here == "G" and ref_prev == "C":
                strand_role = "-"
                try:
                    bases = pcol.get_query_sequences(
                        mark_matches=False, mark_ends=False, add_indels=False)
                except Exception:
                    continue

                # Crick-риды (lowercase): g/a = основной сигнал
                unmC   = sum(1 for b in bases if b == "g")
                modC   = sum(1 for b in bases if b == "a")
                # Watson-риды (Uppercase): для SNP-проверки
                comp_G = sum(1 for b in bases if b == "C")  # ref C → reads C
                comp_A = sum(1 for b in bases if b == "T")  # ref C → reads T (mod)
            else:
                continue

            cov = modC + unmC
            if cov < args.min_cov:
                continue

            # ----- Классификация через opposite strand -----
            comp_cov = comp_G + comp_A
            if comp_cov < args.snp_min_cov:
                call = "uncertain"
            elif comp_G / comp_cov >= args.snp_g_fraction:
                call = "methylation"
            else:
                call = "SNP"

            beta = modC / cov
            out.write(f"{contig}\t{p+1}\t{strand_role}\t"
                      f"{modC}\t{unmC}\t{cov}\t{beta:.4f}\t"
                      f"{comp_G}\t{comp_A}\t{call}\n")
            written_here += 1

        total_written += written_here
        print(f"[info] {contig}: {written_here:,} CpG written",
              file=sys.stderr)

    out.close()
    bam.close()
    fa.close()
    print(f"[done] total {total_written:,} CpG written to {args.out}",
          file=sys.stderr)


if __name__ == "__main__":
    main()