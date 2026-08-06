#!/usr/bin/env python3
"""
TAPS methylation caller с SNP-фильтрацией через комплементарную strand.
(Исправленная версия taps_caller.py — см. ВАЖНОЕ про ориентацию ниже.)

GENOTYPE-AWARE вариант: опция --snps <file> применяет варианты к референсу В ПАМЯТИ
перед поиском CpG-контекста. Лечит DROPOUT по de-novo CpG (CpG, которые SNP СОЗДАЁТ и
которых нет в исходном референсе): orientation-каунтер берёт контекст из FASTA, поэтому
без патча такие сайты не видит вовсе. Файл вариантов = truth_snps.tsv (для потолка) либо
набор ВЫЗВАННЫХ вариантов (rastair/bcftools) для реального two-pass. Координаты должны
совпадать с референсом, к которому выровнен BAM (тут — полный chr19, NC_000019.10).

Логика TAPS на CpG (Watson C на p, Crick G на p+1; метилирование симметрично):
  Watson-риды (UPPERCASE): C = unmethylated, T = methylated (mC->T) ИЛИ C>T SNP
  Crick-риды  (lowercase): g = unmethylated, a = methylated (mC->T на opposite) ИЛИ G>A SNP

SNP-различение через комплементарную strand:
  На Watson C-конверсия (C->T) НЕОТЛИЧИМА от C>T SNP по самой Watson-цепи.
  Спрашиваем Crick-риды в ТОЙ ЖЕ колонке p:
    - 'c' (комплемент/реальный C сохранён на дуплексе) -> метилирование
    - 't' (генотип T:A) -> C>T SNP
  Симметрично на Crick CpG (ref G на p): смотрим Watson-риды -> 'G' (метил.) vs 'A' (G>A SNP).

ВАЖНО про ориентацию (это чинит баг исходного скрипта):
  pysam.PileupColumn.get_query_sequences() возвращает базы в FORWARD-REFERENCE
  ориентации (BAM SEQ всегда forward-oriented), reverse-риды лишь в нижнем регистре.
  Поэтому дискриминатор на CpG-C это 'c'/'t', а НЕ 'g'/'a'; на CpG-G это 'G'/'A',
  а НЕ 'C'/'T'. Проверено эмпирически (pysam 0.24.0):
      pos C, methyl  -> ['T','c']      pos C, C>T SNP -> ['T','t']
      pos G, methyl  -> ['G','a']
  Старый код считал на C-колонке 'g'/'a' (которых там почти нет) => comp_cov~0 =>
  call='uncertain' почти везде, т.е. SNP-фильтр был тихим no-op.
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
                    help="Min opposite-strand coverage for a confident SNP/methyl call")
    ap.add_argument("--snp-g-fraction", type=float, default=0.1,
                    help="If ref-allele fraction on the opposite strand "
                         "(comp_ref/(comp_ref+comp_alt)) >= this, call methylation; "
                         "else call SNP")
    ap.add_argument("--snps", default=None,
                    help="TSV вариантов (как truth_snps.tsv: tab, шапка, колонки "
                         "chrom@2 pos@3 ref@4 alt@5). Применяются к референсу в памяти, "
                         "чтобы видеть de-novo CpG. Без опции — поведение как у обычного "
                         "compstrand (контекст из исходного референса).")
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

    # ===== Загрузка вариантов (genotype-correction) =====
    snps_by_contig = {}
    if args.snps:
        opener = gzip.open if args.snps.endswith(".gz") else open
        with opener(args.snps, "rt") as fh:
            next(fh, None)  # шапка
            for ln in fh:
                f = ln.rstrip("\n").split("\t")
                if len(f) < 6:
                    continue
                try:
                    chrom_s, pos_s, ref_b, alt_b = f[2], int(f[3]), f[4].upper(), f[5].upper()
                except (ValueError, IndexError):
                    continue
                if len(ref_b) == 1 and len(alt_b) == 1:  # только SNV (не indel)
                    snps_by_contig.setdefault(chrom_s, []).append((pos_s, ref_b, alt_b))
        print(f"[info] загружено вариантов: "
              f"{sum(len(v) for v in snps_by_contig.values())} "
              f"в {len(snps_by_contig)} контигах", file=sys.stderr)

    # ===== Основной цикл =====
    out = gzip.open(args.out, "wt")
    out.write("chrom\tpos\tstrand\tmC\tunmC\tcov\tbeta\tcomp_ref\tcomp_alt\tcall\n")

    total_written = 0

    for contig in contigs_to_process:
        try:
            seq = fa.fetch(contig).upper()
        except Exception as e:
            print(f"[warn] skip {contig}: {e}", file=sys.stderr)
            continue

        ctg_len = len(seq)

        # --- genotype-correction: применяем варианты к референсу в памяти ---
        if snps_by_contig.get(contig):
            s = list(seq)
            applied = ref_ok = ref_bad = 0
            for pos1, ref_b, alt_b in snps_by_contig[contig]:
                o = pos1 - 1  # 0-based
                if not (0 <= o < ctg_len):
                    continue
                # защитная проверка системы координат: исходная база ДОЛЖНА == ref варианта
                if s[o] == ref_b:
                    ref_ok += 1
                else:
                    ref_bad += 1
                s[o] = alt_b
                applied += 1
            seq = "".join(s)
            print(f"[info] {contig}: применено {applied} вариантов "
                  f"(ref совпал {ref_ok}, НЕ совпал {ref_bad})", file=sys.stderr)
            if applied and ref_bad > applied * 0.5:
                print(f"[ВНИМАНИЕ] у >50% вариантов ref не совпал с FASTA — вероятно "
                      f"РАЗНЫЕ системы координат у --snps и --ref!", file=sys.stderr)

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

                # Watson-риды (UPPERCASE): основной сигнал метилирования
                unmC     = sum(1 for b in bases if b == "C")
                modC     = sum(1 for b in bases if b == "T")
                # Crick-риды (lowercase) В ТОЙ ЖЕ колонке: SNP-дискриминатор
                comp_ref = sum(1 for b in bases if b == "c")   # реальный C -> метилирование
                comp_alt = sum(1 for b in bases if b == "t")   # C>T SNP

            # ----- CpG на Crick: G на p, C на p-1 -----
            elif ref_here == "G" and ref_prev == "C":
                strand_role = "-"
                try:
                    bases = pcol.get_query_sequences(
                        mark_matches=False, mark_ends=False, add_indels=False)
                except Exception:
                    continue

                # Crick-риды (lowercase): основной сигнал метилирования
                unmC     = sum(1 for b in bases if b == "g")
                modC     = sum(1 for b in bases if b == "a")
                # Watson-риды (UPPERCASE) В ТОЙ ЖЕ колонке: SNP-дискриминатор
                comp_ref = sum(1 for b in bases if b == "G")   # реальный G -> метилирование
                comp_alt = sum(1 for b in bases if b == "A")   # G>A SNP
            else:
                continue

            cov = modC + unmC
            if cov < args.min_cov:
                continue

            # ----- Классификация через opposite strand -----
            comp_cov = comp_ref + comp_alt
            if comp_cov < args.snp_min_cov:
                call = "uncertain"
            elif comp_ref / comp_cov >= args.snp_g_fraction:
                call = "methylation"
            else:
                call = "SNP"

            beta = modC / cov
            out.write(f"{contig}\t{p+1}\t{strand_role}\t"
                      f"{modC}\t{unmC}\t{cov}\t{beta:.4f}\t"
                      f"{comp_ref}\t{comp_alt}\t{call}\n")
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
