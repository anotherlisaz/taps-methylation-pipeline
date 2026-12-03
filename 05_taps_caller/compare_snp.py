#!/usr/bin/env python3
"""Сравнение ДВУХ интегрированных TAPS-каллеров — только по выходным файлам (BAM не нужен):

  Метод A  = bsbolt-adapt + compstrand
             bwa mem -> orientation-β (метилирование) + SNP-фильтр по комплементарной
             цепи (наш taps_caller_compstrand.py). Файл: taps_compstrand.tsv.gz
             (колонка beta = метилирование, колонка call = methylation/SNP/uncertain).
  Метод B  = rastair  (нативный: выравнивание + метилирование + генотипирование).
             Файл: rastair_bwa.bed.gz.

Оси сравнения против truth симуляции:
  A. Точность β (метилирование), cov>=4. У Метода A SNP-сайты ИСКЛЮЧЕНЫ (их и убирает
     фильтр); для контраста показан "raw bsbolt-adapt" без фильтра.
  B. Детекция SNP (precision / recall против truth C>T/G>A), отдельно по подмножеству на CpG.
  C. Dropout: truth-CpG, которые метод не вызвал вообще (ключевая ось — SNP-созданные CpG).
  D. Ловушка ложного метилирования на C>T/G>A-SNP, сидящих на CpG.

Usage:
  compare_snp.py REF truth_cpg.tsv truth_snps.tsv taps_compstrand.tsv.gz rastair.bed.gz
"""
import sys, gzip, math, bisect
from collections import defaultdict, Counter
import pysam
from taps_snp_tree import (iter_call_rows, methylation_denominator,
                           rastair_methylation_denominator)

REF, TRUTH, SNPS, COMP, RAST = sys.argv[1:6]
MIN_COV = 4
TOL = 1  # допуск ±1bp при сопоставлении SNP-позиций (разные конвенции координат)

def op(p):
    with (gzip.open(p, "rt") if p.endswith(".gz") else open(p)) as fh:
        yield from fh

# ------------------------------------------------------------------ truth CpG β
truth = {}; chrom = None
with open(TRUTH) as fh:
    next(fh)
    for ln in fh:
        f = ln.rstrip("\n").split("\t")
        if len(f) < 6 or f[5] != "CpG": continue
        chrom = f[2]; truth[int(f[3])] = float(f[4])
print(f"truth CpGs: {len(truth)} on {chrom}")
ref = pysam.FastaFile(REF).fetch(chrom); L = len(ref)

# ------------------------------------------------------------------ truth SNPs
snp_all = {}; mimic_pos = set(); mimic_cpg = set()
with open(SNPS) as fh:
    next(fh)
    for ln in fh:
        f = ln.rstrip("\n").split("\t")
        if len(f) < 7: continue
        p = int(f[3]); r = f[4]; a = f[5]; snp_all[p] = (r, a)
        o = p - 1
        if (r, a) == ("C", "T"):
            mimic_pos.add(p)
            if 0 <= o < L - 1 and ref[o] == "C" and ref[o + 1] == "G": mimic_cpg.add(p)
        elif (r, a) == ("G", "A"):
            mimic_pos.add(p)
            if 1 <= o < L and ref[o] == "G" and ref[o - 1] == "C": mimic_cpg.add(p)
all_snp_pos = set(snp_all); snp_sorted = sorted(all_snp_pos)
print(f"SNPs: total={len(snp_all)}  C>T/G>A(mimic)={len(mimic_pos)}  of them on a CpG={len(mimic_cpg)}")

def caught(snpset, q):
    return any((q + d) in snpset for d in range(-TOL, TOL + 1))
def near_snp(p):  # дистанция до ближайшего truth-SNP (для dropout-разбивки)
    i = bisect.bisect_left(snp_sorted, p); best = 10**9
    for j in (i - 1, i):
        if 0 <= j < len(snp_sorted): best = min(best, abs(snp_sorted[j] - p))
    return best

# --------------------------------------------------- Метод A: bsbolt+compstrand
comp_acc = defaultdict(lambda: [0.0, 0]); comp_snp_pos = set(); comp_snp_topC = set()
comp_raw_acc = defaultdict(lambda: [0.0, 0]); comp_seen = set()
comp_call = Counter()
has_genotypes = False
for row in iter_call_rows(COMP):
    pos = int(row["pos"]); strand = row["strand"]; cov = int(row["cov"])
    beta = float(row["beta"]); call = row["call"]
    has_genotypes |= row.get("gt_status") not in (None, "legacy")
    topC = pos if strand == "+" else pos - 1
    # A missing methylation estimate is not a missing site or a missing SNP call.
    comp_seen.add(topC)
    if (cov > 0 and math.isfinite(beta)
            and ("gt_status" not in row or row["gt_status"] in ("accepted", "legacy"))):
        weight = methylation_denominator(row)
        if weight > 0 and math.isfinite(weight):
            comp_acc[topC][0] += beta * weight; comp_acc[topC][1] += weight
    # The raw contrast is a distinct quantity, never a corrected-beta fallback.
    raw_beta = float(row["beta_raw"]) if "beta_raw" in row else (int(row["mC"]) / cov if cov else float("nan"))
    if cov > 0 and math.isfinite(raw_beta):
        comp_raw_acc[topC][0] += raw_beta * cov; comp_raw_acc[topC][1] += cov
    comp_call[call] += 1
    if call == "SNP":
        comp_snp_pos.add(pos); comp_snp_topC.add(topC)
comp_beta = {k: (v[0] / v[1], v[1]) for k, v in comp_acc.items() if v[1] > 0}
comp_raw_beta = {k: (v[0] / v[1], v[1]) for k, v in comp_raw_acc.items() if v[1] > 0}
print(f"Метод A call dist: {dict(comp_call)}")

# ----------------------------------------------------------- Метод B: rastair
def is_ref_gt(gt):
    g = gt.strip().upper()
    return g in ("C/C", "G/G", "CC", "GG", "REF", "0/0", ".", "")
ras_acc = defaultdict(lambda: [0.0, 0]); ras_gt = Counter()
ras_snp_pos = set(); ras_snp_topC = set(); ras_examples = []
ras_seen = set()
for ln in op(RAST):
    if ln.startswith(("#", "track", "browser")): continue
    f = ln.rstrip("\n").split("\t")
    if len(f) < 12: continue
    try:
        start = int(f[1]); strand = f[5]; unmod = int(f[6]); mod = int(f[7]); gt = f[11]
    except (ValueError, IndexError): continue
    try: beta = float(f[4])
    except ValueError: beta = None
    w = rastair_methylation_denominator(f, ref)
    key = start + 1 if strand != "-" else start
    ras_seen.add(key)
    if beta is not None and math.isfinite(beta) and w > 0:
        ras_acc[key][0] += beta * w; ras_acc[key][1] += w
    ras_gt[gt] += 1
    if not is_ref_gt(gt):
        ras_snp_pos.add(key); ras_snp_pos.add(start + 1); ras_snp_topC.add(key)
        if len(ras_examples) < 6: ras_examples.append("\t".join(f[:12]))
ras_beta = {k: (v[0] / v[1], v[1]) for k, v in ras_acc.items() if v[1] > 0}
print(f"rastair genotype dist (top): {ras_gt.most_common(12)}")
if ras_examples:
    print("rastair примеры строк с вариантом:")
    for e in ras_examples: print("   ", e)

# ----------------------------------------------------------------- метрики β
def pearson(xs, ys):
    n = len(xs)
    if n < 2: return float('nan')
    mx = sum(xs) / n; my = sum(ys) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    sxx = sum((a - mx) ** 2 for a in xs); syy = sum((b - my) ** 2 for b in ys)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else float('nan')
def st(pairs):
    pairs = [(a, b) for a, b in pairs if math.isfinite(a) and math.isfinite(b)]
    if not pairs: return "n=0"
    n = len(pairs); t = [a for a, b in pairs]; o = [b for a, b in pairs]
    return (f"n={n:6d}  MAE={sum(abs(b-a) for a,b in pairs)/n:.4f}  "
            f"RMSE={math.sqrt(sum((b-a)**2 for a,b in pairs)/n):.4f}  "
            f"bias={sum(b-a for a,b in pairs)/n:+.4f}  r={pearson(t,o):.4f}")
def beta_rows(bd, drop=frozenset()):
    return [(truth[p], bd[p][0]) for p in truth
            if p not in drop and p in bd and bd[p][1] >= MIN_COV
            and math.isfinite(truth[p]) and math.isfinite(bd[p][0])]

print("\n" + "=" * 78); print("A. ТОЧНОСТЬ β (метилирование) против truth, cov>=4"); print("=" * 78)
print(f"  Метод A  bsbolt+compstrand (SNP-сайты исключены)  {st(beta_rows(comp_beta, comp_snp_topC))}")
if has_genotypes:
    print(f"  Метод A  конечные genotype-aware β (включая het) {st(beta_rows(comp_beta))}")
print(f"  Метод B  rastair                                  {st(beta_rows(ras_beta, ras_snp_topC))}")
print(f"  [контраст] raw bsbolt-adapt (БЕЗ SNP-фильтра)     {st(beta_rows(comp_raw_beta))}")

# --------------------------------------------------------------- SNP-детекция
def prec_recall(snpset):
    calls = sorted(snpset)
    tp = sum(1 for s in calls if caught(all_snp_pos, s))
    prec = tp / len(calls) if calls else float('nan')
    rc = sum(1 for q in mimic_cpg if caught(snpset, q)) / len(mimic_cpg) if mimic_cpg else float('nan')
    ra = sum(1 for q in mimic_pos if caught(snpset, q)) / len(mimic_pos) if mimic_pos else float('nan')
    return len(calls), prec, rc, ra

print("\n" + "=" * 78); print("B. ДЕТЕКЦИЯ SNP против truth C>T/G>A"); print("=" * 78)
print(f"  {'метод':28s}{'#calls':>7}{'precision':>11}{'rec(mimic∩CpG)':>16}{'rec(all mimic)':>16}")
for name, ss in [("A  bsbolt+compstrand", comp_snp_pos), ("B  rastair", ras_snp_pos)]:
    n, pr, rc, ra = prec_recall(ss)
    print(f"  {name:28s}{n:7d}{pr:11.3f}{rc:16.3f}{ra:16.3f}")
print(f"  (mimic∩CpG={len(mimic_cpg)} — потолок recall для orientation-метода A; "
      f"precision против ВСЕХ truth-SNP, ±{TOL}bp)")

# ------------------------------------------------------------------- dropout
print("\n" + "=" * 78); print("C. DROPOUT (truth-CpG, не вызванные методом)"); print("=" * 78)
for name, seen in [("A  bsbolt+compstrand", comp_seen), ("B  rastair", ras_seen)]:
    miss = [p for p in truth if p not in seen]
    nsnp = sum(1 for p in miss if near_snp(p) <= 1)
    print(f"  {name:28s} dropout={len(miss):5d}/{len(truth)} "
          f"({100*len(miss)/len(truth):.1f}%)  из них <=1bp от SNP: {nsnp}")

# ---------------------------------------------------- D. ловушка ложного метил.
print("\n" + "=" * 78); print("D. ЛОВУШКА: C>T/G>A SNP на CpG (что без SNP-фильтра)"); print("=" * 78)
n_eval = n_raw = raw_high = a_flag = b_flag = 0; raw_b = []
for q in mimic_cpg:
    topC = q if ref[q - 1] == "C" else q - 1
    n_eval += 1
    ob, c = comp_raw_beta.get(topC, (None, 0))
    if ob is not None and c >= MIN_COV:
        n_raw += 1; raw_b.append(ob)
        if ob >= 0.5: raw_high += 1
    if caught(comp_snp_pos, q): a_flag += 1
    if caught(ras_snp_pos, q):  b_flag += 1
mean_raw = sum(raw_b) / len(raw_b) if raw_b else float('nan')
print(f"  mimic-SNP на CpG: {n_eval}")
print(f"  raw bsbolt-adapt (без фильтра): вызвал {n_raw} как 'метилирование', "
      f"средн β={mean_raw:.3f}, из них β>=0.5: {raw_high}  <- ложные methylation-вызовы")
print(f"  Метод A (с фильтром): поймал SNP {a_flag}/{n_eval} ({100*a_flag/n_eval if n_eval else float('nan'):.0f}%)")
print(f"  Метод B (rastair):    поймал SNP {b_flag}/{n_eval} ({100*b_flag/n_eval if n_eval else float('nan'):.0f}%)")
print("\nDONE.")
