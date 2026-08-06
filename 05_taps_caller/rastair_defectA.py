#!/usr/bin/env python3
"""ДОКАЗАТЕЛЬСТВО дефекта A rastair (подтверждён исходниками: count_variants/mod.rs:471 +
unwrap_or_default -> HomozygousRef на line 391).

Механизм: genotype берётся ТОЛЬКО с противоположной (генотипирующей) цепи. Если у неё 0
ридов — rastair молча ставит HomRef (genotype C/C, gt_p обычно 0), ДАЖЕ если сам вариант
прекрасно покрыт МЕТИЛИРУЮЩЕЙ цепью. Это структурный дефект, а не дефицит покрытия.

Берём ЕГО ЖЕ колонки BED:
  meth_depth = mod + unmod      (метилирующая цепь — НЕ используется для генотипа)
  opp_depth  = no_snp + snp     (противоположная = ГЕНОТИПИРУЮЩАЯ цепь у rastair)
  total      = coverage
И стратифицируем recall истинных SNP-на-CpG по opp_depth × total. Killer-клетка:
total высокий, opp_depth=0 -> recall обязан рухнуть, если дефект реален.

Usage: rastair_defectA.py REF truth_cpg.tsv truth_snps.tsv rastair.bed.gz
"""
import sys, gzip
from collections import defaultdict
import pysam

REF, TRUTH, SNPS, RAST = sys.argv[1:5]
def op(p): return gzip.open(p, "rt") if p.endswith(".gz") else open(p)

truth = {}; chrom = None
with open(TRUTH) as fh:
    next(fh)
    for ln in fh:
        f = ln.rstrip("\n").split("\t")
        if len(f) < 6 or f[5] != "CpG": continue
        chrom = f[2]; truth[int(f[3])] = float(f[4])
ref = pysam.FastaFile(REF).fetch(chrom); L = len(ref)

mimic = set()  # truth C>T/G>A на CpG
with open(SNPS) as fh:
    next(fh)
    for ln in fh:
        f = ln.rstrip("\n").split("\t")
        if len(f) < 7: continue
        p = int(f[3]); r = f[4]; a = f[5]; o = p - 1
        if (r, a) == ("C", "T") and 0 <= o < L - 1 and ref[o] == "C" and ref[o + 1] == "G": mimic.add(p)
        elif (r, a) == ("G", "A") and 1 <= o < L and ref[o] == "G" and ref[o - 1] == "C": mimic.add(p)

def is_ref_gt(g):
    g = g.strip().upper(); return g in ("C/C", "G/G", "CC", "GG", "REF", "0/0", ".", "")

ras = defaultdict(list)  # genomic pos -> [(is_var, meth_depth, opp_depth, total, gt_p, genotype)]
for ln in op(RAST):
    if ln.startswith(("#", "track", "browser")): continue
    f = ln.rstrip("\n").split("\t")
    if len(f) < 15: continue
    try:
        start = int(f[1]); unmod = int(f[6]); mod = int(f[7]); no_snp = int(f[8]); snp = int(f[9])
        cov = int(f[10]); gt = f[11]; gtp = float(f[12])
    except (ValueError, IndexError): continue
    rec = (not is_ref_gt(gt), mod + unmod, no_snp + snp, cov, gtp, gt)
    ras[start + 1].append(rec); ras[start].append(rec)

def lookup(q):
    for d in (0, -1, 1):
        if q + d in ras: return ras[q + d][0]
    return None

cell = defaultdict(lambda: [0, 0])  # (opp_bin, cov_bin) -> [called, total]
missed = []
for q in mimic:
    r = lookup(q)
    if r is None: continue
    isv, meth, opp, cov, gtp, gt = r
    ob = "opp=0" if opp == 0 else "opp>=1"
    cb = "total>=10" if cov >= 10 else "total<10"
    cell[(ob, cb)][1] += 1
    if isv: cell[(ob, cb)][0] += 1
    elif cov >= 10 and opp == 0:
        missed.append((q, meth, opp, cov, gtp, gt))

print(f"truth mimic-SNP на CpG: {len(mimic)}   (сопоставлено с rastair-строкой: "
      f"{sum(t for _, t in cell.values())})")
print("\nRECALL истинных SNP, стратифицировано по покрытию ГЕНОТИПИРУЮЩЕЙ (противоп.) цепи:")
print(f"  {'':12s}{'total<10':>16}{'total>=10':>16}")
for ob in ("opp>=1", "opp=0"):
    cols = []
    for cb in ("total<10", "total>=10"):
        c, t = cell[(ob, cb)]
        cols.append(f"{c}/{t}={c/t:.2f}" if t else "n=0")
    print(f"  {ob:12s}{cols[0]:>16}{cols[1]:>16}")

c0, t0 = cell[("opp=0", "total>=10")]; c1, t1 = cell[("opp>=1", "total>=10")]
print("\n>>> KILLER-клетка [opp=0, total>=10]: вариант покрыт ХОРОШО, но НЕ на генотип. цепи.")
if t0 and t1:
    print(f"    recall[opp=0,total>=10] = {c0/t0:.2f}  vs  recall[opp>=1,total>=10] = {c1/t1:.2f}")
    if c0 / t0 < c1 / t1 - 0.1:
        print("    => ДЕФЕКТ A ПОДТВЕРЖДЁН: промах объясняется ПУСТОЙ парной цепью, не глубиной.")
    else:
        print("    => разрыва нет на этом наборе (нужен strand-bias, чтобы населить клетку).")
else:
    print(f"    мало сайтов в killer-клетке (opp=0,total>=10): n={t0}. На directional SE "
          f"их немного — для строгого теста нужен --strand-bias (Эксп. III).")

print(f"\nПримеры пропущенных вариантов при ХОРОШЕМ покрытии и ПУСТОЙ парной цепи "
      f"(rastair -> HomRef):")
for q, meth, opp, cov, gtp, gt in sorted(missed, key=lambda x: -x[3])[:12]:
    print(f"  pos {q}  total={cov} meth_depth={meth} opp_depth={opp} genotype={gt} gt_p={gtp:g}")
print("\nDONE.")
