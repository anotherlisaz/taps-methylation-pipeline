#!/usr/bin/env python3
"""Поиск СЛАБЫХ МЕСТ rastair — арбитр ground truth симуляции (НЕ rastair).

Идея: матрица «X vs rastair» меряет согласие с rastair, а не правильность, и
поэтому СКРЫВАЕТ ошибки rastair. Здесь арбитром выступает truth симуляции, и мы
явно выделяем места, где ошибается ИМЕННО rastair, в т.ч. там, где comp-метод прав.

Сравниваются (оба против truth):
  rastair          (genotype != C/C,G/G -> SNP; β из beta_est)
  taps-compstrand  (call==SNP; β из колонки beta)

Выводит:
  1. SNP-детекция против truth: confusion + precision/recall для ОБОИХ.
  2. Слабые места rastair: FN (пропущенные truth-SNP), FP (лишние), β-выбросы —
     и для каждого: поймал ли это comp-метод (т.е. где твой метод бьёт rastair).
  3. Адъюдикация спорной клетки: «comp сказал SNP, rastair — нет» -> что говорит truth.
  4. Ошибка rastair по бинам comp_cov и покрытия (тонкая комплементарная цепь = его ахиллес).

Usage:
  rastair_weakspots.py REF truth_cpg.tsv truth_snps.tsv taps_compstrand.tsv.gz rastair.bed.gz
"""
import sys, gzip, math
from collections import defaultdict, Counter
import pysam
from taps_snp_tree import (iter_call_rows, methylation_denominator,
                           rastair_methylation_denominator)

REF, TRUTH, SNPS, COMP, RAST = sys.argv[1:6]
TOL = 1
def op(p):
    with (gzip.open(p, "rt") if p.endswith(".gz") else open(p)) as fh:
        yield from fh

# ---- truth ----
truth = {}; chrom = None
with open(TRUTH) as fh:
    next(fh)
    for ln in fh:
        f = ln.rstrip("\n").split("\t")
        if len(f) < 6 or f[5] != "CpG": continue
        chrom = f[2]; truth[int(f[3])] = float(f[4])
ref = pysam.FastaFile(REF).fetch(chrom); L = len(ref)
print(f"truth CpGs: {len(truth)} on {chrom}")

snp_all = {}; mimic_cpg = set()        # truth C>T/G>A, сидящие на CpG
with open(SNPS) as fh:
    next(fh)
    for ln in fh:
        f = ln.rstrip("\n").split("\t")
        if len(f) < 7: continue
        p = int(f[3]); r = f[4]; a = f[5]; snp_all[p] = (r, a); o = p - 1
        if (r, a) == ("C", "T") and 0 <= o < L-1 and ref[o] == "C" and ref[o+1] == "G":
            mimic_cpg.add(p)
        elif (r, a) == ("G", "A") and 1 <= o < L and ref[o] == "G" and ref[o-1] == "C":
            mimic_cpg.add(p)
all_snp = set(snp_all)
print(f"truth SNPs: {len(snp_all)}  C>T/G>A на CpG (целевой класс): {len(mimic_cpg)}")

def near(s, q): return any((q+d) in s for d in range(-TOL, TOL+1))

# ---- taps-compstrand ----
comp_at_pos = {}; call_at_pos = {}; comp_snp = set(); comp_cov_topC = defaultdict(int)
taps_beta = {}
acc = defaultdict(lambda: [0.0, 0])
for row in iter_call_rows(COMP):
    pos = int(row["pos"]); strand = row["strand"]; cov = int(row["cov"]); beta = float(row["beta"])
    cr = int(row["comp_ref"]); ca = int(row["comp_alt"]); call = row["call"]
    topC = pos if strand == "+" else pos-1
    comp_at_pos[pos] = cr+ca; call_at_pos[pos] = call; comp_cov_topC[topC] += cr+ca
    if (cov > 0 and math.isfinite(beta)
            and ("gt_status" not in row or row["gt_status"] in ("accepted", "legacy"))):
        weight = methylation_denominator(row)
        if weight > 0 and math.isfinite(weight):
            acc[topC][0] += beta*weight; acc[topC][1] += weight
    if call == "SNP": comp_snp.add(pos)
taps_beta = {k:(v[0]/v[1]) for k,v in acc.items() if v[1] > 0}

# ---- rastair ----
def is_ref_gt(g):
    g = g.strip().upper(); return g in ("C/C","G/G","CC","GG","REF","0/0",".","")
ras_snp = set(); ras_beta = {}; ras_cov = {}
racc = defaultdict(lambda: [0.0, 0])
for ln in op(RAST):
    if ln.startswith(("#","track","browser")): continue
    f = ln.rstrip("\n").split("\t")
    if len(f) < 12: continue
    try:
        start = int(f[1]); strand = f[5]; unmod = int(f[6]); mod = int(f[7]); gt = f[11]
    except (ValueError, IndexError): continue
    try: beta = float(f[4])
    except ValueError: beta = None
    w = rastair_methylation_denominator(f, ref); key = start+1 if strand != "-" else start
    if beta is not None and math.isfinite(beta) and w > 0:
        racc[key][0] += beta*w; racc[key][1] += w
    try: ras_cov[key] = int(f[10])
    except (ValueError, IndexError): pass
    if not is_ref_gt(gt): ras_snp.add(key); ras_snp.add(start+1)
ras_beta = {k:(v[0]/v[1]) for k,v in racc.items() if v[1] > 0}

# ========================================================== 1. SNP vs truth
def confusion(snpset, name):
    tp = sum(1 for q in mimic_cpg if near(snpset, q))
    fn = len(mimic_cpg) - tp
    fp = sum(1 for s in snpset if not near(all_snp, s))
    prec = tp/(tp+fp) if tp+fp else float('nan')
    rec = tp/(tp+fn) if tp+fn else float('nan')
    print(f"  {name:16s} TP={tp:4d} FN={fn:4d} FP={fp:4d}  precision={prec:.3f} recall={rec:.3f}")
    return tp, fn, fp
print("\n"+"="*74); print("1. SNP-детекция против TRUTH (целевой класс = C>T/G>A на CpG)"); print("="*74)
confusion(ras_snp, "rastair")
confusion(comp_snp, "taps-compstrand")

# ========================================================== 2. слабые места rastair
print("\n"+"="*74); print("2. СЛАБЫЕ МЕСТА rastair (truth-арбитр)"); print("="*74)
ras_fn = sorted(q for q in mimic_cpg if not near(ras_snp, q))
ras_fn_taps = [q for q in ras_fn if near(comp_snp, q)]
print(f"  FN (truth-SNP на CpG, пропущенные rastair): {len(ras_fn)}")
print(f"     из них comp-метод ПОЙМАЛ (rastair проиграл): {len(ras_fn_taps)}")
for q in ras_fn[:8]:
    print(f"       pos {q} {snp_all[q]}  comp_cov={comp_at_pos.get(q,'-')} "
          f"taps_call={call_at_pos.get(q,'-')} ras_cov={ras_cov.get(q,'-')}")
ras_fp = sorted(s for s in ras_snp if not near(all_snp, s))
ras_fp_taps = [s for s in ras_fp if near(comp_snp, s)]
print(f"  FP (rastair назвал SNP, в truth нет): {len(ras_fp)}  "
      f"(из них comp тоже назвал: {len(ras_fp_taps)})")
for s in ras_fp[:8]:
    print(f"       pos {s}  ras_cov={ras_cov.get(s,'-')} comp_cov={comp_at_pos.get(s,'-')}")
# β-выбросы rastair
ras_bout = sorted(((abs(ras_beta[p]-truth[p]), p) for p in truth
                   if p in ras_beta and abs(ras_beta[p]-truth[p]) > 0.2), reverse=True)
print(f"  β-выбросы rastair (|β-truth|>0.2): {len(ras_bout)}")
for d, p in ras_bout[:8]:
    tb = taps_beta.get(p); td = abs(tb-truth[p]) if tb is not None else None
    print(f"       pos {p} truth={truth[p]:.2f} ras={ras_beta[p]:.2f} (Δ={d:.2f}) "
          f"taps={'%.2f'%tb if tb is not None else '-'} comp_cov={comp_cov_topC.get(p,'-')}")

# ========================================================== 3. адъюдикация спорных
print("\n"+"="*74); print("3. СПОРНАЯ КЛЕТКА: comp=SNP, rastair=НЕ-SNP — что говорит truth"); print("="*74)
disp = sorted(s for s in comp_snp if not near(ras_snp, s))
real = [s for s in disp if near(all_snp, s)]
print(f"  comp сказал SNP, rastair — нет: {len(disp)}")
print(f"     из них ПОДТВЕРЖДЕНО truth (= rastair FN, слабое место rastair): {len(real)}")
print(f"     не в truth (= comp FP): {len(disp)-len(real)}")
# обратное
disp2 = sorted(s for s in ras_snp if not near(comp_snp, s))
real2 = [s for s in disp2 if near(all_snp, s)]
print(f"  rastair сказал SNP, comp — нет: {len(disp2)} (из них truth-подтв.: {len(real2)} = comp FN)")

# ========================================================== 4. бины по comp_cov
print("\n"+"="*74); print("4. ОШИБКА rastair vs покрытие комплементарной цепи"); print("="*74)
def binc(c):
    return "0" if c == 0 else "1-2" if c <= 2 else "3-4" if c <= 4 else "5-9" if c <= 9 else "10+"
order = ["0","1-2","3-4","5-9","10+"]
# SNP recall rastair по comp_cov на mimic-CpG
tot = Counter(); hit = Counter()
for q in mimic_cpg:
    b = binc(comp_at_pos.get(q, 0)); tot[b] += 1; hit[b] += near(ras_snp, q)
print("  rastair SNP-recall на CpG-SNP по comp_cov:")
for b in order:
    if tot[b]: print(f"     comp_cov {b:>4}: recall={hit[b]/tot[b]:.3f}  (n={tot[b]})")
# β-ошибка rastair по comp_cov
berr = defaultdict(list)
for p in truth:
    if p in ras_beta: berr[binc(comp_cov_topC.get(p, 0))].append(abs(ras_beta[p]-truth[p]))
print("  rastair β-MAE по comp_cov:")
for b in order:
    if berr[b]: print(f"     comp_cov {b:>4}: MAE={sum(berr[b])/len(berr[b]):.4f}  (n={len(berr[b])})")
print("\nDONE.")
