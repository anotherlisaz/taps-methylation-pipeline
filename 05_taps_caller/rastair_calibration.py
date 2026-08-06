#!/usr/bin/env python3
"""Калибровка rastair: ищем, где его СТАТМОДЕЛЬ/ДЕРЕВО ошибается — арбитр = truth.

Ключевой тест: бьём ошибки rastair по ЕГО ЖЕ уверенности (gt_p_score / gt_conf_score).
  • Если rastair бывает УВЕРЕННО НЕПРАВ (высокий conf, но расходится с truth) — это дефект
    модели (мис-калибровка), настоящее слабое место.
  • Если он неправ только при НИЗКОМ conf — это честная неопределённость, не дефект.

Также: корректный β-анализ (требуем mod+unmod>=min_cov на МЕТИЛИРУЮЩЕЙ цепи — иначе
beta_est=0.00 это плейсхолдер при нулевом покрытии, а не ошибка).

Колонки BED: chr start end name beta_est strand unmod mod no_snp snp coverage genotype
             gt_p_score gt_conf_score cpg

Usage:
  rastair_calibration.py REF truth_cpg.tsv truth_snps.tsv rastair.bed.gz [min_cov]
"""
import sys, gzip
from collections import Counter, defaultdict

REF, TRUTH, SNPS, RAST = sys.argv[1:5]
MIN_COV = int(sys.argv[5]) if len(sys.argv) > 5 else 4
TOL = 1
def op(p): return gzip.open(p, "rt") if p.endswith(".gz") else open(p)

import pysam
truth = {}; chrom = None
with open(TRUTH) as fh:
    next(fh)
    for ln in fh:
        f = ln.rstrip("\n").split("\t")
        if len(f) < 6 or f[5] != "CpG": continue
        chrom = f[2]; truth[int(f[3])] = float(f[4])
ref = pysam.FastaFile(REF).fetch(chrom); L = len(ref)

all_snp = set()
with open(SNPS) as fh:
    next(fh)
    for ln in fh:
        f = ln.rstrip("\n").split("\t")
        if len(f) >= 7: all_snp.add(int(f[3]))
def near(q): return any((q + d) in all_snp for d in range(-TOL, TOL + 1))
def is_ref_gt(g):
    g = g.strip().upper(); return g in ("C/C", "G/G", "CC", "GG", "REF", "0/0", ".", "")

# ---- parse rastair ----
rows = []  # (key, is_var, gt_p, gt_conf, methcov, beta, genotype, cpgclass, near_truth)
gt_dist = Counter(); cpg_dist = Counter(); pscore = []; cscore = []
for ln in op(RAST):
    if ln.startswith(("#", "track", "browser")): continue
    f = ln.rstrip("\n").split("\t")
    if len(f) < 15: continue
    try:
        start = int(f[1]); strand = f[5]; unmod = int(f[6]); mod = int(f[7])
        beta = float(f[4]); gt = f[11]; gtp = float(f[12]); gtc = float(f[13]); cpgc = f[14]
    except (ValueError, IndexError): continue
    key = start + 1 if strand != "-" else start
    isv = not is_ref_gt(gt)
    gt_dist[gt] += 1; cpg_dist[cpgc] += 1; pscore.append(gtp); cscore.append(gtc)
    rows.append((key, isv, gtp, gtc, mod + unmod, beta, gt, cpgc, near(key)))

print(f"rastair строк: {len(rows)}   truth CpG: {len(truth)}   truth SNP: {len(all_snp)}")
print(f"genotype dist: {gt_dist.most_common(10)}")
print(f"cpg-класс dist: {cpg_dist.most_common()}")
def quant(v, qs=(0, .25, .5, .75, .9, .99, 1.0)):
    if not v: return []
    s = sorted(v); return [(q, s[min(len(s) - 1, int(q * (len(s) - 1)))]) for q in qs]
print(f"gt_p_score квантили: {quant(pscore)}")
print(f"gt_conf_score квантили: {quant(cscore)}")

# ---- 1. КАЛИБРОВКА вариант-вызовов по gt_conf / gt_p ----
def bins_by(values, picks):
    s = sorted(set(values));
    if len(s) <= len(picks): return s
    return [s[min(len(s) - 1, int(q * (len(s) - 1)))] for q in picks]

def calib(score_idx, name):
    var = [(r[score_idx], r[8]) for r in rows if r[1]]  # (score, near_truth) для вариантов
    if not var:
        print(f"  (нет вариант-вызовов для {name})"); return
    scores = [s for s, _ in var]
    edges = sorted(set(bins_by(scores, (0, .25, .5, .75, .9))))
    print(f"\n  precision вариант-вызовов по {name} (бин -> precision, n):")
    for i, lo in enumerate(edges):
        hi = edges[i + 1] if i + 1 < len(edges) else float("inf")
        grp = [t for s, t in var if lo <= s < hi] if hi != float("inf") else [t for s, t in var if s >= lo]
        if grp:
            tp = sum(grp); print(f"     {name} [{lo:g},{'+inf' if hi==float('inf') else format(hi,'g')}): "
                                 f"precision={tp/len(grp):.3f}  n={len(grp)}  (FP={len(grp)-tp})")

print("\n" + "=" * 74); print("1. КАЛИБРОВКА: уверен ли rastair, когда ошибается?"); print("=" * 74)
calib(3, "gt_conf_score"); calib(2, "gt_p_score")
# «уверенно неправ»: топ-FP по убыванию уверенности
conf_fp = sorted([r for r in rows if r[1] and not r[8]], key=lambda r: (-r[3], -r[2]))
print(f"\n  ВАРИАНТ-FP с самой высокой уверенностью (rastair назвал SNP, в truth нет):")
for r in conf_fp[:10]:
    print(f"     pos {r[0]}  genotype={r[6]} gt_conf={r[3]:g} gt_p={r[2]:g} "
          f"methcov={r[4]} cpg={r[7]}")

# ---- 2. β корректно: только сайты с покрытием метилирующей цепи ----
print("\n" + "=" * 74); print(f"2. β-ТОЧНОСТЬ (только mod+unmod>={MIN_COV}, без плейсхолдеров 0.00)"); print("=" * 74)
acc = defaultdict(lambda: [0.0, 0])
for key, isv, gtp, gtc, mcov, beta, gt, cpgc, nt in rows:
    if mcov >= MIN_COV:
        acc[key][0] += beta * mcov; acc[key][1] += mcov
rbeta = {k: v[0] / v[1] for k, v in acc.items() if v[1] > 0}
pairs = [(truth[p], rbeta[p]) for p in truth if p in rbeta]
if pairs:
    mae = sum(abs(a - b) for a, b in pairs) / len(pairs)
    outl = sorted(((abs(a - b), p) for p in truth if p in rbeta
                   for a, b in [(truth[p], rbeta[p])] if abs(a - b) > 0.2), reverse=True)
    print(f"  n={len(pairs)}  MAE={mae:.4f}")
    print(f"  β-выбросов (|Δ|>0.2) ПОСЛЕ фильтра: {len(outl)}  "
          f"(было раздуто плейсхолдерами 0.00 при mod+unmod=0)")
    for d, p in outl[:8]:
        print(f"     pos {p} truth={truth[p]:.2f} ras={rbeta[p]:.2f} Δ={d:.2f}")
print("\nDONE.")
