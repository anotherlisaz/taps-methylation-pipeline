#!/usr/bin/env python3
"""
Валидация решающего дерева против базового правила compstrand-каллера.

Отвечает ровно на два вопроса:
  1. выросли ли метрики (recall / F1 по детекции SNP, доля неразрешённых сайтов);
  2. НЕ ПРОСЕЛА ЛИ ТОЧНОСТЬ — это блокирующее условие, а не пожелание.

Скрипт возвращает код 1, если precision дерева ниже --min-precision (по умолчанию
1.0 — та самая идеальная точность) или ниже базовой. В CI/Makefile этого достаточно,
чтобы регрессия не проехала незамеченной.

Метрики по умолчанию считаются ТОЛЬКО на отложенных блоках (--split test): дерево
их не видело при обучении, и лишь эти числа честные. --split all показывает картину
целиком, но для отчётности в ВКР брать нужно test.

Оси сравнения:
  A. Детекция SNP: precision / recall / F1 + бутстрэп-CI.
  B. Разрешающая способность: сколько сайтов осталось в 'uncertain'.
  C. Ловушка: mimic-SNP (C>T / G>A на CpG), ошибочно названные метилированием.
  D. Качество β на сайтах, названных метилированием (не испортилось ли основное
     измерение) — если передан --truth-cpg.

Зависимости: только стандартная библиотека.

ИСПОЛЬЗОВАНИЕ
-------------
  validate_snp_tree.py --baseline calls.tsv.gz --tree calls_tree.tsv.gz \
                       --truth-snps truth_snps.tsv [--truth-cpg cpg_methylation.tsv]
"""

import argparse
import gzip
import math
import random
import sys
from collections import Counter
from taps_snp_tree import iter_call_rows


def op_read(path):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)


# ============================================================ чтение

def read_calls(path, want_split=True):
    """Читает выход каллера или дерева. Ключ — (chrom, pos, strand)."""
    rows = {}
    for fields in iter_call_rows(path):
        try:
            key = (fields["chrom"], int(fields["pos"]), fields["strand"])
            rows[key] = {
                **fields,
                "cov": int(fields["cov"]),
                "beta": float(fields["beta"]),
                "comp_ref": int(fields["comp_ref"]),
                "comp_alt": int(fields["comp_alt"]),
                "split": fields.get("split") if want_split else None,
            }
        except (ValueError, KeyError):
            continue
    return rows


def read_truth_snps(path):
    snps = {}
    with op_read(path) as fh:
        next(fh, None)
        for ln in fh:
            f = ln.rstrip("\n").split("\t")
            if len(f) < 6:
                continue
            try:
                chrom, pos, ref_b, alt_b = f[2], int(f[3]), f[4].upper(), f[5].upper()
            except (ValueError, IndexError):
                continue
            if len(ref_b) == 1 and len(alt_b) == 1:
                snps[(chrom, pos)] = (ref_b, alt_b)
    return snps


def read_truth_cpg(path):
    """cpg_methylation.tsv -> {(chrom, topC_pos): beta}."""
    truth = {}
    with op_read(path) as fh:
        next(fh, None)
        for ln in fh:
            f = ln.rstrip("\n").split("\t")
            if len(f) < 6 or f[5] != "CpG":
                continue
            try:
                truth[(f[2], int(f[3]))] = float(f[4])
            except (ValueError, IndexError):
                continue
    return truth


def parse_region(s):
    """'chrom:start-end' -> (chrom, start, end); 'chrom' -> (chrom, None, None)."""
    if ":" not in s:
        return (s, None, None)
    chrom, rng = s.rsplit(":", 1)
    try:
        a, b = rng.replace(",", "").split("-")
        return (chrom, int(a), int(b))
    except ValueError:
        sys.exit(f"FATAL: не разобрал регион '{s}', ожидается chrom:start-end")


def is_mimic(key, snps):
    """Замена в этой позиции маскирует метилирование (C>T на +, G>A на -)?"""
    chrom, pos, strand = key
    hit = snps.get((chrom, pos))
    if hit is None:
        return False
    return ((strand == "+" and hit == ("C", "T"))
            or (strand == "-" and hit == ("G", "A")))


# ============================================================ метрики

def metrics(rows, keys, mimic):
    """precision / recall / F1 по детекции SNP на подмножестве keys."""
    tp = fp = 0
    called = []
    for k in keys:
        if rows[k]["call"] == "SNP":
            called.append(k)
            if k in mimic:
                tp += 1
            else:
                fp += 1
    n_pos = sum(1 for k in keys if k in mimic)
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / n_pos if n_pos else float("nan")
    f1 = (2 * prec * rec / (prec + rec)
          if (prec == prec and rec == rec and (prec + rec) > 0) else float("nan"))
    dist = Counter(rows[k]["call"] for k in keys)
    return {
        "n_calls": len(called), "tp": tp, "fp": fp, "n_pos": n_pos,
        "precision": prec, "recall": rec, "f1": f1,
        "uncertain": dist["uncertain"], "methylation": dist["methylation"],
        "n_sites": len(keys),
    }


def bootstrap_ci(rows, keys, mimic, n_iter, seed, alpha=0.05):
    """Бутстрэп-CI для precision и recall (ресэмплинг сайтов с возвращением)."""
    rng = random.Random(seed)
    keys = list(keys)
    n = len(keys)
    precs, recs = [], []
    for _ in range(n_iter):
        sample = [keys[rng.randrange(n)] for _ in range(n)]
        tp = fp = pos = 0
        for k in sample:
            ismim = k in mimic
            if ismim:
                pos += 1
            if rows[k]["call"] == "SNP":
                if ismim:
                    tp += 1
                else:
                    fp += 1
        if (tp + fp) > 0:
            precs.append(tp / (tp + fp))
        if pos > 0:
            recs.append(tp / pos)

    def ci(v):
        if not v:
            return (float("nan"), float("nan"))
        v = sorted(v)
        lo = v[max(0, int(math.floor((alpha / 2) * len(v))))]
        hi = v[min(len(v) - 1, int(math.ceil((1 - alpha / 2) * len(v))) - 1)]
        return (lo, hi)

    return ci(precs), ci(recs)


def beta_stats(rows, keys, truth_cpg):
    """Качество β на сайтах, названных метилированием."""
    pairs = []
    for k in keys:
        if rows[k]["call"] != "methylation":
            continue
        if "gt_status" in rows[k] and rows[k]["gt_status"] not in ("accepted", "legacy"):
            continue
        chrom, pos, strand = k
        top_c = pos if strand == "+" else pos - 1
        t = truth_cpg.get((chrom, top_c))
        beta = rows[k]["beta"]
        if t is not None and math.isfinite(t) and math.isfinite(beta):
            pairs.append((t, beta))
    if not pairs:
        return None
    n = len(pairs)
    mae = sum(abs(b - a) for a, b in pairs) / n
    rmse = math.sqrt(sum((b - a) ** 2 for a, b in pairs) / n)
    bias = sum(b - a for a, b in pairs) / n
    xs = [a for a, _ in pairs]
    ys = [b for _, b in pairs]
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((a - mx) * (b - my) for a, b in pairs)
    sxx = sum((a - mx) ** 2 for a in xs)
    syy = sum((b - my) ** 2 for b in ys)
    r = sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else float("nan")
    return {"n": n, "mae": mae, "rmse": rmse, "bias": bias, "r": r}


def fmt(v, nd=4):
    return "n/a" if v != v else f"{v:.{nd}f}"


# ============================================================ main

def main():
    ap = argparse.ArgumentParser(
        description="Валидация дерева SNP/метилирование с защитой точности")
    ap.add_argument("--baseline", required=True,
                    help="вызовы базового правила (taps_caller_compstrand)")
    ap.add_argument("--tree", required=True,
                    help="вызовы дерева (taps_snp_tree.py apply)")
    ap.add_argument("--truth-snps", required=True)
    ap.add_argument("--truth-cpg", default=None,
                    help="cpg_methylation.tsv — включает проверку качества β")
    ap.add_argument("--split", choices=["test", "train", "all"], default="test",
                    help="на какой части считать (по умолчанию только отложенная)")
    ap.add_argument("--region", default=None,
                    help="окно симуляции chrom:start-end — ограничить оценку им")
    ap.add_argument("--min-precision", type=float, default=1.0,
                    help="порог, ниже которого валидация ПАДАЕТ (по умолчанию 1.0)")
    ap.add_argument("--precision-tol", type=float, default=0.0,
                    help="допустимая просадка точности относительно базовой")
    ap.add_argument("--allow-recall-drop", action="store_true",
                    help="не считать провалом падение recall. По умолчанию просадка "
                         "полноты — это провал: смысл дерева в том, чтобы поднять "
                         "метрики, а не только сохранить точность")
    ap.add_argument("--bootstrap", type=int, default=1000,
                    help="итераций бутстрэпа (0 — выключить)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    base = read_calls(args.baseline, want_split=False)
    tree = read_calls(args.tree, want_split=True)
    snps = read_truth_snps(args.truth_snps)

    common = set(base) & set(tree)
    if not common:
        sys.exit("FATAL: у базовых вызовов и вызовов дерева нет общих сайтов")

    if args.split == "all":
        keys = sorted(common)
    else:
        keys = sorted(k for k in common if tree[k]["split"] == args.split)
        if not keys:
            sys.exit(f"FATAL: в части '{args.split}' нет сайтов. Файл дерева должен "
                     f"содержать колонку split (taps_snp_tree.py apply её пишет).")

    # вне окна симуляции ground truth не определён — там мерить нечего
    if args.region:
        chrom, start, end = parse_region(args.region)
        before = len(keys)
        keys = [k for k in keys
                if k[0] == chrom and (start is None or start <= k[1] <= end)]
        if before - len(keys):
            print(f"[info] отброшено вне региона: {before - len(keys):,} сайтов")
        if not keys:
            sys.exit("FATAL: после фильтра по региону не осталось сайтов")

    mimic = {k for k in common if is_mimic(k, snps)}
    mimic_eval = {k for k in keys if k in mimic}

    # C>T/G>A замен в truth всего — потолок, до которого CpG-метод в принципе
    # может дотянуться (замены вне CpG-контекста метилирование не маскируют)
    all_mimic_truth = sum(1 for _, (r, a) in snps.items()
                          if (r, a) in (("C", "T"), ("G", "A")))

    print("=" * 78)
    print(f"ВАЛИДАЦИЯ: дерево против базового правила   (часть: {args.split})")
    print("=" * 78)
    print(f"сайтов в оценке: {len(keys):,}   из них истинных mimic-SNP: {len(mimic_eval):,}")
    print(f"C>T/G>A замен в truth: {all_mimic_truth:,}; из них попало в таблицу "
          f"вызовов (т.е. на CpG и с достаточным покрытием): {len(mimic):,}")

    mb = metrics(base, keys, mimic_eval)
    mt = metrics(tree, keys, mimic_eval)

    print()
    print("A. ДЕТЕКЦИЯ SNP")
    print("-" * 78)
    print(f"  {'метод':16s}{'#calls':>8}{'TP':>7}{'FP':>6}"
          f"{'precision':>11}{'recall':>10}{'F1':>10}")
    for name, m in (("правило", mb), ("дерево", mt)):
        print(f"  {name:16s}{m['n_calls']:8d}{m['tp']:7d}{m['fp']:6d}"
              f"{fmt(m['precision']):>11}{fmt(m['recall']):>10}{fmt(m['f1']):>10}")

    if args.bootstrap > 0:
        pb, rb = bootstrap_ci(base, keys, mimic_eval, args.bootstrap, args.seed)
        pt, rt = bootstrap_ci(tree, keys, mimic_eval, args.bootstrap, args.seed)
        print(f"\n  бутстрэп 95% CI ({args.bootstrap} итераций):")
        print(f"    правило  precision [{fmt(pb[0])}, {fmt(pb[1])}]   "
              f"recall [{fmt(rb[0])}, {fmt(rb[1])}]")
        print(f"    дерево   precision [{fmt(pt[0])}, {fmt(pt[1])}]   "
              f"recall [{fmt(rt[0])}, {fmt(rt[1])}]")

    print()
    print("B. РАЗРЕШАЮЩАЯ СПОСОБНОСТЬ")
    print("-" * 78)
    for name, m in (("правило", mb), ("дерево", mt)):
        share = 100.0 * m["uncertain"] / m["n_sites"] if m["n_sites"] else float("nan")
        print(f"  {name:16s} uncertain={m['uncertain']:7,d} ({share:5.2f}%)   "
              f"methylation={m['methylation']:,d}")
    d_unc = mb["uncertain"] - mt["uncertain"]
    print(f"  разрешено дополнительно: {d_unc:+,d} сайтов")

    print()
    print("C. ЛОВУШКА: mimic-SNP, названные метилированием")
    print("-" * 78)
    for name, rows in (("правило", base), ("дерево", tree)):
        bad = sum(1 for k in mimic_eval if rows[k]["call"] == "methylation")
        share = 100.0 * bad / len(mimic_eval) if mimic_eval else float("nan")
        print(f"  {name:16s} {bad:5d} / {len(mimic_eval):d} ({share:5.1f}%) "
              f"<- ложное метилирование на SNP")

    if args.truth_cpg:
        truth_cpg = read_truth_cpg(args.truth_cpg)
        print()
        print("D. КАЧЕСТВО β НА САЙТАХ, НАЗВАННЫХ МЕТИЛИРОВАНИЕМ")
        print("-" * 78)
        for name, rows in (("правило", base), ("дерево", tree)):
            s = beta_stats(rows, keys, truth_cpg)
            if s is None:
                print(f"  {name:16s} нет пересечения с truth CpG")
            else:
                print(f"  {name:16s} n={s['n']:7,d}  MAE={s['mae']:.4f}  "
                      f"RMSE={s['rmse']:.4f}  bias={s['bias']:+.4f}  r={s['r']:.4f}")

    # ---------------------------------------------------------------- вердикт
    print()
    print("=" * 78)
    print("ВЕРДИКТ")
    print("=" * 78)

    failures = []
    notes = []

    pt_ = mt["precision"]
    pb_ = mb["precision"]

    if pt_ != pt_:
        failures.append("дерево не сделало ни одного SNP-вызова — precision не определена")
    else:
        if pt_ < args.min_precision - 1e-12:
            failures.append(f"precision дерева {pt_:.4f} < требуемой {args.min_precision:.4f} "
                            f"(ложных срабатываний: {mt['fp']})")
        if pb_ == pb_ and pt_ < pb_ - args.precision_tol - 1e-12:
            failures.append(f"precision просела относительно правила: "
                            f"{pb_:.4f} -> {pt_:.4f}")

    if mt["recall"] == mt["recall"] and mb["recall"] == mb["recall"]:
        d = mt["recall"] - mb["recall"]
        if d > 1e-12:
            notes.append(f"recall вырос: {mb['recall']:.4f} -> {mt['recall']:.4f} ({d:+.4f})")
        elif abs(d) <= 1e-12:
            notes.append("recall не изменился")
        else:
            notes.append(f"recall УПАЛ: {mb['recall']:.4f} -> {mt['recall']:.4f} ({d:+.4f})")
            if not args.allow_recall_drop:
                failures.append(f"recall упал относительно правила: "
                                f"{mb['recall']:.4f} -> {mt['recall']:.4f}. Сохранённая "
                                f"точность этого не оправдывает — правило и так даёт 1.0")

    if mt["f1"] == mt["f1"] and mb["f1"] == mb["f1"]:
        notes.append(f"F1: {mb['f1']:.4f} -> {mt['f1']:.4f} ({mt['f1']-mb['f1']:+.4f})")
    if d_unc:
        notes.append(f"неразрешённых сайтов меньше на {d_unc:,}")

    for n in notes:
        print(f"  · {n}")

    if failures:
        print()
        for f in failures:
            print(f"  ПРОВАЛ: {f}")
        print("\nВАЛИДАЦИЯ НЕ ПРОЙДЕНА")
        return 1

    print(f"\n  точность сохранена: precision = {fmt(pt_)} "
          f"(требовалось >= {args.min_precision:.4f})")
    print("\nВАЛИДАЦИЯ ПРОЙДЕНА")
    return 0


if __name__ == "__main__":
    sys.exit(main())
