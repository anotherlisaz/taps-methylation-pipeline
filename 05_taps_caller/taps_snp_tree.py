#!/usr/bin/env python3
"""
Решающее дерево для различения SNP и метилирования поверх compstrand-каллера.

ЗАЧЕМ
-----
`taps_caller_compstrand.py` классифицирует сайт двумя жёсткими правилами:

    comp_cov = comp_ref + comp_alt
    if comp_cov < snp_min_cov (=3):                 call = uncertain
    elif comp_ref / comp_cov >= snp_g_fraction:     call = methylation
    else:                                           call = SNP

Это даёт precision = 1.000, но отправляет в `uncertain` ВСЕ сайты с покрытием
комплементарной цепи < 3 — а таких много, и полнота (recall) там теряется целиком.
Правило смотрит ровно на одно число (долю референсного аллеля) и игнорирует
покрытие, β и то, насколько надёжна сама доля при малом n.

Дерево использует те же наблюдаемые величины плюс производные — в первую очередь
НИЖНЮЮ ДОВЕРИТЕЛЬНУЮ ГРАНИЦУ Уилсона на долю аллеля, которая при comp_cov = 2
всё ещё информативна, тогда как голая доля 2/2 = 1.0 неотличима от 20/20 = 1.0.

КАК СОХРАНЯЕТСЯ ИДЕАЛЬНАЯ ТОЧНОСТЬ
---------------------------------
Первая и главная гарантия — АРХИТЕКТУРНАЯ (режим по умолчанию `uncertain-only`):

    дерево обучается и применяется ТОЛЬКО на сайтах, которые правило отдало
    в `uncertain`; уверенные вызовы правила проходят насквозь нетронутыми.

Правило на своих уверенных вызовах уже даёт precision = 1.0, поэтому там улучшать
нечего, а испортить можно. При таком разделении труда recall может только вырасти
(ни один SNP-вызов правила не отменяется), а точность способна измениться лишь за
счёт новых вызовов в зоне, где раньше не было вообще никакого ответа.

Режим `--mode replace` (дерево решает всё с нуля) оставлен для экспериментов и
для отчётности, но он НЕ монотонен: проверено, что на 12x он теряет recall
относительно правила, потому что строит собственное разбиение и хоронит
разреженные SNP в большом смешанном листе.

Вторая гарантия — ЗАТУХАНИЕ ПО ГЛУБИНЕ: вклад дерева убывает с ростом покрытия и
на высоком покрытии обнуляется. Обоснование в `damping_factor`, кратко: правило
уходит в uncertain при comp_cov < 3, и при медианной глубине комплементарной цепи
около 4 такой сайт — обычная выборочная изменчивость, а при медиане 28 это уже
признак неполадки (повтор, мисмэппинг), а не малой выборки. К тому же на высоком
покрытии правило и так берёт всё — на 60x это 117 из 117 при precision 1.000, —
так что вмешиваться там нечем улучшить и есть чем испортить.

Третья гарантия — критерий принятия листа, а не подгонка post hoc:

  * лист выдаёт `SNP` только если на обучении он ЧИСТЫЙ (все объекты — SNP),
    опирается на >= --min-leaf-support наблюдений и его нижняя граница Уилсона
    на precision >= --min-precision-lb;
  * лист выдаёт `methylation` симметрично (ни одного SNP в листе);
  * все прочие листья честно отдают `uncertain` — сайт не выдумывается.

То есть дерево не «размывает» точность ради полноты: оно ищет чистые области
признакового пространства, которые плоское правило выразить не может, и забирает
recall из зоны `uncertain`. Окончательная проверка — на отложенной выборке,
скриптом `validate_snp_tree.py` (он падает с кодом 1, если precision просела).

Разбиение train/test — БЛОЧНОЕ по координате (по умолчанию блоки 100 кб): соседние
CpG скоррелированы (общие риды, общий контекст), и случайный сплит по строкам дал бы
завышенные метрики за счёт утечки.

Зависимости: только стандартная библиотека (sklearn на кластере нет).

ИСПОЛЬЗОВАНИЕ
-------------
  # обучение
  taps_snp_tree.py train --calls calls.tsv.gz --truth-snps truth_snps.tsv \
                         --model model.json [--report rules.txt]

  # применение (формат выхода совместим с compare_snp.py: первые 10 колонок те же)
  taps_snp_tree.py apply --calls calls.tsv.gz --model model.json -O calls_tree.tsv.gz
"""

import argparse
import gzip
import hashlib
import json
import math
import sys
from collections import Counter


# ============================================================ вспомогательное

def op_read(path):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)


def op_write(path):
    return gzip.open(path, "wt") if path.endswith(".gz") else open(path, "w")


def wilson_lb(k, n, z=1.96):
    """Нижняя граница доверительного интервала Уилсона для доли k/n.

    При n = 0 возвращает 0. В отличие от голой доли, честно штрафует малое n:
    2/2 -> 0.342, а 20/20 -> 0.839.
    """
    if n <= 0:
        return 0.0
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = p + z2 / (2 * n)
    margin = z * math.sqrt(p * (1.0 - p) / n + z2 / (4 * n * n))
    return max(0.0, (centre - margin) / denom)


# ============================================================ признаки

# ВСЕ признаки безразмерны либо нормированы на медианную глубину образца.
# Сырые счётчики (comp_ref, cov, ...) сюда намеренно НЕ входят: дерево охотно
# берёт их как самый сильный признак, выучивает порог вида "comp_ref <= 36.5",
# и модель перестаёт переноситься между покрытиями — на 8x порог, найденный
# на 12x, отсекает всё подряд. Проверено эмпирически: с сырыми счётчиками
# перенос 12x -> 8x ронял recall с 0.69 (правило) до 0.24.
FEATURES = [
    "comp_ref_frac",      # доля референсного аллеля (единственный признак старого правила)
    "comp_ref_frac_lb",   # то же, нижняя граница Уилсона -> устойчиво при малом comp_cov
    "comp_alt_frac_lb",   # симметрично для альтернативного
    "comp_cov_rel",       # покрытие комплементарной цепи / медиана по образцу
    "comp_ref_rel",       # счётчик ref, нормированный на ту же медиану
    "comp_alt_rel",       # счётчик alt, нормированный на ту же медиану
    "cov_rel",            # покрытие своей цепи / медиана по образцу
    "beta",               # RAW mC / cov (not genotype-corrected beta)
    "beta_lb",            # нижняя граница Уилсона на beta
    "comp_share",         # comp_cov / (cov + comp_cov) — перекос покрытия между цепями
    "strand_minus",       # 0 = Watson CpG (+), 1 = Crick CpG (-)
    "has_comp",           # есть ли вообще покрытие комплементарной цепи
]


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return float(s[n // 2]) if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def depth_norm(recs):
    """Медианная глубина образца — масштаб для нормировки счётчиков.

    Считается по самим данным, поэтому модель, обученную на одном покрытии,
    можно применять к другому: пороги живут в единицах «доля от медианы».
    """
    med_cov = median([r["cov"] for r in recs]) or 1.0
    comp = [r["comp_ref"] + r["comp_alt"] for r in recs]
    nonzero = [c for c in comp if c > 0]
    med_comp = median(nonzero if nonzero else comp) or 1.0
    return {"med_cov": float(med_cov), "med_comp_cov": float(med_comp)}


def featurise(rec, norm):
    """Из разобранной строки каллера — вектор признаков в порядке FEATURES."""
    comp_ref = rec["comp_ref"]
    comp_alt = rec["comp_alt"]
    comp_cov = comp_ref + comp_alt
    cov = rec["cov"]
    total = cov + comp_cov
    mc = norm["med_comp_cov"]
    mv = norm["med_cov"]
    # При comp_cov == 0 доля не определена. Нельзя подставлять 0.0: это ровно то
    # значение, которое даёт сайт со ВСЕМИ alt-ридами, то есть настоящий SNP, —
    # «нет данных» слилось бы с самым сильным свидетельством в пользу SNP.
    # Ставим нейтральные 0.5 и отдельно отмечаем отсутствие покрытия признаком
    # has_comp, чтобы дерево могло отделить незнание от сигнала.
    return [
        (comp_ref / comp_cov) if comp_cov else 0.5,
        wilson_lb(comp_ref, comp_cov),
        wilson_lb(comp_alt, comp_cov),
        comp_cov / mc,
        comp_ref / mc,
        comp_alt / mc,
        cov / mv,
        rec["beta_raw"],
        wilson_lb(rec["mC"], cov),
        (comp_cov / total) if total else 0.0,
        1.0 if rec["strand"] == "-" else 0.0,
        1.0 if comp_cov > 0 else 0.0,
    ]


# ============================================================ чтение данных

CALL_HEADER = ["chrom", "pos", "strand", "mC", "unmC", "cov",
               "beta", "comp_ref", "comp_alt", "call"]
TREE_HEADER = ["call_rule", "split", "leaf_n", "leaf_prec"]
CALL_ALIASES = {"comp_G": "comp_ref", "comp_A": "comp_alt"}


def read_call_header(path):
    """Return canonical column names, retaining named extension fields.

    Historical ten-column files without a header remain readable. Unnamed extra
    columns are preserved, but never guessed to be genotype or split metadata.
    """
    with op_read(path) as fh:
        for ln in fh:
            if not ln.strip() or ln.startswith("#"):
                continue
            fields = ln.rstrip("\r\n").split("\t")
            if fields[0] == "chrom":
                header = [CALL_ALIASES.get(name, name) for name in fields]
                if len(header) != len(set(header)):
                    raise ValueError(f"Duplicate call-table column in {path}")
                missing = set(CALL_HEADER) - set(header)
                if missing:
                    raise ValueError(f"Missing call-table columns in {path}: {sorted(missing)}")
                return header
            return CALL_HEADER + [f"extra_{i + 1}" for i in range(10, len(fields))]
    return list(CALL_HEADER)


def iter_call_rows(path):
    """Stream header-addressed caller/tree rows without discarding metadata."""
    header = read_call_header(path)
    with op_read(path) as fh:
        for line_number, ln in enumerate(fh, 1):
            if not ln.strip() or ln.startswith("#"):
                continue
            fields = ln.rstrip("\r\n").split("\t")
            if fields[0] == "chrom":
                continue
            if len(fields) != len(header):
                raise ValueError(f"{path}:{line_number}: expected {len(header)} columns, got {len(fields)}")
            yield dict(zip(header, fields))


def methylation_denominator(row):
    """Effective count underlying beta; raw conversion fractions still use cov.

    Heterozygote correction removes the expected alternate-allele contribution
    from mC. Pool corrected estimates with that same reduced denominator rather
    than giving removed alternate-allele observations extra weight.
    """
    cov = float(row["cov"])
    if row.get("beta_status") == "heterozygote_corrected":
        return max(float(row["mC"]) - cov / 2.0, 0.0) + float(row["unmC"])
    return cov


def rastair_methylation_denominator(fields, reference):
    """Use effective counts only for explicit REF calls at original FASTA CpGs.

    Rastair's BED mod/unmod columns are raw counts even when beta is corrected.
    Historical BEDs, NEW contexts and other genotypes retain their raw weights;
    the BED name/context column is not an authoritative reference nucleotide.
    """
    unmod, mod = float(fields[6]), float(fields[7])
    cov = mod + unmod
    if len(fields) < 15 or fields[14] != "REF":
        return cov
    start = int(fields[1])
    genotype = fields[11].strip().upper()
    if (fields[5] == "+" and 0 <= start < len(reference) - 1
            and reference[start:start + 2].upper() == "CG"):
        heterozygotes, hom_alt = {"C/T", "T/C"}, "T/T"
    elif (fields[5] == "-" and 0 < start < len(reference)
            and reference[start - 1:start + 1].upper() == "CG"):
        heterozygotes, hom_alt = {"G/A", "A/G"}, "A/A"
    else:
        return cov
    if genotype == hom_alt:
        return 0.0  # No reference C allele contributes a methylation estimate.
    if genotype in heterozygotes:
        return max(mod - cov / 2.0, 0.0) + unmod
    return cov


def read_calls(path):
    """Read caller output; beta_raw is the historical tree feature, not beta."""
    out = []
    for fields in iter_call_rows(path):
        try:
            cov, mod = int(fields["cov"]), int(fields["mC"])
            raw_beta = float(fields.get("beta_raw", "nan"))
            if not math.isfinite(raw_beta):
                raw_beta = mod / cov if cov > 0 else 0.0
            out.append({
                "chrom": fields["chrom"],
                "pos": int(fields["pos"]),
                "strand": fields["strand"],
                "mC": mod,
                "unmC": int(fields["unmC"]),
                "cov": cov,
                "beta": float(fields["beta"]),
                "beta_raw": raw_beta,
                "comp_ref": int(fields["comp_ref"]),
                "comp_alt": int(fields["comp_alt"]),
                "call_rule": fields["call"],
                "genotype": fields.get("genotype", "./."),
                "gt_status": fields.get("gt_status"),
                "fields": fields,
            })
        except (ValueError, KeyError):
            continue
    return out


def parse_region(s):
    """'chrom:start-end' -> (chrom, start, end); 'chrom' -> (chrom, None, None)."""
    if not s:
        return None
    if ":" not in s:
        return (s, None, None)
    chrom, rng = s.rsplit(":", 1)
    try:
        a, b = rng.replace(",", "").split("-")
        return (chrom, int(a), int(b))
    except ValueError:
        sys.exit(f"FATAL: не разобрал регион '{s}', ожидается chrom:start-end")


def filter_region(recs, region):
    """Ограничивает сайты окном симуляции.

    Вне окна ground truth не определён (симулятор туда SNP не вносил), а сами
    сайты там — почти всегда мисмэппинг. Учиться и меряться на них нельзя.
    """
    if region is None:
        return recs
    chrom, start, end = region
    out = [r for r in recs
           if r["chrom"] == chrom
           and (start is None or start <= r["pos"] <= end)]
    dropped = len(recs) - len(out)
    if dropped:
        print(f"[info] отброшено вне региона {chrom}"
              f"{'' if start is None else f':{start}-{end}'}: {dropped:,} сайтов",
              file=sys.stderr)
    return out


def read_truth_snps(path):
    """truth_snps.tsv -> {(chrom, pos): (ref, alt)}. Только SNV."""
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


def label_of(rec, snps):
    """1 = сайт объясняется SNP, 0 = метилированием.

    Маскируют метилирование только C>T на Watson-CpG и G>A на Crick-CpG:
    ровно те замены, что дают тот же сигнал, что и mC->T конверсия.
    """
    hit = snps.get((rec["chrom"], rec["pos"]))
    if hit is None:
        return 0
    ref_b, alt_b = hit
    if rec["strand"] == "+" and (ref_b, alt_b) == ("C", "T"):
        return 1
    if rec["strand"] == "-" and (ref_b, alt_b) == ("G", "A"):
        return 1
    return 0


def is_test_block(chrom, pos, block, test_frac, seed):
    """Попадает ли координата в отложенный блок.

    Решение принимается ХЕШЕМ от идентификатора блока, а не перемешиванием списка
    блоков. Это принципиально: при обучении набор строк отфильтрован (регион, зона
    uncertain), при применении — нет, и любой способ, зависящий от состава выборки,
    развёл бы train/test между двумя запусками. Хеш даёт один и тот же ответ для
    блока независимо от того, какие строки рядом.

    Блочность нужна потому, что соседние CpG скоррелированы (общие риды, общий
    контекст) — случайный сплит по строкам завысил бы метрики за счёт утечки.
    """
    key = f"{seed}:{chrom}:{pos // block}".encode()
    h = int(hashlib.md5(key).hexdigest()[:8], 16)
    return (h / 0xFFFFFFFF) < test_frac


def block_split(recs, block=100_000, test_frac=0.3, seed=42):
    """Флаги is_test той же длины, что recs."""
    return [is_test_block(r["chrom"], r["pos"], block, test_frac, seed)
            for r in recs]


# ============================================================ CART

def gini(w_pos, w_neg):
    tot = w_pos + w_neg
    if tot <= 0:
        return 0.0
    p = w_pos / tot
    return 2.0 * p * (1.0 - p)


def find_pure_carve(X, y, idx, params):
    """Разбиение, отрезающее МАКСИМАЛЬНУЮ полностью чистую по SNP область.

    Нужно потому, что Gini здесь бессилен. Если узел уже почти чист (скажем,
    17 SNP и 1 не-SNP), то отделение чистой части даёт выигрыш примеси ~0:
    единственный «грязный» объект просто переезжает в соседнего ребёнка, и
    средневзвешенная примесь не меняется. Жадный критерий останавливается, а
    вместе с ним теряется весь recall — лист уходит в uncertain целиком.

    Здесь оптимизируется прямо то, что нужно: число положительных, которые
    удаётся запереть в ребёнке БЕЗ единой примеси и с достаточной опорой.
    Возвращает (feat_idx, threshold) либо None.
    """
    n = len(idx)
    n_pos = sum(y[i] for i in idx)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    support = params["min_leaf_support"]
    best = None  # (сколько положительных изолировано, fi, thr)

    for fi in range(len(FEATURES)):
        order = sorted(idx, key=lambda i: X[i][fi])
        lp = ln = 0
        for j in range(n - 1):
            if y[order[j]]:
                lp += 1
            else:
                ln += 1
            v_here = X[order[j]][fi]
            v_next = X[order[j + 1]][fi]
            if v_here == v_next:
                continue
            thr = (v_here + v_next) / 2.0
            rp = n_pos - lp
            rn = n_neg - ln
            # слева только SNP?
            if ln == 0 and lp >= support and (best is None or lp > best[0]):
                best = (lp, fi, thr)
            # справа только SNP?
            if rn == 0 and rp >= support and (best is None or rp > best[0]):
                best = (rp, fi, thr)

    return (best[1], best[2]) if best else None


def build_tree(X, y, idx, depth, params, w_pos, w_neg):
    """Рекурсивный рост CART со взвешенным Gini (компенсация дисбаланса классов).

    Поиск разбиения — сортировка признака один раз и линейный проход по границам
    (префиксные суммы), а не перебор порогов с пересчётом всей выборки. Это
    O(n log n) на признак вместо O(n * порогов) и делает обучение применимым
    к полногеномным таблицам, а не только к симуляции.
    """
    n = len(idx)
    n_pos = sum(y[i] for i in idx)
    n_neg = n - n_pos

    impurity = gini(n_pos * w_pos, n_neg * w_neg)
    leaf = {"leaf": True, "n": n, "n_snp": n_pos}

    if (depth >= params["max_depth"] or n < params["min_samples_split"]
            or n_pos == 0 or n_neg == 0):
        return leaf

    min_leaf = params["min_samples_leaf"]

    # Границы НЕ прореживаются. Прореживание по номеру границы (каждая k-я)
    # выглядит безобидной оптимизацией, но убивает как раз редкий класс:
    # полезное разбиение отрезает горстку объектов у самого края, и его номер
    # почти никогда не кратен шагу. Сортировка всё равно стоит O(n log n),
    # так что полный проход по границам ничего заметного не добавляет.
    best = None
    for fi in range(len(FEATURES)):
        order = sorted(idx, key=lambda i: X[i][fi])
        lp = ln_ = 0
        for j in range(n - 1):
            if y[order[j]]:
                lp += 1
            else:
                ln_ += 1
            v_here = X[order[j]][fi]
            v_next = X[order[j + 1]][fi]
            if v_here == v_next:          # порог внутри группы равных значений
                continue
            nl = j + 1
            nr = n - nl
            if nl < min_leaf or nr < min_leaf:
                continue
            rp = n_pos - lp
            rn = n_neg - ln_
            wl = lp * w_pos + ln_ * w_neg
            wr = rp * w_pos + rn * w_neg
            tot = wl + wr
            if tot <= 0:
                continue
            child = (wl * gini(lp * w_pos, ln_ * w_neg)
                     + wr * gini(rp * w_pos, rn * w_neg)) / tot
            gain = impurity - child
            if gain > params["min_gain"] and (best is None or gain > best[0]):
                best = (gain, fi, (v_here + v_next) / 2.0)

    if best is None:
        # Gini выдохся — пробуем вырезать чистую область напрямую
        carve = find_pure_carve(X, y, idx, params)
        if carve is None:
            return leaf
        fi, thr = carve
        best = (0.0, fi, thr)
    else:
        _, fi, thr = best

    left_idx = [i for i in idx if X[i][fi] <= thr]
    right_idx = [i for i in idx if X[i][fi] > thr]

    return {
        "leaf": False,
        "feat": fi,
        "feat_name": FEATURES[fi],
        "thr": thr,
        "gain": best[0],
        "n": n,
        "left": build_tree(X, y, left_idx, depth + 1, params, w_pos, w_neg),
        "right": build_tree(X, y, right_idx, depth + 1, params, w_pos, w_neg),
    }


def finalise_leaves(node, params):
    """Проставляет листьям решение с гарантией по точности.

    SNP / methylation выдаются только из ЧИСТЫХ листьев с достаточной опорой;
    всё остальное честно остаётся uncertain.
    """
    if node["leaf"]:
        n = node["n"]
        k = node["n_snp"]
        prec_snp = (k / n) if n else 0.0
        node["precision_snp"] = prec_snp
        node["lb_snp"] = wilson_lb(k, n)
        node["lb_meth"] = wilson_lb(n - k, n)

        if (k == n and n >= params["min_leaf_support"]
                and node["lb_snp"] >= params["min_precision_lb"]):
            node["label"] = "SNP"
        elif (k == 0 and n >= params["min_leaf_support"]
                and node["lb_meth"] >= params["min_precision_lb"]):
            node["label"] = "methylation"
        else:
            node["label"] = "uncertain"
        return

    finalise_leaves(node["left"], params)
    finalise_leaves(node["right"], params)


def predict(node, x):
    while not node["leaf"]:
        node = node["left"] if x[node["feat"]] <= node["thr"] else node["right"]
    return node["label"], node


# ============================================================ затухание по глубине

def damping_factor(med_comp_cov, d0, d1):
    """Насколько дерево вообще имеет право вмешиваться: 1 = в полную силу, 0 = молчит.

    Затухание завязано на медианную глубину КОМПЛЕМЕНТАРНОЙ цепи образца, и это
    не произвольная ручка. Правило уходит в uncertain при comp_cov < 3. При медиане
    4 такой сайт — обычная выборочная изменчивость, и разобрать его осмысленно.
    При медиане 28 один-два рида там, где ожидается 28, означают не малую выборку,
    а неполадку: повтор, мисмэппинг, край покрытия. Достраивать вызов по такому
    сайту нельзя — и, что важнее, незачем: на высоком покрытии правило и так берёт
    всё (на 60x это 117 из 117 при precision 1.000), поэтому вмешательство может
    только испортить.

    Между d0 и d1 фактор падает линейно, вне отрезка — насыщается.
    """
    if d1 <= d0:
        return 1.0 if med_comp_cov <= d0 else 0.0
    s = (d1 - med_comp_cov) / (d1 - d0)
    return max(0.0, min(1.0, s))


def damped_requirements(scale, min_support, min_lb):
    """Требования к листу с поправкой на затухание.

    При scale = 1 это исходные пороги. По мере роста покрытия нижняя граница
    Уилсона, которую обязан показать лист, подтягивается к 1.0 (а её невозможно
    достичь при конечной выборке), и одновременно растёт требуемая опора. В пределе
    дерево перестаёт выдавать решения само, без отдельного выключателя.
    """
    if scale <= 0.0:
        return (float("inf"), 1.0)
    lb_req = min_lb + (1.0 - min_lb) * (1.0 - scale)
    sup_req = math.ceil(min_support / scale)
    return (sup_req, lb_req)


def dump_rules(node, out, depth=0, prefix="корень"):
    pad = "  " * depth
    if node["leaf"]:
        out.write(f"{pad}{prefix}: -> {node['label']:12s} "
                  f"[n={node['n']}, SNP={node['n_snp']}, "
                  f"precision={node['precision_snp']:.3f}, "
                  f"Wilson LB(SNP)={node['lb_snp']:.3f}]\n")
        return
    out.write(f"{pad}{prefix}: {node['feat_name']} <= {node['thr']:.4f} ?"
              f"  (n={node['n']}, gain={node['gain']:.4f})\n")
    dump_rules(node["left"], out, depth + 1, "да ")
    dump_rules(node["right"], out, depth + 1, "нет")


def count_leaves(node):
    if node["leaf"]:
        return 1
    return count_leaves(node["left"]) + count_leaves(node["right"])


# ============================================================ train

def cmd_train(args):
    if len(args.calls) != len(args.truth_snps):
        sys.exit(f"FATAL: --calls ({len(args.calls)} шт.) и --truth-snps "
                 f"({len(args.truth_snps)} шт.) должны идти парами")

    region = parse_region(args.region)
    recs, X, y = [], [], []
    norms = {}

    # Несколько прогонов объединяются в один обучающий пул. Это главный способ
    # набрать статистику: положительных мало (десятки на прогон), а сертификация
    # листа требует опоры. Нормировка считается ОТДЕЛЬНО для каждого прогона —
    # иначе признаки разных покрытий окажутся в разных единицах и пул бессмыслен.
    for calls_path, truth_path in zip(args.calls, args.truth_snps):
        part = filter_region(read_calls(calls_path), region)
        if not part:
            sys.exit(f"FATAL: в {calls_path} не осталось строк")
        snps = read_truth_snps(truth_path)

        # нормировка — по ВСЕМУ прогону, до отбора зоны uncertain, иначе медиана
        # глубины поедет и пороги перестанут быть сопоставимыми между прогонами
        norm = depth_norm(part)
        norms[calls_path] = norm

        if args.mode == "uncertain-only":
            before = len(part)
            part = [r for r in part if r["call_rule"] == "uncertain"]
            extra = (f", зона uncertain {len(part):,} из {before:,} "
                     f"({100.0*len(part)/before:.1f}%)")
        else:
            extra = ""

        part_y = [label_of(r, snps) for r in part]
        print(f"[info] {calls_path}: сайтов {len(part):,}, SNP {sum(part_y):,}, "
              f"медиана глубины {norm['med_cov']:.0f}/{norm['med_comp_cov']:.0f}"
              f"{extra}", file=sys.stderr)

        recs.extend(part)
        y.extend(part_y)
        X.extend(featurise(r, norm) for r in part)

    if not recs:
        sys.exit("FATAL: правило не оставило ни одного uncertain — дереву тут "
                 "нечего улучшать (см. --mode replace)")
    norm = norms[args.calls[0]]
    n_pos = sum(y)
    if len(args.calls) > 1:
        print(f"[info] объединённый пул: {len(recs):,} сайтов из "
              f"{len(args.calls)} прогонов", file=sys.stderr)
    if n_pos == 0:
        sys.exit("FATAL: ни один сайт не размечен как SNP — проверьте, что "
                 "координаты truth_snps.tsv и вызовов из одного референса")
    print(f"[info] разметка: SNP={n_pos:,}  метилирование={len(y)-n_pos:,} "
          f"({100*n_pos/len(y):.2f}% положительных)", file=sys.stderr)
    if n_pos < 30:
        print(f"[ВНИМАНИЕ] положительных всего {n_pos}. По такой выборке нельзя "
              f"отличить действительно чистый лист от почти чистого: доверительный "
              f"интервал на точность слишком широк. Объедините несколько прогонов "
              f"(--calls a.gz b.gz --truth-snps a.tsv b.tsv).", file=sys.stderr)

    is_test = block_split(recs, args.block, args.test_frac, args.seed)
    tr = [i for i, t in enumerate(is_test) if not t]
    te = [i for i, t in enumerate(is_test) if t]
    tr_pos = sum(y[i] for i in tr)
    te_pos = sum(y[i] for i in te)
    print(f"[info] блочный сплит (блок={args.block:,} б, seed={args.seed}): "
          f"train={len(tr):,} (SNP {tr_pos:,})  test={len(te):,} (SNP {te_pos:,})",
          file=sys.stderr)
    if tr_pos == 0:
        sys.exit("FATAL: в обучающей части нет ни одного SNP — уменьшите --test-frac")

    # веса классов: компенсируют дисбаланс, иначе дерево вырождается в один лист
    n_neg_tr = len(tr) - tr_pos
    w_pos = len(tr) / (2.0 * tr_pos) if tr_pos else 1.0
    w_neg = len(tr) / (2.0 * n_neg_tr) if n_neg_tr else 1.0

    params = {
        "max_depth": args.max_depth,
        "min_samples_split": args.min_samples_split,
        "min_samples_leaf": args.min_samples_leaf,
        "min_gain": args.min_gain,
        "max_bins": args.max_bins,
        "min_leaf_support": args.min_leaf_support,
        "min_precision_lb": args.min_precision_lb,
    }

    print("[info] растим дерево...", file=sys.stderr)
    tree = build_tree(X, y, tr, 0, params, w_pos, w_neg)
    finalise_leaves(tree, params)
    print(f"[info] листьев: {count_leaves(tree)}", file=sys.stderr)

    # --- поведение на train / test ---
    def evaluate(idx):
        c = Counter()
        tp = fp = 0
        for i in idx:
            lab, _ = predict(tree, X[i])
            c[lab] += 1
            if lab == "SNP":
                if y[i]:
                    tp += 1
                else:
                    fp += 1
        total_pos = sum(y[i] for i in idx)
        prec = tp / (tp + fp) if (tp + fp) else float("nan")
        rec = tp / total_pos if total_pos else float("nan")
        return c, tp, fp, prec, rec, total_pos

    for name, idx in (("train", tr), ("test", te)):
        if not idx:
            continue
        c, tp, fp, prec, rec, tot = evaluate(idx)
        print(f"[{name}] SNP-вызовов={c['SNP']:,} TP={tp:,} FP={fp:,} "
              f"precision={prec:.4f} recall={rec:.4f} "
              f"(из {tot:,} истинных)  uncertain={c['uncertain']:,}",
              file=sys.stderr)

    model = {
        "version": 2,
        "mode": args.mode,
        "features": FEATURES,
        "depth_norm": norm,
        "trained_on": [{"calls": k, **v} for k, v in norms.items()],
        "params": params,
        "split": {"block": args.block, "test_frac": args.test_frac, "seed": args.seed},
        "class_weights": {"SNP": w_pos, "methylation": w_neg},
        "n_train": len(tr),
        "n_test": len(te),
        "tree": tree,
    }
    with open(args.model, "w") as fh:
        json.dump(model, fh, indent=1)
    print(f"[done] модель записана: {args.model}", file=sys.stderr)

    if args.report:
        with open(args.report, "w") as fh:
            fh.write("Решающее дерево: SNP vs метилирование\n")
            fh.write("=" * 70 + "\n\n")
            fh.write(f"признаков: {len(FEATURES)}, листьев: {count_leaves(tree)}\n")
            fh.write(f"параметры: {json.dumps(params, ensure_ascii=False)}\n\n")
            dump_rules(tree, fh)
        print(f"[done] правила выписаны: {args.report}", file=sys.stderr)


# ============================================================ apply

def cmd_apply(args):
    with open(args.model) as fh:
        model = json.load(fh)
    if model.get("features") != FEATURES:
        sys.exit("FATAL: набор признаков модели не совпадает с текущим кодом")
    tree = model["tree"]

    recs = read_calls(args.calls)
    print(f"[info] сайтов на входе: {len(recs):,}", file=sys.stderr)

    # Нормировка по ЭТОМУ образцу — то, что делает модель переносимой между
    # покрытиями. from-model оставлен для точного воспроизведения обучения.
    if args.depth_norm == "from-model":
        norm = model["depth_norm"]
    else:
        norm = depth_norm(recs)
    print(f"[info] нормировка ({args.depth_norm}): своя цепь={norm['med_cov']:.1f}, "
          f"комплементарная={norm['med_comp_cov']:.1f}", file=sys.stderr)

    is_test = block_split(recs, model["split"]["block"],
                          model["split"]["test_frac"], model["split"]["seed"])

    # Keep the caller's full schema, including genotype and beta provenance.
    # Reapplying a tree replaces its own annotations instead of duplicating them.
    extras = [name for name in read_call_header(args.calls)
              if name not in CALL_HEADER and name not in TREE_HEADER]
    output_header = CALL_HEADER + extras + TREE_HEADER
    out = op_write(args.out)
    out.write("\t".join(output_header) + "\n")

    mode = model.get("mode", "replace")
    print(f"[info] режим модели: {mode}", file=sys.stderr)

    p = model["params"]
    if args.no_damp:
        scale, sup_req, lb_req = 1.0, p["min_leaf_support"], p["min_precision_lb"]
        print("[info] затухание по глубине ОТКЛЮЧЕНО", file=sys.stderr)
    else:
        scale = damping_factor(norm["med_comp_cov"],
                               args.damp_ref_depth, args.damp_off_depth)
        sup_req, lb_req = damped_requirements(
            scale, p["min_leaf_support"], p["min_precision_lb"])
        print(f"[info] медиана комплементарной цепи {norm['med_comp_cov']:.1f} -> "
              f"вклад дерева {100*scale:.0f}% "
              f"(полный до {args.damp_ref_depth:g}, ноль от {args.damp_off_depth:g})",
              file=sys.stderr)
        if scale <= 0:
            print("[info] покрытие высокое — дерево молчит, вызовы правила "
                  "проходят как есть", file=sys.stderr)
        else:
            print(f"[info] требования к листу: опора >= {sup_req}, "
                  f"Wilson LB >= {lb_req:.3f}", file=sys.stderr)

    changed = Counter()
    dist = Counter()
    damped = 0
    for rec, test in zip(recs, is_test):
        if (rec["gt_status"] == "accepted"
                or (mode == "uncertain-only" and rec["call_rule"] != "uncertain")):
            # A binary tree cannot overturn an accepted diploid genotype, even
            # in replace mode. Historical confident rule calls retain their
            # original uncertain-only protection as well.
            lab = rec["call_rule"]
            leaf = {"n": 0, "precision_snp": float("nan")}
        else:
            lab, leaf = predict(tree, featurise(rec, norm))
            if lab != "uncertain":
                lb = leaf["lb_snp"] if lab == "SNP" else leaf["lb_meth"]
                if leaf["n"] < sup_req or lb < lb_req:
                    lab = "uncertain"      # затухание: лист не дотянул до порога
                    damped += 1
        dist[lab] += 1
        if lab != rec["call_rule"]:
            changed[f"{rec['call_rule']} -> {lab}"] += 1
        row = dict(rec["fields"])
        row["call"] = lab
        if "gt_status" in row and rec["gt_status"] not in ("accepted", "legacy"):
            # A tree-only SNP/non-SNP classification does not resolve genotype
            # or supply a valid correction. Never promote beta_raw to beta.
            # Explicit legacy mode retains its documented uncorrected beta.
            row["beta"] = "nan"
            if "beta_status" in row:
                row["beta_status"] = row["beta_status"] or "genotype_uncertain"
        prec = leaf["precision_snp"]
        row["call_rule"] = row.get("call_rule", rec["call_rule"])
        row["split"] = "test" if test else "train"
        row["leaf_n"] = str(leaf["n"])
        row["leaf_prec"] = "nan" if not math.isfinite(prec) else f"{prec:.4f}"
        out.write("\t".join(row.get(name, "") for name in output_header) + "\n")
    out.close()

    print(f"[info] решения дерева: {dict(dist)}", file=sys.stderr)
    if damped:
        print(f"[info] затуханием снято решений: {damped:,}", file=sys.stderr)
    if changed:
        print("[info] изменения относительно правила:", file=sys.stderr)
        for k, v in changed.most_common():
            print(f"        {k:28s} {v:,}", file=sys.stderr)
    print(f"[done] записано: {args.out}", file=sys.stderr)


# ============================================================ CLI

def main():
    ap = argparse.ArgumentParser(
        description="Решающее дерево SNP vs метилирование поверх compstrand-каллера")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="обучить дерево на симуляции с ground truth")
    t.add_argument("--calls", required=True, nargs="+",
                   help="выход taps_caller_compstrand[_gt].py (.tsv[.gz]); можно "
                        "несколько прогонов — они объединяются в один пул")
    t.add_argument("--truth-snps", required=True, nargs="+",
                   help="truth_snps.tsv симуляции — по одному на каждый --calls, "
                        "в том же порядке")
    t.add_argument("--model", required=True, help="куда записать модель (.json)")
    t.add_argument("--report", default=None, help="человекочитаемый дамп правил")
    t.add_argument("--mode", choices=["uncertain-only", "replace"],
                   default="uncertain-only",
                   help="uncertain-only (по умолчанию): дерево разбирает только то, "
                        "что правило не смогло — recall может лишь вырасти. "
                        "replace: дерево решает всё с нуля (не монотонно)")
    # Положительный класс редкий (порядка 0.1% сайтов), поэтому чистые области
    # признакового пространства маленькие по определению. Крупные min_samples_*
    # физически не дают их вырезать: лист «71 SNP + 9 метилирований» не разделить,
    # если любой отрез должен оставлять >= 15 объектов с каждой стороны.
    # Обязывающая гарантия точности — не эти пороги, а измеренная на ОТЛОЖЕННЫХ
    # блоках precision в validate_snp_tree.py.
    t.add_argument("--max-depth", type=int, default=8)
    t.add_argument("--min-samples-split", type=int, default=10)
    t.add_argument("--min-samples-leaf", type=int, default=4)
    t.add_argument("--min-gain", type=float, default=1e-5)
    t.add_argument("--max-bins", type=int, default=256,
                   help="сколько границ-кандидатов смотреть на признак в узле "
                        "(0 — все; влияет только на скорость)")
    t.add_argument("--min-leaf-support", type=int, default=5,
                   help="минимум наблюдений в листе, чтобы он вообще выносил решение")
    t.add_argument("--min-precision-lb", type=float, default=0.5,
                   help="нижняя граница Уилсона на точность листа — страховка от "
                        "чистых, но крошечных листьев. Поднимайте, если на "
                        "отложенной части появились ложные срабатывания")
    t.add_argument("--region", default=None,
                   help="окно симуляции chrom:start-end — вне него ground truth "
                        "не определён, обучаться там нельзя")
    t.add_argument("--block", type=int, default=100_000, help="размер блока сплита, б")
    t.add_argument("--test-frac", type=float, default=0.3)
    t.add_argument("--seed", type=int, default=42)
    t.set_defaults(func=cmd_train)

    a = sub.add_parser("apply", help="применить обученное дерево к вызовам")
    a.add_argument("--calls", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("-O", "--out", required=True)
    a.add_argument("--depth-norm", choices=["from-data", "from-model"],
                   default="from-data",
                   help="от чьей медианной глубины считать нормировку признаков: "
                        "from-data (по применяемому образцу — даёт перенос между "
                        "покрытиями) или from-model (как на обучении)")
    a.add_argument("--damp-ref-depth", type=float, default=4.0,
                   help="медиана комплементарной цепи, до которой дерево работает "
                        "в полную силу")
    a.add_argument("--damp-off-depth", type=float, default=16.0,
                   help="медиана, начиная с которой дерево молчит совсем: там "
                        "правило уже забирает всё, а низкое локальное покрытие "
                        "означает не малую выборку, а неполадку")
    a.add_argument("--no-damp", action="store_true",
                   help="отключить затухание (для замеров «как было»)")
    a.set_defaults(func=cmd_apply)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
