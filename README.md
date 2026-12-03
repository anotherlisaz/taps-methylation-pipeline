# Детекция 5mC по TAPS-данным: симуляция, валидация, сравнение инструментов

**TAPS** (TET-assisted pyridine borane sequencing)
переводит **метилированный** цитозин в тимин — полярность, обратная бисульфитной конверсии,
где C→T идёт по **неметилированным** позициям. Из-за этого стандартные BS-инструменты
(Bismark, BSBolt) на TAPS-данных дают систематически смещённые оценки, а специализированный
`rastair` имеет собственные дефекты.

Работа состоит из пяти частей:

1. **Симулятор `methylsim`** — генерирует риды с *известным* ground truth (per-CpG β и SNP),
   одним движком выражая TAPS / WGBS / EM-seq / oxBS через конфиг.
2. **λ/pUC19 spike-in контроль** — по эталонным образцам с 0 % / 50 % / 100 % mCpG измеряется
   реальная эффективность конверсии протоколов (no_deam, BS, DM, TAPS, TAPSb).
3. **Реальные данные** — полный прогон на SRR8145389 (мышь, TAPS): тримминг, выравнивание,
   вызов метилирования, вызов вариантов через nf-core/sarek.
4. **Сравнение инструментов** — Bismark vs BSBolt vs rastair на одних и тех же ридах.
5. **Собственный TAPS-caller** — вызов метилирования с учётом полярности TAPS,
   генотипирование C/T и G/A по комплементарной исходной цепи и поправка β
   для диплоидной гетерозиготы, плюс анализ rastair.

> **Данные в репозитории не хранятся.** Все исходные датасеты публичны (SRA / GEO / NCBI) —
> аккешены и команды скачивания в [DATA.md](DATA.md). Промежуточные BAM/CGmap/FASTQ
> воспроизводятся скриптами ниже.

---

## Структура

```
diploma/
├── 01_simulator/          methylsim — генератор ридов с ground truth
│   ├── methylsim/         пакет: reference, methylation, simulate, conversion, validate
│   ├── configs/           taps / wgbs (human + mouse), scale, snp_hm
│   ├── tests/             pytest
│   ├── docs/              SPEC.md (полный контракт), README, FIXES, SERVER_SETUP
│   ├── compare_meth.py    сверка вызванного метилирования с ground truth
│   └── setup_human.sh     скачивание chr19 GRCh38.p14 + smoke-тест
├── 02_lambda_spikein/     λ/pUC19: эффективность конверсии протоколов
├── 03_real_data/          SRR8145389 (TAPS) / SRR6918157 (BS): тримминг, sarek, анализ
├── 04_tool_comparison/    Bismark vs BSBolt vs rastair
├── 05_taps_caller/        собственный caller + разбор дефектов rastair
└── 06_statistics/         бутстрэп-CI, ранговая корреляция, ROC/AUC
```

---

## Этапы

### 01 — Симулятор `methylsim`

Конверсия задана одной универсальной формулой, поэтому протокол — это конфиг, а не отдельный код:

```
P(convert) = P(state == target)·efficiency + P(state != target)·residual
```

`target = methylated` даёт TAPS, `target = unmethylated` — WGBS. Риды генерирует `art_illumina`
(профиль HS25, methylation-blind), конверсия накладывается поверх ART-SAM с учётом цепи
происхождения: forward-риды конвертируют ref-C→T, reverse — ref-G→A.

```bash
conda activate methylsim
cd 01_simulator && pip install -e .

# полный прогон TAPS на chr19 человека + валидация
python -m methylsim all --config configs/taps.yaml \
    --region NC_000019.10:10000000-12000000 --outdir out/taps --coverage 30

# тот же движок, обратная полярность
python -m methylsim all --config configs/wgbs.yaml --outdir out/wgbs

pytest tests/
```

Выход: `truth_snps.tsv/.vcf`, `cpg_methylation.tsv/.bedGraph` (ground truth), `reads_1/2.fq`.
Полный контракт этапов — в [docs/SPEC.md](01_simulator/docs/SPEC.md).

### 02 — λ/pUC19 spike-in

`lambda_analysis.ipynb` разбирает Bismark CX-репорты по 35 образцам GSE225975 и сравнивает
измеренный уровень метилирования с заложенным (0 / 50 / 100 % mCpG) в разрезе контекстов
CpG / CHG / CHH. `annotate_bedgraph_batch.py` — пакетная аннотация bedGraph.

### 03 — Реальные данные

```bash
bash trim.sh          # trimmomatic PE, ILLUMINACLIP TruSeq3-PE
sbatch run_sarek.sh   # nf-core/sarek, haplotypecaller, GRCm39
```

`analysis_bsbolt.ipynb` / `analysis_bsbolt_UN.ipynb` — корреляция между образцами и
сравнение протоколов. `sarek2.sh` — вариант запуска с изменёнными ресурсами SLURM.

### 04 — Сравнение инструментов

`bismark_vs_bsbolt_vs_rastair.ipynb` — согласованность per-CpG оценок трёх инструментов на
одних ридах SRR8145389: корреляция, Bland–Altman, расхождения по покрытию.

### 05 — Собственный TAPS-caller

| Файл | Назначение |
|---|---|
| `taps_caller.py` | вызов метилирования и диплоидного генотипа; общий движок с двумя следующими скриптами |
| `taps_caller_compstrand.py` | основной совместимый вход в тот же caller |
| `taps_caller_compstrand_gt.py` | тот же caller; `--snps` для замены фиксированных вариантов в контексте доступен только в legacy-режиме |
| `diploid_genotype.py` | likelihoods трёх генотипов, проверки модели и поправка β для гетерозиготы |
| `fragment_evidence.py` | исходная цепь, качества, объединение перекрывающихся mates и проверка CpG-контекста |
| `caller_common.py` | общий CLI и расширенная TSV-схема |
| `rastair_calibration.py` | калибровка порогов rastair |
| `rastair_weakspots.py` | поиск позиций систематической ошибки |
| `rastair_defectA.py` | разбор дефекта A |
| `compare_snp.py` | naive vs conversion-aware вызов вариантов |
| `taps_snp_tree.py` | решающее дерево, разбирающее зону `uncertain` правила |
| `validate_snp_tree.py` | валидация дерева с блокирующей проверкой точности |

По умолчанию caller различает `C/C`, `C/T`, `T/T` (и `G/G`, `G/A`, `A/A`
для другой цепи). Поправка β у принятой гетерозиготы следует документированной
эвристике Rastair с равным вкладом аллелей. Исходная доля конверсии сохраняется
в `beta_raw`; при неопределённом генотипе или отсутствии исходного C-аллеля
`beta=nan`. Дерево сохраняет генотипы и не заменяет неопределённую β сырой долей.

```bash
python 05_taps_caller/taps_caller_compstrand.py \
    -I sample.bam -G reference.fa -O calls.diploid.tsv.gz

python -m unittest discover -s 05_taps_caller/tests -v
```

Нужны индексированные BAM/FASTA и `pysam`. Для BAM без Bismark `XG` предполагается
направленная библиотека с известной связью R1 и исходной цепи. Допущения,
параметры, новые поля и тесты описаны в
[05_taps_caller/README.md](05_taps_caller/README.md).

Прежнее пороговое правило доступно через `--genotype-mode legacy`. Опубликованные
здесь результаты дерева (precision 1.000; recall 0.714 → 1.000 на 8× и
0.815 → 0.963 на 12×) относятся к прежнему правилу и прежним симуляциям.
Они **не являются валидацией нового диплоидного caller**.

### 06 — Статистика

`ci_bootstrap.py` — бутстрэп-доверительные интервалы, `ci_rho_auc.py` — ранговая корреляция и
AUC с CI, `ci_fig1.py` — сводный рисунок.

---

## Окружение

Работа выполнялась на вычислительном кластере (SLURM). Conda-окружения:

| Окружение | Для чего |
|---|---|
| `methylsim` | симулятор: python ≥3.9, numpy, pysam, pyyaml, art, samtools |
| `bismark` / `bsbolt_clean` | выравнивание и вызов метилирования |
| `rastair_env` | rastair |
| `taps_py` / `meth_analysis` | анализ, ноутбуки |
| `trimm` | trimmomatic |
| `nextflow_env` | nf-core/sarek |
| `ncbi_datasets` / `sra_tut` | скачивание данных |

Python-зависимости симулятора — `01_simulator/requirements.txt`.
Внешние бинарники (`art_illumina`, `samtools`) ставятся через bioconda, не через pip.
