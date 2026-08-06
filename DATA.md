# Данные

Все датасеты работы находятся в открытом доступе. В репозитории они не хранятся —
ниже аккешены и команды для скачивания.

## Секвенирование

| Датасет | Аккешен | Что это | Где используется |
|---|---|---|---|
| TAPS, мышь | `SRR8145389` | WGS TAPS, парные риды, GRCm39 | 03, 04, 05 |
| BS, мышь | `SRR6918157` | бисульфитное секвенирование, парные риды | 03 |
| λ / pUC19 spike-in | `GSE225975` | 35 образцов: `GSM7061096`–`GSM7061157` | 02 |

Серия GSE225975 покрывает контролируемые уровни метилирования **0 % / 50 % / 100 % mCpG**
(а также mGpC и unmeth) для пяти протоколов: `no_deam`, `BS`, `DM`, `TAPS`, `TAPSb`,
плюс образцы TET / A3A / borane. Именно она задаёт эталон эффективности конверсии.

```bash
conda activate sra_tut

# риды из SRA
fasterq-dump --split-files --threads 8 SRR8145389
fasterq-dump --split-files --threads 8 SRR6918157

# λ/pUC19: supplementary-файлы серии целиком
wget 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE225nnn/GSE225975/suppl/GSE225975_RAW.tar'
tar -xf GSE225975_RAW.tar
```

## Референсы

| Геном | Сборка | Используется |
|---|---|---|
| Мышь | GRCm39, `GCF_000001635.27` | 03, 04, 05 — выравнивание реальных данных |
| Человек | GRCh38.p14, `GCF_000001405.40` | 01 — симуляция (chr19 = `NC_000019.10`) |
| Фаг λ / pUC19 | `sequence.fasta` из GSE225975 | 02 — spike-in контроль |

```bash
conda activate ncbi_datasets

# человек, только chr19 — этим же занимается 01_simulator/setup_human.sh
datasets download genome accession GCF_000001405.40 \
    --include genome --chromosomes 19 --filename human_chr19.zip

# мышь целиком
datasets download genome accession GCF_000001635.27 \
    --include genome --filename mouse_GRCm39.zip
```

> В FASTA-заголовках RefSeq хромосомы названы аккешенами, а не `chr19`. В конфигах
> симулятора `region:` обязан начинаться с версионного аккешена:
> `chr1 = NC_000001.11`, `chr19 = NC_000019.10`, `chrX = NC_000023.11`, `chrY = NC_000024.10`.

## Индексы и промежуточные файлы

Не хранятся и не выкладываются — воспроизводятся из референсов:

- BSBolt-индекс: `bsbolt Index -G <ref.fa> -DB bolt_index`
- Bismark-индекс: `bismark_genome_preparation <ref_dir>`
- BAM / CGmap / bedGraph / parquet — выход этапов 03–05 (см. [README.md](README.md))

Объём полного набора промежуточных данных — около **150 ГБ**, поэтому вне сервера он
не переносится.

## Инструменты

Bismark 0.24.2, BSBolt, rastair, ART (`art_illumina`, профиль HS25), samtools,
trimmomatic, nextflow + nf-core/sarek.
