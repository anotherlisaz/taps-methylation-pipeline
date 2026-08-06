#!/bin/bash
#SBATCH --job-name=sarek
#SBATCH --partition=long
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=sarek.%j.out
#SBATCH --error=sarek.%j.err

# =========================
# Настройки пайплайна
# =========================
WORKDIR=/home/vzolotova/Wolf/results/work  # рабочая директория для Nextflow
RESULTS=/home/vzolotova/Wolf/results      # директория для результатов
SAMPLESHEET=/home/vzolotova/Wolf/samplesheet.csv
FASTA=/home/vzolotova/Wolf/ncbi_dataset/data/GCF_000001635.27/GRCm39_clean.fa
SAREK_PIPELINE=/home/vzolotova/.nextflow/assets/nf-core/sarek/main.nf

# Создание директорий при необходимости
mkdir -p "$RESULTS"
mkdir -p "$WORKDIR"

# =========================
# Запуск Nextflow пайплайна
# =========================
nextflow run "$SAREK_PIPELINE" \
  -profile conda \
  --input "$SAMPLESHEET" \
  --outdir "$RESULTS" \
  --work-dir "$WORKDIR" \
  --igenomes_ignore \
  --fasta "$FASTA" \
  --tools haplotypecaller \
  --skip_tools baserecalibrator
