#!/bin/bash
#SBATCH --job-name=sarek
#SBATCH --partition=long
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=sarek.out
#SBATCH --error=sarek.err

conda activate nextflow_env

nextflow run /home/vzolotova/.nextflow/assets/nf-core/sarek/main.nf -profile conda,slurm --input /home/vzolotova/Wolf/samplesheet.csv --outdir /home/vzolotova/Wolf/results --igenomes_ignore --fasta /home/vzolotova/Wolf/ncbi_dataset/data/GCF_000001635.27/GRCm39_clean.fa --tools haplotypecaller --skip_tools baserecalibrator

