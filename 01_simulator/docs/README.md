# methylsim — universal methylation read generator

> **This is the hardened, HUMAN-configured copy.** The configs target **human GRCh38.p14**
> (`GCF_000001405.40`, chr19 = `NC_000019.10`) and the code includes robustness fixes for
> server use. To deploy on your server, follow **[SERVER_SETUP.md](SERVER_SETUP.md)**; the
> list of fixes is in **[FIXES.md](FIXES.md)**. The original mouse configs are preserved as
> `configs/*_mouse.yaml`.

Generate synthetic methylation-sequencing reads with **known ground truth** so you can
measure the precision/recall of any downstream methylation- and variant-calling pipeline.

The conversion chemistry is expressed by a single **universal** model, so the same engine
produces **TAPS** (methylated C→T), **WGBS/bisulfite** (unmethylated C→T), **EM-seq** and
**oxBS** by configuration alone.

## Pipeline (see `SPEC.md` for the full contract)

1. **Reference construction** — extract a region from a genome FASTA, insert single-nucleotide
   substitutions (ground truth → `truth_snps.tsv` / `.vcf`), and assign every CpG a
   methylation level β from a **bimodal** Beta mixture (peaks near 0 and 1) — or load a real
   Bismark `.cov`/bedGraph profile (→ `cpg_methylation.tsv` / `.bedGraph`).
2. **Read simulation** — `art_illumina` produces realistic Illumina error/quality profiles
   (methylation-blind), with `-sam` giving exact per-base reference mapping + strand.
3. **Conversion overlay** — the universal engine walks each read's alignment and applies
   `P(convert) = P(state==target)·efficiency + P(state!=target)·residual`
   strand-aware: forward-origin reads convert ref‑C→T, reverse-origin reads convert ref‑G→A.
   `residual` (~0.3–0.5 %) models incomplete conversion. Emits converted `reads_1/2.fq`
   (+ a converted SAM and optional pre-conversion FASTQs).
4. **Validation** — re-derives per-CpG methylation and recovers SNPs from the converted
   reads, reporting Pearson r / MAE / fitted efficiency+residual and naive-vs-conversion-aware
   variant precision/recall.

## Install

```bash
pip install -r requirements.txt           # numpy, pysam, pyyaml (+ pytest to test)
# ART + samtools (external binaries), Apple-Silicon via Rosetta/bioconda:
CONDA_SUBDIR=osx-64 conda create -p ./envs/methylsim -c bioconda -c conda-forge art samtools
```

## Usage

```bash
# full run (build truth + simulate + overlay conversion) then validate, from a config:
python3 -m methylsim all --config configs/taps.yaml \
    --region NC_000019.10:10000000-10200000 --outdir out/taps --coverage 30

# or step-wise:
python3 -m methylsim run      --config configs/taps.yaml --outdir out/taps
python3 -m methylsim validate out/taps          # --reference <path> if the genome moved

# WGBS (opposite polarity) from the same engine:
python3 -m methylsim all --config configs/wgbs.yaml --outdir out/wgbs
```

Output flags: `--keep-unconverted` (also emit pre-conversion FASTQs),
`--keep-intermediates` (keep raw `art.sam`/`art*.fq`; off by default to save disk).

Key overrides: `--protocol {taps,wgbs,emseq,oxbs}`, `--coverage`, `--read-len`, `--n-snps`,
`--seed`, `--single-end`, `--art-bin`.

## Outputs (per run directory)

| File | Meaning |
|---|---|
| `modified_reference.fa` | reference reads are simulated from (SNP-bearing) |
| `truth_snps.tsv` / `.vcf` | ground-truth SNPs (local + genomic coords) |
| `cpg_methylation.tsv` / `.bedGraph` | ground-truth per-CpG β |
| `reads_1.fq` / `reads_2.fq` | converted reads (the deliverable) |
| `unconverted_1/2.fq` | pre-conversion reads (differential analysis) |
| `converted.sam` | converted reads with true alignment (for validation) |
| `truth.json` | full run manifest (config, paths, conversion stats) |
| `validation_report.json` | fidelity + precision/recall metrics |

## Validation (mouse chr19, 200 kb, 20× TAPS, seed 12345)

- Methylation: Pearson(conv‑frac, β) = **0.991**, fitted efficiency **0.995**, residual **0.0035**.
- SNP recovery: naive precision **0.51** / recall **0.99**; conversion-aware precision **0.99**
  — quantifying exactly why methylation-aware variant calling is required.

## Reproducibility

One master `seed` is spawned into independent, platform-stable sub-streams per stage
(`reference`, `methylation`, `conversion`); the same seed reproduces converted reads
bit-for-bit.

## Notes / scope

- A full methylation-aware aligner (Bismark/bwa-meth) is not bundled; the truth files +
  oracle validator constitute the benchmark, and real callers plug in downstream.
- The conversion engine is a pure-Python per-base loop; it is fast for Mb-scale regions
  (used in validation) and scales linearly — for whole large chromosomes expect longer runtimes.
