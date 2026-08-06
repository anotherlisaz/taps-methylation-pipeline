# Running methylsim on your server (HUMAN genome)

This folder is a self-contained, hardened copy of `methylsim` configured for the **human
GRCh38** genome. Copy the whole folder to the server, install deps, download the genome,
run. Big data (genome, outputs, conda env) is created **on the server**, not shipped.

---

## 1. Copy this folder to the server

The folder is tiny (~0.2 MB of code/configs). From your laptop:

```bash
rsync -avz --exclude='__pycache__' --exclude='*.pyc' --exclude='.venv' \
  ~/Desktop/methylsim-human/  user@server:/opt/methylsim/
```

Resulting layout on the server:

```
/opt/methylsim/
├── methylsim/        # the package (hardened)
├── configs/          # taps.yaml, wgbs.yaml  (HUMAN);  *_mouse.yaml kept for reference
├── tests/            # pytest suite (185 pass; +10 ART/genome e2e run once ART is installed)
├── requirements.txt  pyproject.toml  README.md  SPEC.md  FIXES.md  SERVER_SETUP.md
├── setup_human.sh    # one-shot: download genome + smoke test (optional helper)
├── ref/              # created on the server: human genome goes here
└── out/              # created by runs
```

## 2. Install dependencies (Linux x86-64)

`art_illumina` and `samtools` are **not** pip-installable; get them from bioconda. One
conda env holds both the Python deps and the binaries:

```bash
# Miniforge if no conda yet:
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p $HOME/miniforge3 && source $HOME/miniforge3/etc/profile.d/conda.sh

# one env: Python deps + ART + samtools + the NCBI datasets CLI
mamba create -y -n methylsim -c conda-forge -c bioconda --strict-channel-priority \
  python=3.11 numpy pysam pyyaml pytest art samtools ncbi-datasets-cli
conda activate methylsim

cd /opt/methylsim && pip install -e .     # installs the `methylsim` package + console script
```

Verify:

```bash
art_illumina --help >/dev/null && echo "ART ok"
samtools --version | head -1
python -c "import numpy, pysam, yaml; print('py deps ok')"
pytest -q          # expect: all pass; ART-based end-to-end tests run too once ART is present
```

> `art` (bioconda) provides `art_illumina` (v3.19.x). Drop the macOS-only
> `CONDA_SUBDIR=osx-64` / Rosetta tricks from the old README — Linux uses native builds.

## 3. Download the HUMAN genome (GRCh38.p14, GCF_000001405.40)

```bash
cd /opt/methylsim
# whole genome (~3.1 GB unzipped):
datasets download genome accession GCF_000001405.40 --include genome --filename human.zip
unzip human.zip -d ref/human
# -> ref/human/ncbi_dataset/data/GCF_000001405.40/GCF_000001405.40_GRCh38.p14_genomic.fna
```

Faster/smaller alternatives:
```bash
# only chr19 (header is still NC_000019.10, so the configs work unchanged):
datasets download genome accession GCF_000001405.40 --include genome --chromosomes 19 --filename human_chr19.zip
# or FTP, no datasets tool:
wget 'https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/405/GCF_000001405.40_GRCh38.p14/GCF_000001405.40_GRCh38.p14_genomic.fna.gz' && gunzip *_genomic.fna.gz
```

`setup_human.sh` automates the chr19 download + a 200 kb smoke run if you prefer.

## 4. Point the configs at the genome

`configs/taps.yaml` and `configs/wgbs.yaml` already target human chr19. Just confirm/adjust:

- `reference:` — path to the downloaded `*_genomic.fna`. **Use an absolute path** (e.g.
  `/opt/methylsim/ref/human/.../GCF_000001405.40_GRCh38.p14_genomic.fna`) — `validate`
  re-opens this exact path.
- `region:` — a versioned RefSeq accession + window, e.g. `NC_000019.10:10000000-12000000`.

Human chromosome accessions: `chr1=NC_000001.11  chr19=NC_000019.10  chrX=NC_000023.11  chrY=NC_000024.10`
(pattern `NC_0000NN.V`; X=23, Y=24).

## 5. Run

```bash
conda activate methylsim && cd /opt/methylsim

# full pipeline + validation:
python -m methylsim all --config configs/taps.yaml --outdir out/taps \
    --region NC_000019.10:10000000-10200000 --coverage 30 --art-bin art_illumina

# step-wise:
python -m methylsim run      --config configs/taps.yaml --outdir out/taps --art-bin art_illumina
python -m methylsim validate out/taps        # add --reference <path> if the genome moved

# WGBS (opposite polarity, same engine):
python -m methylsim all --config configs/wgbs.yaml --outdir out/wgbs --art-bin art_illumina
```

Useful flags: `--keep-unconverted` (also write pre-conversion FASTQs),
`--keep-intermediates` (keep raw `art.sam`/`art*.fq`; off by default to save tens of GB),
`--single-end`, `--n-snps`, `--read-len`, `--seed`.

## 6. Pre-flight checklist

```bash
conda activate methylsim
head -1 ref/human/ncbi_dataset/data/GCF_000001405.40/*_genomic.fna   # header == region chrom?
grep -E 'reference:|region:' configs/taps.yaml                        # absolute path? NC_ accession w/ version?
python -m methylsim all --config configs/taps.yaml --outdir out/smoke \
    --region NC_000019.10:10000000-10050000 --coverage 5 --art-bin art_illumina   # ~seconds
```

## Server gotchas (already handled, but good to know)

- **Read-only genome dir** — if the genome lives on a read-only mount, methylsim now
  indexes a symlink in the writable `outdir` instead of failing. (You can still pre-build
  the index with `samtools faidx <genome.fna>` for speed.)
- **`region` must match a FASTA header exactly** — use the full versioned accession
  (`NC_000019.10`, not `chr19`/`NC_000019`); the error now suggests near-matches.
- **Don't move/delete the genome between `run` and `validate`** — `validate` reads the
  original genome by the absolute path in `truth.json`; if it moved, pass `--reference`.
- **Scale** — conversion is a single-threaded pure-Python per-base loop (progress is
  printed to stderr every 100k reads). For a first run use a bounded `region` (≤ a few Mb)
  and modest coverage. Validation computes genome-wide variant precision only for regions
  ≤ 15 Mb (larger → recall-only, noted in the report).
- **Disk** — converted `reads_*.fq` + `converted.sam` are large at high coverage; raw ART
  intermediates are deleted automatically after conversion (use `--keep-intermediates` to
  keep them).
