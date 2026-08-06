#!/usr/bin/env bash
# One-shot helper: download human chr19 (GRCh38.p14) and run a small TAPS smoke test.
# Run AFTER the conda env (python+numpy+pysam+pyyaml+art+samtools+ncbi-datasets-cli) is
# active and `pip install -e .` has been done. Re-runnable.
set -euo pipefail
cd "$(dirname "$0")"

REF_DIR="ref/human"
FNA="$REF_DIR/ncbi_dataset/data/GCF_000001405.40/GCF_000001405.40_GRCh38.p14_genomic.fna"

command -v art_illumina >/dev/null || { echo "art_illumina not on PATH; activate the conda env"; exit 1; }
command -v datasets     >/dev/null || { echo "NCBI 'datasets' not on PATH; conda install ncbi-datasets-cli"; exit 1; }

if [ ! -f "$FNA" ]; then
  echo ">> downloading human chr19 (GRCh38.p14, GCF_000001405.40) ..."
  datasets download genome accession GCF_000001405.40 --include genome --chromosomes 19 --filename /tmp/human_chr19.zip
  rm -rf "$REF_DIR" && mkdir -p "$REF_DIR"
  unzip -o /tmp/human_chr19.zip -d "$REF_DIR" >/dev/null
fi
echo ">> genome ready: $FNA"
head -1 "$FNA"   # expect: >NC_000019.10 ...

ABS_FNA="$(cd "$(dirname "$FNA")" && pwd)/$(basename "$FNA")"
echo ">> smoke test: 200 kb of chr19 @10x TAPS ..."
python -m methylsim all --config configs/taps.yaml --outdir out/smoke \
    --reference "$ABS_FNA" --region NC_000019.10:10000000-10200000 \
    --coverage 10 --art-bin art_illumina

echo ">> done. See out/smoke/validation_report.json"
