# Hardening changelog (methylsim-human)

This copy fixes the weak spots found in a multi-agent adversarial review of the original
`methylsim`, and adapts the configuration for the **human GRCh38** genome. Every fix is
backward-compatible: the original test suite still passes, and 3 new tests lock in the new
behavior (**185 tests pass**; the 10 ART/genome end-to-end tests skip without ART/genome).

## Correctness / data integrity (file-mode methylation profiles)

These matter specifically because the human runs are meant to load **real Bismark
profiles** (`methylation.mode: file`).

1. **Cross-chromosome position collision** — `_load_profile` keyed betas by genomic
   position only, ignoring the chromosome column. A genome-wide human profile would let
   position *p* on `chr1` overwrite position *p* on `chr19`. → now filtered to the run's
   contig (`_load_profile(path, chrom)`).
2. **Bottom-strand calls discarded** — a Bismark **cytosine report** reports each CpG per
   strand; only the top-strand C was ever read. → added a strand-aware 7-column branch
   that folds `-`-strand rows onto the top-strand C (`pos-1`).
3. **Percent-vs-fraction mis-scaling** — the old `if val>1: /=100` heuristic mis-read low
   Bismark percentages (e.g. `0.5%` written as `0.5`) as 50% methylation. → `.cov`
   column 4 is now always treated as a percentage; bedGraph scale is inferred once per
   file. (One test row that encoded the buggy assumption was corrected.)
4. **Crash on a single bad row** — non-numeric / `NA` / header rows in a profile aborted
   the whole load. → malformed rows (and `NaN`) are skipped.

## Robustness on a server

5. **Read-only genome directory** — `pysam.faidx` writes the `.fai` next to the FASTA;
   on a read-only shared genome mount this aborted the run. → new `utils.ensure_faidx`
   indexes a symlink in the writable `outdir` instead (used by `reference.py` and
   `validate.py`); clear error if neither location is writable.
6. **Missing/moved original reference at validate time** — `validate` opened the absolute
   genome path from `truth.json` with no check. → existence check + actionable error +
   new `validate(..., reference_override=...)` / `validate --reference <path>`.
7. **Unhelpful "contig not in reference"** — now reports the contig count, `difflib`
   near-matches, and the GRCh38 "use `NC_000019.10`, not `chr19`" hint.
8. **Leaked FASTA handles on exception** — `pysam.FastaFile` opens are now `with`-blocks
   in `reference.py`, `validate.py`, `conversion.py`.
9. **All-N / empty region** — stage 1 prints a stderr warning; the validation report adds
   a `note` when no covered CpGs exist (instead of silently all-`None` metrics).
10. **Negative seed** — crashed deep inside numpy `SeedSequence`. → rejected early in
    `RunConfig.__post_init__` and guarded in `spawn_rng`.

## Config / CLI usability

11. **Opaque errors on typo'd config keys** — an unknown key (`covarage`, `referance`,
    bad protocol `base`) raised a bare `TypeError`/`KeyError`. → friendly `ValueError`
    listing allowed keys; `from_dict` also rejects non-mapping/`None` configs.
12. **CLI overrides skipped validation** — e.g. `--read-len 400` with default
    `frag_mean 350` (paired) was silently accepted, then broke ART. → overrides re-run
    the `SimConfig`/`SnpModel` validators and fail fast.
13. **`extra_args` footguns** — a scalar string `extra_args` was exploded into characters
    and passed to ART; `extra_args` could also override engine-managed flags (`-o`, `-i`,
    …). → validated as a list of strings; reserved ART flags are rejected.

## Reproducibility / scale / observability

14. **Toolchain not pinned in the manifest** — `truth.json` recorded only the ART command.
    → now also records the ART version + resolved binary and a `versions` block
    (`numpy`, `methylsim`), so a run is reproducible across machines.
15. **Silent multi-hour conversion** — `convert_sam` prints progress to stderr every
    100k reads (determinism unchanged; the RNG draw order is untouched).
16. **Disk blow-up on chromosome-scale runs** — raw ART intermediates (`art.sam`,
    `art*.fq`) are deleted after a successful conversion by default (`--keep-intermediates`
    to keep), and pre-conversion FASTQs are now opt-in (`--keep-unconverted`).

## Human-genome adaptation

17. **Configs retargeted to GRCh38** — `configs/taps.yaml` / `configs/wgbs.yaml` point at
    `GCF_000001405.40` and `NC_000019.10`; the original mouse configs are kept as
    `configs/*_mouse.yaml`. See `SERVER_SETUP.md`.

## Verified

- `pytest -q` → 185 passed, 10 skipped (ART/genome e2e) locally.
- A synthetic end-to-end (perfect tiled reads, stand-in for ART) on a **read-only**
  `NC_000019.10`-named genome: pipeline + validation pass, Pearson(est,β)=0.991, fitted
  efficiency 0.993 / residual 0.0021, naive SNP precision 0.05 vs conversion-aware 1.00 —
  i.e. the read-only fallback, manifest, conversion and validator all work on the human
  contig naming. (The real ART end-to-end will run once `art_illumina` is installed.)
