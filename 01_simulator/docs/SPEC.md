# methylsim — Universal methylation read generator

A pipeline that builds a **ground-truth reference** with known SNPs and known per-CpG
methylation, simulates realistic Illumina reads with a standard simulator (ART), and
then overlays a **universal conversion logic** (TAPS, WGBS/bisulfite, EM-seq, oxBS) on
top of the reads. The truth files let you measure precision/recall of any downstream
methylation- and variant-calling pipeline.

The biological sample shipped alongside (`SRR8145389`, mouse GRCm39, Bismark) uses
**TAPS**: *methylated* cytosine is converted to thymine — the opposite polarity of
bisulfite. The conversion engine is parameterised so either polarity (and anything in
between) is expressed by config alone.

## Stages

1. **Reference construction** (`reference.py`, `methylation.py`)
   - Extract a region (`chrom` or `chrom:start-end`) from a genome FASTA (pysam).
   - Insert single-nucleotide substitutions (SNPs) at random non-`N` positions,
     respecting a transition/transversion ratio. SNPs are substitutions only → no
     coordinate shift, so original- and modified-reference coordinates coincide 1:1.
   - Write the modified reference FASTA (reads are simulated from this) plus ground
     truth: `truth_snps.tsv`, `truth_snps.vcf`.
   - Assign every CpG (a `CG` dinucleotide; methylation is symmetric across strands) a
     methylation level β ∈ [0,1]. Default model is **bimodal**: a two-component Beta
     mixture with peaks near 0 and 1 (`w_high·Beta(a_hi,b_hi) + (1-w_high)·Beta(a_lo,b_lo)`).
     A real profile (Bismark `.cov` / bedGraph) can be loaded instead; uncovered CpGs
     fall back to a bimodal draw. Non-CpG cytosines get `noncpg_level` (≈0).
   - Write `cpg_methylation.tsv` + `.bedGraph` (ground truth, keyed by the top-strand C
     position of each CpG; both strands share β).

2. **Read simulation** (`simulate.py`)
   - Wrap `art_illumina` (`-ss HS25 -sam -na`, paired or single end). ART produces a
     realistic error/quality profile but is methylation-blind. We keep the SAM
     alignment (`-sam`) which gives exact per-base reference mapping and strand.

3. **Conversion overlay** (`conversion.py`)  — the universal engine
   - Parse the ART SAM (alignment to the modified reference; coordinates are forward-ref).
   - Per read, `is_reverse = FLAG & 0x10` marks the strand of origin.
   - Per-cytosine conversion probability (universal):
     `P(convert) = P(state = target)·efficiency + P(state = non-target)·residual`
     - **TAPS / oxBS**: target = methylated  → `P = m·eff + (1-m)·resid`
     - **WGBS / EM-seq**: target = unmethylated → `P = (1-m)·eff + m·resid`
     - `efficiency` ≈ 0.99–0.997, `residual` ≈ 0.003–0.005 (incomplete-conversion noise).
   - Strand-aware application in forward-ref SEQ space:
     - forward-origin read: at a reference **C**, if read base is `C`, convert `C→T`.
     - reverse-origin read: at a reference **G**, if read base is `G`, convert `G→A`
       (this is a bottom-strand C→T seen in forward-ref orientation).
   - CpG methylation `m = β` keyed by the top-strand C position (`j` for forward C at
     `j`; `j = p-1` for reverse G at `p`). Non-CpG cytosines use `noncpg_level`.
   - Conversion substitutes bases only; CIGAR/POS are unchanged, so the same alignment
     still describes the read. We emit converted `reads_1.fq`/`reads_2.fq`
     (FASTQ orientation: `SEQ` if forward, `revcomp(SEQ)` if reverse; QUAL reversed for
     reverse) **and** a converted SAM (forward-ref SEQ replaced) for validation.

4. **Validation** (`validate.py`)
   - **Methylation fidelity**: from the converted SAM, per CpG observed methylation =
     `(#T over forward-C + #A over reverse-G) / coverage`; compare to β
     (Pearson r, MAE, regression slope ≈ efficiency). Min-coverage filter.
   - **Conversion-rate check**: at β≈1 CpGs measure realized efficiency; at β≈0 CpGs
     measure realized residual; compare to configured values.
   - **SNP recovery (oracle)**: using SAM coordinates, allele-count each truth position;
     call alt if `alt_frac ≥ thr` and `depth ≥ min_depth`; precision/recall vs truth.
     Conversion-aware variant: positions where the alt equals the conversion product of
     the ref base in a convertible context are flagged (these are the sites a naive,
     methylation-unaware caller confuses) so the report shows both naive and
     conversion-aware recall.
   - Write `validation_report.json` + a printed summary.

## Public interfaces (the implementation contract)

```python
# config.py
@dataclass ConversionProtocol(name, target_state: "methylated"|"unmethylated",
                              efficiency: float, residual: float,
                              noncpg_level: float = 0.0)
   .prob_convert(m: float) -> float
   BUILTINS: dict[str, ConversionProtocol]   # "taps","wgbs","emseq","oxbs"
@dataclass MethylationModel(mode:"bimodal"|"file", w_high, a_hi,b_hi, a_lo,b_lo,
                            profile_path: str|None, noncpg_level: float)
@dataclass SnpModel(mode:"count"|"rate", count:int|None, rate:float|None, ti_tv:float)
@dataclass SimConfig(simulator:"art", art_bin, profile, read_len, coverage, paired,
                     frag_mean, frag_sd, seed, extra_args:list)
@dataclass RunConfig(reference, region, outdir, seed, protocol, methylation, snp, sim)
   .load(path) / .from_dict(d)             # JSON or YAML

# reference.py
build_modified_reference(run: RunConfig, rng) -> dict
    # writes modified_reference.fa(+.fai), truth_snps.tsv, truth_snps.vcf
    # returns {contig, chrom, start0, end0, length, seq, snps:[...], paths:{...}}

# methylation.py
assign_methylation(seq, model, rng, chrom, start0, contig, outdir) -> dict
    # returns {betas: {local_c_pos:int -> beta:float}, n_cpg, paths:{tsv,bedgraph}}
    # writes cpg_methylation.tsv + .bedGraph

# conversion.py
class ConversionEngine(protocol, betas, modified_ref_fa, rng)
    .methyl_level(local_pos, strand) -> float
    .convert_sam(sam_in, fq1_out, converted_sam_out,
                 fq2_out=None, paired=True, keep_unconverted_fastq=None,
                 progress_every=0) -> stats: dict   # progress_every>0 -> stderr progress

# simulate.py
run_art(modified_ref_fa, out_prefix, sim: SimConfig, seed: int)
    -> {sam, fq1, fq2, cmd, stdout, version, bin}   # version/bin recorded in the manifest

# pipeline.py
run_pipeline(run: RunConfig, keep_unconverted=True, keep_intermediates=True) -> summary: dict
    # stages 1-3 + truth.json (records numpy/methylsim/ART versions; can drop ART intermediates)

# methylation.py
_load_profile(path, chrom=None) -> {genomic_pos1 -> beta}
    # Bismark cytosine report (strand-aware) / .cov (percent) / bedGraph; contig-filtered

# utils.py
ensure_faidx(reference, outdir) -> path        # indexes a writable symlink if genome dir is read-only

# validate.py
validate(run_dir, min_cov=4, vaf_thr=0.2, min_depth=6, tol=None, reference_override=None) -> report
    # writes validation_report.json (includes per-metric `checks` and a top-level `passed`)

# cli.py  ->  python -m methylsim {run,validate,all} [opts]
#   run      : build truth + simulate + overlay conversion
#   validate : validate a finished run directory
#   all      : run then validate
```

## Reproducibility & coordinates
- One master `seed`; numpy `default_rng` spawned into independent sub-streams per stage
  (reference, methylation, conversion) so stages are independent yet deterministic.
- The modified-reference contig is named `<chrom>_<start1>_<end>`; `genomic_pos =
  start0 + local_pos`. Truth files report both local and genomic coordinates.
- All probabilities drawn with the conversion sub-stream so the same seed reproduces the
  same converted reads bit-for-bit.

## Non-goals / pluggable
- A full methylation-aware aligner (Bismark/bwa-meth) is not bundled; the truth files +
  oracle validator demonstrate the benchmark. Real callers plug in downstream.
- The real SRA profile extraction is out of scope for the default run (heavy); the
  methylation `file` mode accepts a Bismark `.cov`/bedGraph if one is produced.
