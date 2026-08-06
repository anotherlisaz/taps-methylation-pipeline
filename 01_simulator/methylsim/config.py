"""Configuration dataclasses and the universal conversion-protocol model."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict, fields
from typing import Optional


def _check_keys(allowed, block, where: str) -> None:
    """Raise a friendly ValueError if ``block`` carries keys outside ``allowed``."""
    unknown = [k for k in block if k not in allowed]
    if unknown:
        raise ValueError(
            f"unknown {where} key(s) {sorted(unknown)}; allowed: {sorted(allowed)}"
        )


# --------------------------------------------------------------------------------------
# Universal conversion protocol
# --------------------------------------------------------------------------------------
@dataclass
class ConversionProtocol:
    """A cytosine-conversion chemistry, expressed universally.

    ``target_state`` is the methylation state that the chemistry *intends* to convert to
    thymine:

    * ``"methylated"``   — TAPS, oxBS: methylated C -> T.
    * ``"unmethylated"`` — WGBS/bisulfite, EM-seq: unmethylated C -> T.

    For a cytosine with methylation level ``m`` (probability it is methylated):

        P(convert) = P(state == target) * efficiency + P(state != target) * residual

    so a perfectly methylation-faithful chemistry has ``efficiency -> 1`` and
    ``residual -> 0``. ``residual`` is the incomplete-/false-conversion noise
    (0.3-0.5 %).
    """

    name: str
    target_state: str  # "methylated" | "unmethylated"
    efficiency: float = 0.995
    residual: float = 0.004
    noncpg_level: float = 0.0  # modelled methylation of CHG/CHH cytosines

    def __post_init__(self) -> None:
        if self.target_state not in ("methylated", "unmethylated"):
            raise ValueError(f"target_state must be methylated|unmethylated, got {self.target_state!r}")
        for fld in ("efficiency", "residual", "noncpg_level"):
            v = getattr(self, fld)
            if not (0.0 <= float(v) <= 1.0):
                raise ValueError(f"{fld} must be in [0,1], got {v}")

    def prob_convert(self, m: float) -> float:
        """Probability that a cytosine with methylation level ``m`` is read as T."""
        if self.target_state == "methylated":
            target_prob = m
        else:
            target_prob = 1.0 - m
        return target_prob * self.efficiency + (1.0 - target_prob) * self.residual


BUILTIN_PROTOCOLS = {
    # methylated C -> T
    "taps": dict(target_state="methylated", efficiency=0.995, residual=0.004),
    "oxbs": dict(target_state="methylated", efficiency=0.990, residual=0.005),
    # unmethylated C -> T
    "wgbs": dict(target_state="unmethylated", efficiency=0.995, residual=0.004),
    "emseq": dict(target_state="unmethylated", efficiency=0.998, residual=0.003),
}


def make_protocol(spec) -> ConversionProtocol:
    """Build a protocol from a builtin name (str) or an explicit dict."""
    if isinstance(spec, ConversionProtocol):
        return spec
    if isinstance(spec, str):
        key = spec.lower()
        if key not in BUILTIN_PROTOCOLS:
            raise ValueError(f"unknown protocol {spec!r}; known: {sorted(BUILTIN_PROTOCOLS)}")
        return ConversionProtocol(name=key, **BUILTIN_PROTOCOLS[key])
    if isinstance(spec, dict):
        allowed = {f.name for f in fields(ConversionProtocol)} | {"base", "preset"}
        _check_keys(allowed, spec, "protocol")
        d = dict(spec)
        name = d.pop("name", None)
        base = d.pop("base", None) or d.pop("preset", None)
        params = {}
        if base:
            bkey = str(base).lower()
            if bkey not in BUILTIN_PROTOCOLS:
                raise ValueError(
                    f"unknown protocol base {base!r}; known: {sorted(BUILTIN_PROTOCOLS)}"
                )
            params.update(BUILTIN_PROTOCOLS[bkey])
            name = name or bkey
        params.update(d)
        return ConversionProtocol(name=name or "custom", **params)
    raise TypeError(f"cannot build protocol from {type(spec)}")


# --------------------------------------------------------------------------------------
# Methylation / SNP / simulator models
# --------------------------------------------------------------------------------------
@dataclass
class MethylationModel:
    mode: str = "bimodal"  # "bimodal" | "file"
    w_high: float = 0.75   # fraction of CpGs drawn from the high-methylation component
    a_hi: float = 8.0      # Beta(a_hi, b_hi) peaks near 1
    b_hi: float = 0.5
    a_lo: float = 0.5      # Beta(a_lo, b_lo) peaks near 0
    b_lo: float = 8.0
    profile_path: Optional[str] = None  # Bismark .cov / bedGraph for mode == "file"
    noncpg_level: float = 0.0
    hemi_frac: float = 0.0  # fraction of CpGs that are HEMImethylated (strands disagree)

    def __post_init__(self) -> None:
        if self.mode not in ("bimodal", "file"):
            raise ValueError(f"methylation.mode must be bimodal|file, got {self.mode!r}")
        if not (0.0 <= self.w_high <= 1.0):
            raise ValueError("w_high must be in [0,1]")
        if not (0.0 <= self.hemi_frac <= 1.0):
            raise ValueError("methylation.hemi_frac must be in [0,1]")
        if self.mode == "file" and not self.profile_path:
            raise ValueError("methylation.mode == 'file' requires profile_path")


@dataclass
class SnpModel:
    mode: str = "count"          # "count" | "rate"
    count: Optional[int] = 2000
    rate: Optional[float] = None  # per-bp probability when mode == "rate"
    ti_tv: float = 2.0           # transition/transversion ratio

    def __post_init__(self) -> None:
        if self.mode not in ("count", "rate"):
            raise ValueError(f"snp.mode must be count|rate, got {self.mode!r}")
        if self.mode == "count" and (self.count is None or self.count < 0):
            raise ValueError("snp.mode == 'count' requires count >= 0")
        if self.mode == "rate" and (self.rate is None or not (0.0 <= self.rate < 1.0)):
            raise ValueError("snp.mode == 'rate' requires rate in [0,1)")
        if self.ti_tv < 0:
            raise ValueError("ti_tv must be >= 0")


@dataclass
class SimConfig:
    simulator: str = "art"
    art_bin: str = "art_illumina"
    profile: str = "HS25"     # ART built-in error profile (HiSeq 2500)
    read_len: int = 150
    coverage: float = 30.0
    paired: bool = True
    frag_mean: int = 350
    frag_sd: int = 50
    seed: int = 0             # 0 -> derive from RunConfig.seed
    ob_fraction: float = 0.5  # P(original-bottom fragment); 0.5 = balanced (legacy); <0.5 = OT-biased
    extra_args: list = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.simulator != "art":
            raise ValueError(f"only the 'art' simulator is supported, got {self.simulator!r}")
        if self.read_len <= 0 or self.coverage <= 0:
            raise ValueError("read_len and coverage must be positive")
        if not (0.0 <= self.ob_fraction <= 1.0):
            raise ValueError("sim.ob_fraction must be in [0,1]")
        if self.paired and (self.frag_mean <= self.read_len):
            # Not strictly fatal but a strong indicator of a misconfiguration.
            raise ValueError("frag_mean must exceed read_len for paired-end simulation")
        # extra_args must be a list of strings. A scalar string is iterable and would
        # otherwise be exploded into characters and passed to ART verbatim.
        if isinstance(self.extra_args, str):
            raise ValueError(
                "sim.extra_args must be a list of strings, not a single string; "
                "e.g. extra_args: ['--id', 'run1'] (not '--id run1')"
            )
        try:
            self.extra_args = list(self.extra_args)
        except TypeError:
            raise ValueError("sim.extra_args must be a list of strings")
        if not all(isinstance(a, str) for a in self.extra_args):
            raise ValueError("sim.extra_args must be a list of strings")


@dataclass
class RunConfig:
    reference: str                       # genome FASTA (indexed or indexable)
    region: str                          # "chrom" or "chrom:start-end" (1-based inclusive)
    outdir: str
    seed: int = 12345
    protocol: ConversionProtocol = field(default_factory=lambda: make_protocol("taps"))
    methylation: MethylationModel = field(default_factory=MethylationModel)
    snp: SnpModel = field(default_factory=SnpModel)
    sim: SimConfig = field(default_factory=SimConfig)

    def __post_init__(self) -> None:
        # numpy SeedSequence rejects negative entropy; fail early and clearly instead of
        # crashing deep inside spawn_rng at stage 1a (and protect the ART -rs seed too).
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {self.seed!r}")

    # ----- construction from dict / file --------------------------------------------
    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        if d is None:
            raise ValueError("empty config (expected a mapping of fields)")
        if not isinstance(d, dict):
            raise ValueError(f"config must be a mapping, got {type(d).__name__}")
        d = dict(d)
        proto_spec = d.pop("protocol", "taps")
        meth = d.pop("methylation", {}) or {}
        snp = d.pop("snp", {}) or {}
        sim = d.pop("sim", {}) or {}

        # Catch typo'd keys early with an actionable message instead of an opaque
        # dataclass TypeError ("unexpected keyword argument 'covarage'").
        _check_keys({f.name for f in fields(cls)}, d, "config")
        if isinstance(meth, dict):
            _check_keys({f.name for f in fields(MethylationModel)}, meth, "methylation")
        if isinstance(snp, dict):
            _check_keys({f.name for f in fields(SnpModel)}, snp, "snp")
        if isinstance(sim, dict):
            _check_keys({f.name for f in fields(SimConfig)}, sim, "sim")

        proto_has_noncpg = isinstance(proto_spec, dict) and "noncpg_level" in proto_spec
        proto = make_protocol(proto_spec)
        # An explicit methylation value is one set in a methylation dict, or carried by a
        # MethylationModel instance the caller passed in.
        meth_has_noncpg = isinstance(meth, MethylationModel) or (
            isinstance(meth, dict) and "noncpg_level" in meth
        )
        meth_model = meth if isinstance(meth, MethylationModel) else MethylationModel(**meth)

        # noncpg_level has a single authoritative owner: the conversion engine reads
        # protocol.noncpg_level. Resolve precedence explicitly so the protocol's value
        # (the one that actually drives conversion) is never silently discarded:
        # protocol-explicit wins, else methylation-explicit, else the protocol default.
        if proto_has_noncpg:
            resolved = proto.noncpg_level
        elif meth_has_noncpg:
            resolved = meth_model.noncpg_level
        else:
            resolved = proto.noncpg_level  # builtin/default
        proto.noncpg_level = resolved
        meth_model.noncpg_level = resolved
        return cls(
            protocol=proto,
            methylation=meth_model,
            snp=SnpModel(**snp) if not isinstance(snp, SnpModel) else snp,
            sim=SimConfig(**sim) if not isinstance(sim, SimConfig) else sim,
            **d,
        )

    @classmethod
    def load(cls, path: str) -> "RunConfig":
        with open(path) as fh:
            text = fh.read()
        if path.endswith((".yaml", ".yml")):
            import yaml  # local import keeps yaml optional
            data = yaml.safe_load(text)
        else:
            data = json.loads(text)
        return cls.from_dict(data)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    def save(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    # convenience paths inside the run directory ------------------------------------
    def path(self, *parts: str) -> str:
        return os.path.join(self.outdir, *parts)
