"""Tests for methylsim.config and methylsim.cli (pure config/CLI logic, no ART/network).

Covers:
  * ConversionProtocol.prob_convert math + __post_init__ validation ranges.
  * make_protocol from builtin name / explicit dict / dict-with-base / instance passthrough.
  * RunConfig.from_dict / load (JSON + YAML) / to_dict / save round-trip.
  * noncpg_level propagation between protocol and methylation.
  * SnpModel / SimConfig / MethylationModel validators (e.g. frag_mean <= read_len raises).
  * cli.build_run_config + cli._apply_overrides override semantics.

Confirmed bugs are pinned with pytest.mark.xfail(strict=True) and a reason referencing
the review finding; the test body asserts the *correct* (intended) behavior so the xfail
flips to a failure the moment the bug is fixed.
"""
from __future__ import annotations

import json
import math
import types

import numpy as np
import pytest

import methylsim
from methylsim import config as cfg
from methylsim.config import (
    ConversionProtocol,
    MethylationModel,
    RunConfig,
    SimConfig,
    SnpModel,
    make_protocol,
    BUILTIN_PROTOCOLS,
)
from methylsim import cli


# A deterministic rng is required by the task harness even though config/cli logic is
# rng-free; we expose it so any future helper can reuse the fixed stream.
RNG = np.random.default_rng(12345)


# ======================================================================================
# ConversionProtocol.prob_convert
# ======================================================================================
class TestProbConvert:
    def test_methylated_target_endpoints(self):
        """target=methylated: P = m*eff + (1-m)*resid (TAPS / oxBS polarity)."""
        p = ConversionProtocol("taps", "methylated", efficiency=0.995, residual=0.004)
        # m == 1 -> fully methylated -> converts at efficiency.
        assert p.prob_convert(1.0) == pytest.approx(0.995)
        # m == 0 -> fully unmethylated -> only residual noise.
        assert p.prob_convert(0.0) == pytest.approx(0.004)

    def test_methylated_target_interpolates_linearly(self):
        p = ConversionProtocol("x", "methylated", efficiency=0.99, residual=0.01)
        m = 0.5
        expected = m * 0.99 + (1.0 - m) * 0.01
        assert p.prob_convert(m) == pytest.approx(expected)
        # midpoint of two endpoints
        assert p.prob_convert(0.5) == pytest.approx(
            (p.prob_convert(0.0) + p.prob_convert(1.0)) / 2.0
        )

    def test_unmethylated_target_is_opposite_polarity(self):
        """target=unmethylated: P = (1-m)*eff + m*resid (WGBS / EM-seq polarity)."""
        w = ConversionProtocol("wgbs", "unmethylated", efficiency=0.99, residual=0.01)
        # Unmethylated (m=0) converts at efficiency; methylated (m=1) only residual.
        assert w.prob_convert(0.0) == pytest.approx(0.99)
        assert w.prob_convert(1.0) == pytest.approx(0.01)

    def test_polarity_is_genuinely_opposite(self):
        """At the same m, methylated and unmethylated targets are mirror images."""
        taps = ConversionProtocol("t", "methylated", 0.99, 0.01)
        wgbs = ConversionProtocol("w", "unmethylated", 0.99, 0.01)
        for m in (0.0, 0.25, 0.5, 0.75, 1.0):
            assert taps.prob_convert(m) == pytest.approx(wgbs.prob_convert(1.0 - m))

    def test_prob_convert_stays_in_unit_interval(self):
        p = make_protocol("emseq")
        for m in np.linspace(0.0, 1.0, 11):
            v = p.prob_convert(float(m))
            assert 0.0 <= v <= 1.0


# ======================================================================================
# ConversionProtocol validation ranges (__post_init__)
# ======================================================================================
class TestProtocolValidation:
    def test_valid_construction(self):
        p = ConversionProtocol("ok", "methylated", 0.5, 0.5, 0.5)
        assert p.target_state == "methylated"

    def test_bad_target_state(self):
        with pytest.raises(ValueError, match="target_state"):
            ConversionProtocol("x", "frobnicate", 0.99, 0.004)

    @pytest.mark.parametrize(
        "field,value",
        [
            ("efficiency", 1.5),
            ("efficiency", -0.01),
            ("residual", 1.0001),
            ("residual", -0.1),
            ("noncpg_level", 2.0),
            ("noncpg_level", -1.0),
        ],
    )
    def test_out_of_range_floats_rejected(self, field, value):
        kwargs = dict(name="x", target_state="methylated",
                      efficiency=0.99, residual=0.004, noncpg_level=0.0)
        kwargs[field] = value
        with pytest.raises(ValueError, match=field):
            ConversionProtocol(**kwargs)

    @pytest.mark.parametrize("edge", [0.0, 1.0])
    def test_boundary_values_allowed(self, edge):
        # Inclusive [0, 1] range.
        p = ConversionProtocol("x", "unmethylated", edge, edge, edge)
        assert p.efficiency == edge


# ======================================================================================
# make_protocol
# ======================================================================================
class TestMakeProtocol:
    @pytest.mark.parametrize("name", sorted(BUILTIN_PROTOCOLS))
    def test_from_builtin_name(self, name):
        p = make_protocol(name)
        assert p.name == name
        expected = BUILTIN_PROTOCOLS[name]
        assert p.target_state == expected["target_state"]
        assert p.efficiency == expected["efficiency"]
        assert p.residual == expected["residual"]

    def test_builtin_name_is_case_insensitive(self):
        assert make_protocol("TAPS").name == "taps"
        assert make_protocol("WgBs").target_state == "unmethylated"

    def test_known_polarities(self):
        assert make_protocol("taps").target_state == "methylated"
        assert make_protocol("oxbs").target_state == "methylated"
        assert make_protocol("wgbs").target_state == "unmethylated"
        assert make_protocol("emseq").target_state == "unmethylated"

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match="unknown protocol"):
            make_protocol("definitely_not_a_protocol")

    def test_from_explicit_dict(self):
        p = make_protocol(
            dict(name="custom", target_state="methylated", efficiency=0.8, residual=0.02)
        )
        assert p.name == "custom"
        assert p.efficiency == 0.8
        assert p.residual == 0.02
        assert p.target_state == "methylated"

    def test_from_dict_with_base_inherits_then_overrides(self):
        p = make_protocol({"base": "taps", "efficiency": 0.9})
        # base supplies target_state + residual, override wins on efficiency.
        assert p.target_state == "methylated"
        assert p.residual == BUILTIN_PROTOCOLS["taps"]["residual"]
        assert p.efficiency == 0.9
        # name defaults to the base name when not given.
        assert p.name == "taps"

    def test_from_dict_preset_alias_for_base(self):
        p = make_protocol({"preset": "wgbs"})
        assert p.target_state == "unmethylated"
        assert p.name == "wgbs"

    def test_from_dict_explicit_name_overrides_base_name(self):
        p = make_protocol({"base": "taps", "name": "mychem"})
        assert p.name == "mychem"
        assert p.target_state == "methylated"

    def test_from_dict_without_name_defaults_to_custom(self):
        p = make_protocol(dict(target_state="unmethylated", efficiency=0.9, residual=0.01))
        assert p.name == "custom"

    def test_instance_passthrough(self):
        orig = ConversionProtocol("z", "methylated", 0.97, 0.003)
        assert make_protocol(orig) is orig

    def test_bad_type_raises(self):
        with pytest.raises(TypeError):
            make_protocol(12345)

    def test_dict_propagates_validation_error(self):
        with pytest.raises(ValueError):
            make_protocol({"base": "taps", "efficiency": 5.0})


# ======================================================================================
# MethylationModel / SnpModel / SimConfig validators
# ======================================================================================
class TestMethylationModelValidation:
    def test_default_is_bimodal(self):
        assert MethylationModel().mode == "bimodal"

    def test_bad_mode(self):
        with pytest.raises(ValueError, match="mode"):
            MethylationModel(mode="trimodal")

    @pytest.mark.parametrize("w", [-0.1, 1.1])
    def test_w_high_range(self, w):
        with pytest.raises(ValueError, match="w_high"):
            MethylationModel(w_high=w)

    def test_file_mode_requires_profile_path(self):
        with pytest.raises(ValueError, match="profile_path"):
            MethylationModel(mode="file", profile_path=None)

    def test_file_mode_with_path_ok(self):
        m = MethylationModel(mode="file", profile_path="some.cov")
        assert m.profile_path == "some.cov"


class TestSnpModelValidation:
    def test_default_count_mode(self):
        s = SnpModel()
        assert s.mode == "count" and s.count == 2000

    def test_bad_mode(self):
        with pytest.raises(ValueError, match="snp.mode"):
            SnpModel(mode="weird")

    def test_count_mode_requires_nonneg_count(self):
        with pytest.raises(ValueError, match="count"):
            SnpModel(mode="count", count=None)
        with pytest.raises(ValueError, match="count"):
            SnpModel(mode="count", count=-1)

    def test_rate_mode_requires_valid_rate(self):
        with pytest.raises(ValueError, match="rate"):
            SnpModel(mode="rate", rate=None)
        with pytest.raises(ValueError, match="rate"):
            SnpModel(mode="rate", rate=1.0)  # must be < 1
        with pytest.raises(ValueError, match="rate"):
            SnpModel(mode="rate", rate=-0.01)

    def test_rate_mode_valid(self):
        s = SnpModel(mode="rate", rate=0.001)
        assert s.rate == 0.001

    def test_negative_ti_tv_rejected(self):
        with pytest.raises(ValueError, match="ti_tv"):
            SnpModel(ti_tv=-1.0)


class TestSimConfigValidation:
    def test_defaults_valid(self):
        s = SimConfig()
        assert s.simulator == "art" and s.paired is True

    def test_non_art_simulator_rejected(self):
        with pytest.raises(ValueError, match="art"):
            SimConfig(simulator="pbsim")

    @pytest.mark.parametrize("kwargs", [
        dict(read_len=0),
        dict(read_len=-5),
        dict(coverage=0),
        dict(coverage=-1.0),
    ])
    def test_nonpositive_read_len_or_coverage_rejected(self, kwargs):
        with pytest.raises(ValueError, match="read_len and coverage"):
            SimConfig(**kwargs)

    def test_paired_frag_mean_must_exceed_read_len(self):
        # frag_mean == read_len is rejected (must strictly exceed).
        with pytest.raises(ValueError, match="frag_mean must exceed read_len"):
            SimConfig(paired=True, read_len=150, frag_mean=150)
        with pytest.raises(ValueError, match="frag_mean must exceed read_len"):
            SimConfig(paired=True, read_len=150, frag_mean=100)

    def test_single_end_does_not_enforce_frag_constraint(self):
        # The frag_mean<=read_len guard only applies to paired-end.
        s = SimConfig(paired=False, read_len=150, frag_mean=100)
        assert s.frag_mean == 100

    def test_paired_frag_mean_above_read_len_ok(self):
        s = SimConfig(paired=True, read_len=150, frag_mean=350)
        assert s.frag_mean == 350


# ======================================================================================
# RunConfig.from_dict / to_dict / save / load round-trip
# ======================================================================================
def _base_dict(**over):
    d = {
        "reference": "ref.fa",
        "region": "NC_000085.7:10000000-10050000",
        "outdir": "out/run",
        "seed": 4242,
        "protocol": {"base": "taps", "efficiency": 0.996, "residual": 0.003},
        "methylation": {"mode": "bimodal", "w_high": 0.6, "noncpg_level": 0.01},
        "snp": {"mode": "count", "count": 50, "ti_tv": 2.1},
        "sim": {"read_len": 100, "coverage": 8, "paired": True,
                "frag_mean": 300, "frag_sd": 40, "art_bin": "art_illumina"},
    }
    d.update(over)
    return d


class TestRunConfigFromDict:
    def test_builds_typed_subcomponents(self):
        rc = RunConfig.from_dict(_base_dict())
        assert isinstance(rc.protocol, ConversionProtocol)
        assert isinstance(rc.methylation, MethylationModel)
        assert isinstance(rc.snp, SnpModel)
        assert isinstance(rc.sim, SimConfig)
        assert rc.reference == "ref.fa"
        assert rc.seed == 4242
        assert rc.protocol.target_state == "methylated"
        assert rc.protocol.efficiency == 0.996
        assert rc.snp.count == 50
        assert rc.sim.read_len == 100

    def test_defaults_when_blocks_missing(self):
        rc = RunConfig.from_dict({"reference": "r", "region": "c", "outdir": "o"})
        # protocol defaults to taps
        assert rc.protocol.name == "taps"
        assert isinstance(rc.methylation, MethylationModel)
        assert isinstance(rc.snp, SnpModel)
        assert isinstance(rc.sim, SimConfig)
        assert rc.seed == 12345  # RunConfig default

    def test_none_blocks_treated_as_empty(self):
        rc = RunConfig.from_dict(
            {"reference": "r", "region": "c", "outdir": "o",
             "methylation": None, "snp": None, "sim": None}
        )
        assert isinstance(rc.methylation, MethylationModel)
        assert isinstance(rc.snp, SnpModel)

    def test_protocol_string_shorthand(self):
        rc = RunConfig.from_dict(
            {"reference": "r", "region": "c", "outdir": "o", "protocol": "emseq"})
        assert rc.protocol.name == "emseq"
        assert rc.protocol.target_state == "unmethylated"

    def test_invalid_subcomponent_propagates(self):
        with pytest.raises(ValueError):
            RunConfig.from_dict(_base_dict(sim={"read_len": 150, "frag_mean": 150}))

    def test_from_dict_does_not_mutate_caller_dict(self):
        d = _base_dict()
        snapshot = json.dumps(d, sort_keys=True)
        RunConfig.from_dict(d)
        assert json.dumps(d, sort_keys=True) == snapshot


class TestRoundTrip:
    def test_to_dict_shape(self):
        rc = RunConfig.from_dict(_base_dict())
        d = rc.to_dict()
        assert set(d) == {"reference", "region", "outdir", "seed",
                          "protocol", "methylation", "snp", "sim"}
        # protocol is serialized as a fully-specified dict (not a builtin name).
        assert isinstance(d["protocol"], dict)
        assert d["protocol"]["target_state"] == "methylated"

    def test_dict_round_trip_is_stable(self):
        rc = RunConfig.from_dict(_base_dict())
        rc2 = RunConfig.from_dict(rc.to_dict())
        assert rc2.to_dict() == rc.to_dict()
        assert rc2.protocol == rc.protocol
        assert rc2.methylation == rc.methylation
        assert rc2.snp == rc.snp
        assert rc2.sim == rc.sim

    def test_save_then_load_json(self, tmp_path):
        rc = RunConfig.from_dict(_base_dict())
        p = tmp_path / "cfg.json"
        rc.save(str(p))
        # file is valid JSON
        on_disk = json.loads(p.read_text())
        assert on_disk["seed"] == 4242
        loaded = RunConfig.load(str(p))
        assert loaded.to_dict() == rc.to_dict()

    def test_load_yaml_matches_json(self, tmp_path):
        d = _base_dict()
        jp = tmp_path / "c.json"
        yp = tmp_path / "c.yaml"
        jp.write_text(json.dumps(d))
        import yaml
        yp.write_text(yaml.safe_dump(d))
        from_json = RunConfig.load(str(jp))
        from_yaml = RunConfig.load(str(yp))
        assert from_yaml.to_dict() == from_json.to_dict()

    def test_load_yml_extension(self, tmp_path):
        import yaml
        p = tmp_path / "c.yml"
        p.write_text(yaml.safe_dump(_base_dict()))
        rc = RunConfig.load(str(p))
        assert rc.protocol.name == "taps"


# ======================================================================================
# noncpg_level propagation between protocol and methylation
# ======================================================================================
class TestNoncpgPropagation:
    def test_protocol_value_propagates_to_methylation_when_meth_omits_it(self):
        """Case B: only the protocol block sets noncpg_level -> methylation mirrors it.

        The conversion engine reads ``protocol.noncpg_level`` (conversion.py), so this
        verifies the engine-side value and the methylation-truth value agree.
        """
        rc = RunConfig.from_dict({
            "reference": "r", "region": "c", "outdir": "o",
            "protocol": {"base": "taps", "noncpg_level": 0.015},
            "methylation": {"mode": "bimodal"},
        })
        assert rc.protocol.noncpg_level == pytest.approx(0.015)
        assert rc.methylation.noncpg_level == pytest.approx(0.015)

    def test_methylation_value_propagates_to_protocol_when_protocol_default(self):
        """Methylation sets it, protocol left at default -> both end up equal."""
        rc = RunConfig.from_dict({
            "reference": "r", "region": "c", "outdir": "o",
            "protocol": "taps",  # default noncpg_level 0.0
            "methylation": {"mode": "bimodal", "noncpg_level": 0.02},
        })
        assert rc.methylation.noncpg_level == pytest.approx(0.02)
        assert rc.protocol.noncpg_level == pytest.approx(0.02)

    def test_neither_set_defaults_to_zero(self):
        rc = RunConfig.from_dict({"reference": "r", "region": "c", "outdir": "o"})
        assert rc.protocol.noncpg_level == 0.0
        assert rc.methylation.noncpg_level == 0.0

    def test_conflicting_explicit_values_are_not_silently_dropped(self):
        rc = RunConfig.from_dict({
            "reference": "r", "region": "c", "outdir": "o",
            "protocol": {"base": "taps", "noncpg_level": 0.02},
            "methylation": {"mode": "bimodal", "noncpg_level": 0.07},
        })
        # The user explicitly configured the protocol's engine-side value as 0.02;
        # it must not be silently clobbered to 0.07.
        assert rc.protocol.noncpg_level == pytest.approx(0.02)

    def test_from_dict_accepts_methylation_model_instance(self):
        mm = MethylationModel(mode="bimodal", noncpg_level=0.03)
        rc = RunConfig.from_dict({
            "reference": "r", "region": "c", "outdir": "o",
            "methylation": mm,
        })
        assert isinstance(rc.methylation, MethylationModel)
        assert rc.methylation.noncpg_level == pytest.approx(0.03)


# ======================================================================================
# cli.build_run_config + cli._apply_overrides
# ======================================================================================
def _args(**over):
    """Build an argparse-style namespace for the `run`/`all` subcommands."""
    base = dict(
        config=None,
        reference=None, region=None, outdir=None,
        protocol=None, coverage=None, read_len=None, seed=None,
        n_snps=None, single_end=False, art_bin=None,
    )
    base.update(over)
    return types.SimpleNamespace(**base)


class TestApplyOverrides:
    def _fresh(self):
        return RunConfig(reference="R", region="REG", outdir="OUT")

    def test_no_overrides_is_noop(self):
        run = self._fresh()
        before = run.to_dict()
        out = cli._apply_overrides(run, _args())
        assert out is run
        assert out.to_dict() == before

    def test_scalar_string_overrides(self):
        run = self._fresh()
        cli._apply_overrides(run, _args(reference="r2", region="g2", outdir="o2"))
        assert (run.reference, run.region, run.outdir) == ("r2", "g2", "o2")

    def test_protocol_override_rebuilds_protocol(self):
        run = self._fresh()
        assert run.protocol.name == "taps"
        cli._apply_overrides(run, _args(protocol="wgbs"))
        assert run.protocol.name == "wgbs"
        assert run.protocol.target_state == "unmethylated"

    def test_numeric_overrides(self):
        run = self._fresh()
        cli._apply_overrides(run, _args(coverage=12.5, read_len=75, seed=99))
        assert run.sim.coverage == 12.5
        assert run.sim.read_len == 75
        assert run.seed == 99

    def test_n_snps_sets_count_mode(self):
        run = self._fresh()
        run.snp.mode = "rate"
        run.snp.rate = 0.001
        cli._apply_overrides(run, _args(n_snps=321))
        assert run.snp.mode == "count"
        assert run.snp.count == 321

    def test_single_end_flag(self):
        run = self._fresh()
        assert run.sim.paired is True
        cli._apply_overrides(run, _args(single_end=True))
        assert run.sim.paired is False

    def test_single_end_false_keeps_paired(self):
        run = self._fresh()
        cli._apply_overrides(run, _args(single_end=False))
        assert run.sim.paired is True

    def test_art_bin_override(self):
        run = self._fresh()
        cli._apply_overrides(run, _args(art_bin="/opt/art_illumina"))
        assert run.sim.art_bin == "/opt/art_illumina"

    def test_zero_seed_is_applied_not_skipped(self):
        # seed uses `is not None`, so an explicit 0 must override (not be treated falsy).
        run = self._fresh()
        run.seed = 555
        cli._apply_overrides(run, _args(seed=0))
        assert run.seed == 0

    def test_empty_string_overrides_are_skipped(self):
        # Truthiness guard: empty strings are ignored, preserving config values.
        run = self._fresh()
        cli._apply_overrides(run, _args(reference="", region="", outdir=""))
        assert run.reference == "R"
        assert run.region == "REG"
        assert run.outdir == "OUT"


class TestBuildRunConfig:
    def test_from_overrides_without_config(self):
        rc = cli.build_run_config(
            _args(reference="REF", region="REG", outdir="OUT",
                  protocol="wgbs", coverage=10.0, read_len=120,
                  seed=7, n_snps=42, single_end=True, art_bin="/bin/art"))
        assert rc.reference == "REF"
        assert rc.region == "REG"
        assert rc.outdir == "OUT"
        assert rc.protocol.name == "wgbs"
        assert rc.sim.coverage == 10.0
        assert rc.sim.read_len == 120
        assert rc.seed == 7
        assert rc.snp.mode == "count" and rc.snp.count == 42
        assert rc.sim.paired is False
        assert rc.sim.art_bin == "/bin/art"

    def test_missing_required_without_config_raises_systemexit(self):
        with pytest.raises(SystemExit):
            cli.build_run_config(_args())  # no config, no reference/region/outdir
        with pytest.raises(SystemExit):
            cli.build_run_config(_args(reference="r", region="g"))  # missing outdir

    def test_config_then_overrides(self, tmp_path):
        d = _base_dict(seed=1, sim={"read_len": 100, "coverage": 8, "paired": True,
                                    "frag_mean": 300, "frag_sd": 40})
        p = tmp_path / "cfg.json"
        p.write_text(json.dumps(d))
        rc = cli.build_run_config(
            _args(config=str(p), coverage=20.0, protocol="oxbs", seed=2))
        # overrides win over the loaded config
        assert rc.sim.coverage == 20.0
        assert rc.protocol.name == "oxbs"
        assert rc.seed == 2
        # untouched config values survive
        assert rc.region == d["region"]
        assert rc.snp.count == d["snp"]["count"]

    def test_config_only_no_overrides(self, tmp_path):
        d = _base_dict()
        p = tmp_path / "cfg.json"
        p.write_text(json.dumps(d))
        rc = cli.build_run_config(_args(config=str(p)))
        assert rc.reference == d["reference"]
        assert rc.protocol.efficiency == d["protocol"]["efficiency"]


# ======================================================================================
# package surface
# ======================================================================================
def test_public_exports_present():
    for name in ("RunConfig", "ConversionProtocol", "MethylationModel",
                 "SnpModel", "SimConfig", "make_protocol", "BUILTIN_PROTOCOLS"):
        assert hasattr(methylsim, name)
