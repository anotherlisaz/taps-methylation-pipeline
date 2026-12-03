"""Small, explicit diploid model for conversion-confounded C/T and G/A sites.

This is not a port of Rastair's variant caller.  The beta correction follows
its documented equal-allele approximation; genotype likelihoods are computed
independently here from original-strand fragment evidence.
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class GenotypeCall:
    gt: str
    quality: float
    alt_fraction: float
    status: str
    model_pvalue: float = math.nan


def _logsumexp(values):
    largest = max(values)
    return largest + math.log(sum(math.exp(x - largest) for x in values))


def binomial_half_lower_tail(successes, trials):
    """P[X <= successes], X~Binomial(trials, 1/2), without scipy."""
    if successes < 0:
        return 0.0
    if successes >= trials:
        return 1.0
    if successes > trials // 2:
        return max(0.0, 1.0 - binomial_half_lower_tail(trials - successes - 1, trials))
    terms = [math.lgamma(trials + 1) - math.lgamma(k + 1)
             - math.lgamma(trials - k + 1) - trials * math.log(2)
             for k in range(successes + 1)]
    return min(1.0, math.exp(_logsumexp(terms)))


def _error_upper_tail(errors, observed):
    """Exact Poisson-binomial P[number of errors >= observed].

    Keep the tail as an absorbing state, avoiding cancellation when its
    probability is very small. No fit penalty is applied for *fewer* errors
    than the conservative error floor predicts.
    """
    if observed <= 0:
        return 1.0
    probabilities = [1.0] + [0.0] * observed
    for i, error in enumerate(errors):
        probabilities[observed] += probabilities[observed - 1] * error
        for k in range(min(i + 1, observed - 1), 0, -1):
            probabilities[k] = (probabilities[k] * (1 - error)
                                + probabilities[k - 1] * error)
        probabilities[0] *= 1 - error
    return min(1.0, max(0.0, probabilities[observed]))


def call_genotype(ref_count, alt_count, *, ref_errors=None, alt_errors=None,
                  error_rate=0.01, min_depth=10, min_gq=20.0,
                  min_model_pvalue=0.01, other_count=0,
                  max_other_fraction=0.05):
    """Call 0/0, 0/1 or 1/1; reject weak or incompatible evidence.

    Equal genotype priors are used. GQ is conditional on this restricted
    biallelic model and is not an empirically calibrated error probability.
    Per-fragment errors may combine base and mapping quality. The configurable
    floor allows additional noise; it is not an estimate of platform accuracy.
    """
    if min(ref_count, alt_count, other_count) < 0:
        raise ValueError("counts must be non-negative")
    if not 0 < error_rate < 0.5:
        raise ValueError("error_rate must lie strictly between 0 and 0.5")
    if min_depth < 1 or min_gq < 0:
        raise ValueError("min_depth must be positive and min_gq non-negative")
    if not 0 < min_model_pvalue < 1 or not 0 <= max_other_fraction < 1:
        raise ValueError("invalid model-pvalue or other-allele threshold")
    depth = ref_count + alt_count
    fraction = alt_count / depth if depth else math.nan

    def unknown(reason, quality=0.0, pvalue=math.nan):
        return GenotypeCall("./.", quality, fraction, reason, pvalue)

    if depth + other_count and other_count / (depth + other_count) > max_other_fraction:
        return unknown("unsupported_alleles")
    if depth < min_depth:
        return unknown("low_coverage")

    def checked_errors(values, count):
        if values is None:
            return [error_rate] * count
        values = list(values)
        if len(values) != count or any(not math.isfinite(e) or not 0 <= e < 0.5 for e in values):
            raise ValueError("fragment errors must match counts and lie in [0, 0.5)")
        return [max(error_rate, e) for e in values]

    refs = checked_errors(ref_errors, ref_count)
    alts = checked_errors(alt_errors, alt_count)
    log_likelihoods = [
        sum(math.log1p(-e) for e in refs) + sum(math.log(e) for e in alts),
        -depth * math.log(2),
        sum(math.log(e) for e in refs) + sum(math.log1p(-e) for e in alts),
    ]
    best = max(range(3), key=log_likelihoods.__getitem__)
    total = _logsumexp(log_likelihoods)
    others = _logsumexp([v for i, v in enumerate(log_likelihoods) if i != best])
    quality = min(99.0, max(0.0, 10 * (total - others) / math.log(10)))
    if quality < min_gq:
        return unknown("low_genotype_quality", quality)

    if best == 1:
        pvalue = min(1.0, 2 * binomial_half_lower_tail(min(ref_count, alt_count), depth))
        reason = "allele_imbalance"
    else:
        pvalue = _error_upper_tail(refs + alts, alt_count if best == 0 else ref_count)
        reason = "model_mismatch"
    if pvalue < min_model_pvalue:
        return unknown(reason, quality, pvalue)
    return GenotypeCall(("0/0", "0/1", "1/1")[best], quality, fraction, "accepted", pvalue)


def methylation_beta(modified, unmodified, genotype, *, min_model_pvalue=0.01,
                     complex_context=False):
    """Return (corrected beta, raw conversion fraction, beta status)."""
    if min(modified, unmodified) < 0:
        raise ValueError("counts must be non-negative")
    depth = modified + unmodified
    raw = modified / depth if depth else math.nan
    if not depth:
        return math.nan, raw, "no_methylation_coverage"
    if genotype.status != "accepted":
        return math.nan, raw, "genotype_uncertain"
    if genotype.gt == "1/1":
        # A missing original C/G allele has no methylation proportion.
        return math.nan, raw, "no_reference_allele"
    if genotype.gt == "0/0":
        return raw, raw, "reference"
    if complex_context:
        return math.nan, raw, "complex_cpg_context"
    if modified < depth / 2 and binomial_half_lower_tail(modified, depth) < min_model_pvalue:
        return math.nan, raw, "inconsistent_methylation_counts"
    excess = max(modified - depth / 2, 0.0)
    return excess / (excess + unmodified), raw, "heterozygote_corrected"
