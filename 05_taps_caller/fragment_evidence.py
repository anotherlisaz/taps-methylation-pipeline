"""Original-strand, fragment-level evidence from a directional TAPS BAM.

SAM sequences are already stored in reference alignment orientation. Biological
strand is separate: an R2 alignment reverses the R1/original-strand relation.
Only the documented directional convention or Bismark XG tags are supported.
"""

from dataclasses import dataclass, field


@dataclass
class Evidence:
    modified: int = 0
    unmodified: int = 0
    ref_errors: list = field(default_factory=list)
    alt_errors: list = field(default_factory=list)
    other: int = 0
    partner_reference: int = 0
    partner_other: int = 0


def original_strand(alignment, source="auto"):
    if source in ("auto", "bismark"):
        if alignment.has_tag("XG"):
            return {"CT": "+", "GA": "-"}.get(alignment.get_tag("XG"))
        if source == "bismark":
            return None
    if alignment.is_paired:
        if alignment.is_read1 == alignment.is_read2:
            return None
        bottom = alignment.is_reverse != alignment.is_read2
    else:
        bottom = alignment.is_reverse
    return "-" if bottom else "+"


def _query_position(alignment, reference_position):
    """Return query index, -1 for an observed deletion/skip, or None off-read."""
    reference = alignment.reference_start
    query = 0
    for operation, length in alignment.cigartuples or ():
        if operation in (0, 7, 8):
            if reference <= reference_position < reference + length:
                return query + reference_position - reference
            reference += length
            query += length
        elif operation in (2, 3):
            if reference <= reference_position < reference + length:
                return -1
            reference += length
        elif operation in (1, 4):
            query += length
    return None


def collect_evidence(column, side, *, min_bq=20, min_mq=20,
                     strand_source="auto", error_floor=0.01):
    """Count each RG/query-name fragment once, dropping discordant overlaps.

    Complementary-strand genotype observations do not require a CpG neighbour;
    methylation observations do. Both use filtered original-strand evidence.
    """
    fragments = {}
    invalid = set()
    partner_position = column.reference_pos + (1 if side == "+" else -1)
    partner_expected = "G" if side == "+" else "C"
    reference_base, alternate_base = ("C", "T") if side == "+" else ("G", "A")
    for pileup_read in column.pileups:
        alignment = pileup_read.alignment
        if (pileup_read.is_del or pileup_read.is_refskip
                or alignment.flag & 3844 or alignment.mapping_quality < min_mq
                or alignment.mapping_quality == 255):
            continue
        q = pileup_read.query_position
        qualities = alignment.query_qualities
        sequence = alignment.query_sequence
        if q is None or qualities is None or sequence is None or qualities[q] < min_bq:
            continue
        strand = original_strand(alignment, strand_source)
        if strand is None:
            continue
        base = sequence[q].upper()
        q_partner = _query_position(alignment, partner_position)
        neighbour = None
        if q_partner == -1:
            neighbour = "!"  # deletion/skip is observed broken context
        elif q_partner is not None:
            if abs(q_partner - q) != 1:
                neighbour = "!"  # insertion separates the reference CpG bases
            elif qualities[q_partner] >= min_bq:
                neighbour = sequence[q_partner].upper()
        base_error = 10 ** (-qualities[q] / 10)
        mapping_error = 10 ** (-alignment.mapping_quality / 10)
        error = min(0.499999, max(error_floor, 1 - (1 - base_error) * (1 - mapping_error)))
        group = alignment.get_tag("RG") if alignment.has_tag("RG") else ""
        key = (group, alignment.query_name)
        if key in invalid:
            continue
        if key in fragments:
            old_base, old_strand, old_error, old_neighbour = fragments[key]
            if base != old_base or strand != old_strand:
                invalid.add(key)
                del fragments[key]
                continue
            if old_neighbour is not None and neighbour is not None and old_neighbour != neighbour:
                neighbour = "!"  # contradictory neighbour; no methylation observation
            elif old_neighbour is not None:
                neighbour = old_neighbour
            error = min(error, old_error)  # one observation, not multiplied evidence
        fragments[key] = (base, strand, error, neighbour)

    result = Evidence()
    for base, strand, error, neighbour in fragments.values():
        if strand != side:
            if base == reference_base:
                result.ref_errors.append(error)
            elif base == alternate_base:
                result.alt_errors.append(error)
            else:
                result.other += 1
        elif base in (reference_base, alternate_base):
            if neighbour == partner_expected:
                result.partner_reference += 1
                if base == reference_base:
                    result.unmodified += 1
                else:
                    result.modified += 1
            elif neighbour in ("A", "C", "G", "T", "!"):
                result.partner_other += 1
    return result
