"""Exact per-query metric bounds for an explicitly defined judgment pool.

``None`` is an unknown grade, allowed to be 0, 1, or 2 independently. nDCG
uses linear gains and an ideal ranking of the entire supplied pool. Bounds
describe all such completions; they are not confidence intervals. Documents
outside the pool are outside this estimand. In particular, completing every
unknown with zero is a sensitivity scenario, not generally an nDCG lower bound.

The four metric bounds are marginal bounds for a single ranking. Subtracting
two rankings' marginal endpoints does not give exact paired delta bounds.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import Any, Hashable


def _validated_top(
    labels: Mapping[Hashable, int | None],
    ranking: Sequence[Hashable],
    cutoff: int,
) -> list[Hashable]:
    if isinstance(cutoff, bool) or not isinstance(cutoff, Integral) or cutoff < 1:
        raise ValueError("cutoff must be a positive integer")
    for doc, grade in labels.items():
        if grade is not None and (
            isinstance(grade, bool)
            or not isinstance(grade, Integral)
            or grade not in (0, 1, 2)
        ):
            raise ValueError(f"Invalid grade for {doc!r}: {grade!r}")
    if len(set(ranking)) != len(ranking):
        raise ValueError("ranking contains duplicate paper IDs")
    top = list(ranking[:cutoff])
    absent = [doc for doc in top if doc not in labels]
    if absent:
        raise ValueError(f"Ranked IDs absent from the label pool: {absent!r}")
    return top


def _idcg(twos: int, ones: int, prefix: Sequence[float], cutoff: int) -> float:
    two_slots = min(twos, cutoff)
    positive_slots = min(twos + ones, cutoff)
    return prefix[two_slots] + prefix[positive_slots]


def metric_bounds(
    labels: Mapping[Hashable, int | None],
    ranking: Sequence[Hashable],
    cutoff: int = 10,
) -> dict[str, Any]:
    """Return exact pool-based nDCG and reciprocal-rank completion bounds.

    Every ID in ``ranking[:cutoff]`` must occur in ``labels``; the ranking must
    have no duplicates anywhere. Labels and ranking are never mutated. Known
    grades 1 and 2 are relevant for reciprocal rank. A zero ideal DCG gives
    nDCG 0. A truncated ranking has only its actual positions, without padding.

    ``judged_at10`` and ``unknown_at10`` count known and unknown labels in the
    observed top ``cutoff`` positions (the historical keys assume the default
    cutoff). ``ndcg_assignment_groups`` counts feasible top-position grade-count
    groups, not individual completions.

    For a fixed top completion, outside-top unknowns are all 2 at the minimum
    and all 0 at the maximum. For a fixed number of top unknown 2s and 1s, IDCG
    is fixed. Rearrangement places the highest grades on the smallest discounts
    for minimum DCG, and on the largest discounts for maximum DCG. Enumerating
    these count groups is exact and needs at most 66 groups for cutoff 10.
    """
    top = _validated_top(labels, ranking, cutoff)
    discounts = [1.0 / math.log2(rank + 1) for rank in range(1, cutoff + 1)]
    prefix = [0.0]
    for discount in discounts:
        prefix.append(prefix[-1] + discount)

    known_twos = sum(grade == 2 for grade in labels.values())
    known_ones = sum(grade == 1 for grade in labels.values())
    total_unknown = sum(grade is None for grade in labels.values())
    unknown_discounts = [discounts[i] for i, doc in enumerate(top) if labels[doc] is None]
    top_unknown = len(unknown_discounts)
    outside_unknown = total_unknown - top_unknown
    known_dcg = math.fsum(
        labels[doc] * discounts[i]
        for i, doc in enumerate(top)
        if labels[doc] is not None
    )

    small_prefix, large_prefix = [0.0], [0.0]
    for discount in sorted(unknown_discounts):
        small_prefix.append(small_prefix[-1] + discount)
    for discount in sorted(unknown_discounts, reverse=True):
        large_prefix.append(large_prefix[-1] + discount)

    ndcg_min, ndcg_max, groups = math.inf, -math.inf, 0
    for twos in range(top_unknown + 1):
        for ones in range(top_unknown - twos + 1):
            groups += 1
            minimum_dcg = known_dcg + small_prefix[twos] + small_prefix[twos + ones]
            maximum_dcg = known_dcg + large_prefix[twos] + large_prefix[twos + ones]
            maximum_ideal = _idcg(
                known_twos + twos + outside_unknown, known_ones + ones, prefix, cutoff
            )
            minimum_ideal = _idcg(known_twos + twos, known_ones + ones, prefix, cutoff)
            ndcg_min = min(ndcg_min, minimum_dcg / maximum_ideal if maximum_ideal else 0.0)
            ndcg_max = max(ndcg_max, maximum_dcg / minimum_ideal if minimum_ideal else 0.0)

    first_known = next(
        (i + 1 for i, doc in enumerate(top) if labels[doc] is not None and labels[doc] >= 1),
        None,
    )
    first_possible = next(
        (i + 1 for i, doc in enumerate(top) if labels[doc] is None or labels[doc] >= 1),
        None,
    )
    return {
        "ndcg_min": ndcg_min,
        "ndcg_max": ndcg_max,
        "mrr_min": 1.0 / first_known if first_known else 0.0,
        "mrr_max": 1.0 / first_possible if first_possible else 0.0,
        "judged_at10": len(top) - top_unknown,
        "unknown_at10": top_unknown,
        "ranked_at_cutoff": len(top),
        "cutoff": int(cutoff),
        "pool_size": len(labels),
        "pool_unknown": total_unknown,
        "ndcg_assignment_groups": groups,
    }


def paired_delta_bounds(
    labels: Mapping[Hashable, int | None],
    ranking_a: Sequence[Hashable],
    ranking_b: Sequence[Hashable],
    cutoff: int = 10,
    max_unknown_union: int = 12,
) -> dict[str, Any]:
    """Return exact B-minus-A bounds under a shared completion of pooled labels.

    nDCG differences use the same completed-pool IDCG. Enumerate ternary grades
    for unknown IDs in either top ranking; for each assignment, all other
    unknowns need only be set to 0 and to 2. The signed numerator is then fixed,
    so the shared-denominator endpoints attain the extrema. Reciprocal-rank
    differences independently enumerate binary relevance of the same union.

    A union exceeding ``max_unknown_union`` raises before producing any scores;
    no approximation or independent-endpoint substitution is made. These are
    missing-label completion bounds, not confidence intervals.
    """
    top_a = _validated_top(labels, ranking_a, cutoff)
    top_b = _validated_top(labels, ranking_b, cutoff)
    if (
        isinstance(max_unknown_union, bool)
        or not isinstance(max_unknown_union, Integral)
        or max_unknown_union < 0
    ):
        raise ValueError("max_unknown_union must be a nonnegative integer")
    unknown = list(dict.fromkeys(doc for doc in top_a + top_b if labels[doc] is None))
    count = len(unknown)
    if count > max_unknown_union:
        raise ValueError(
            f"Exact paired bounds require {count} union unknowns; guard is {max_unknown_union}"
        )

    discounts = [1.0 / math.log2(rank + 1) for rank in range(1, cutoff + 1)]
    prefix = [0.0]
    for discount in discounts:
        prefix.append(prefix[-1] + discount)
    coefficients = dict.fromkeys(unknown, 0.0)
    known_terms = []
    for sign, top in ((-1, top_a), (1, top_b)):
        for i, doc in enumerate(top):
            if labels[doc] is None:
                coefficients[doc] += sign * discounts[i]
            else:
                known_terms.append(sign * labels[doc] * discounts[i])
    known_delta = math.fsum(known_terms)
    weights = [coefficients[doc] for doc in unknown]
    known_twos = sum(grade == 2 for grade in labels.values())
    known_ones = sum(grade == 1 for grade in labels.values())
    outside_unknown = sum(grade is None for grade in labels.values()) - count
    ndcg_min, ndcg_max = math.inf, -math.inf
    for assignment in itertools.product((0, 1, 2), repeat=count):
        numerator = math.fsum([known_delta] + [grade * weight for grade, weight in zip(assignment, weights)])
        twos = known_twos + assignment.count(2)
        ones = known_ones + assignment.count(1)
        for outside_twos in (0, outside_unknown):
            ideal = _idcg(twos + outside_twos, ones, prefix, cutoff)
            delta = numerator / ideal if ideal else 0.0
            ndcg_min = min(ndcg_min, delta)
            ndcg_max = max(ndcg_max, delta)

    rank_maps = [{doc: i + 1 for i, doc in enumerate(top)} for top in (top_a, top_b)]
    first_known = [
        min((rank for doc, rank in ranks.items() if labels[doc] is not None and labels[doc] >= 1), default=math.inf)
        for ranks in rank_maps
    ]
    mrr_min, mrr_max = math.inf, -math.inf
    for relevance in itertools.product((False, True), repeat=count):
        reciprocal = []
        for ranks, known in zip(rank_maps, first_known):
            first = min(
                (ranks.get(doc, math.inf) for doc, relevant in zip(unknown, relevance) if relevant),
                default=math.inf,
            )
            reciprocal.append(1.0 / min(first, known))
        delta = reciprocal[1] - reciprocal[0]
        mrr_min = min(mrr_min, delta)
        mrr_max = max(mrr_max, delta)
    return {
        "direction": "b_minus_a",
        "ndcg_min": ndcg_min,
        "ndcg_max": ndcg_max,
        "mrr_min": mrr_min,
        "mrr_max": mrr_max,
        "unknown_union": count,
        "outside_unknown": outside_unknown,
        "ndcg_assignments": 3 ** count,
        "mrr_assignments": 2 ** count,
        "cutoff": int(cutoff),
    }


def verify_against_pytrec_eval(
    labels: Mapping[Hashable, int],
    ranking: Sequence[Hashable],
    cutoff: int = 10,
    tolerance: float = 1e-12,
) -> dict[str, float]:
    """Check a fully graded fixture with optional, established ``pytrec_eval``.

    Import occurs only on explicit invocation. Unknown labels are rejected:
    this helper never creates zero-valued qrels for an unknown judgment. The
    submitted run is truncated to implement reciprocal rank at the cutoff.
    """
    top = _validated_top(labels, ranking, cutoff)
    if any(grade is None for grade in labels.values()):
        raise ValueError("pytrec_eval verification requires fully graded labels")
    import pytrec_eval  # Optional validation dependency, never needed for bounds.

    string_ids = [str(doc) for doc in labels]
    if len(set(string_ids)) != len(string_ids):
        raise ValueError("paper IDs collide after conversion to pytrec_eval strings")
    qrels = {"fixture": {str(doc): int(grade) for doc, grade in labels.items()}}
    run = {"fixture": {str(doc): float(len(top) - i) for i, doc in enumerate(top)}}
    ndcg_key = f"ndcg_cut_{cutoff}"
    measured = pytrec_eval.RelevanceEvaluator(qrels, {ndcg_key, "recip_rank"}).evaluate(run)
    # Some versions omit an empty run query; both metrics are zero in that case.
    actual = measured.get("fixture", {ndcg_key: 0.0, "recip_rank": 0.0})
    expected = metric_bounds(labels, ranking, cutoff)
    for actual_key, expected_key in ((ndcg_key, "ndcg_min"), ("recip_rank", "mrr_min")):
        if not math.isclose(actual[actual_key], expected[expected_key], rel_tol=0.0, abs_tol=tolerance):
            raise AssertionError((actual_key, actual[actual_key], expected[expected_key]))
    return {"ndcg": actual[ndcg_key], "mrr": actual["recip_rank"]}


def _brute_force(
    labels: Mapping[Hashable, int | None], ranking: Sequence[Hashable], cutoff: int
) -> tuple[dict[str, float], int]:
    """Independent small-fixture oracle: enumerate every actual completion."""
    unknown = [doc for doc, grade in labels.items() if grade is None]
    ndcgs, reciprocal_ranks = [], []
    for grades in itertools.product((0, 1, 2), repeat=len(unknown)):
        completed = dict(labels)
        completed.update(zip(unknown, grades))
        ideal = sorted(completed.values(), reverse=True)[:cutoff]
        denominator = sum(grade / math.log2(i + 2) for i, grade in enumerate(ideal))
        numerator = sum(
            completed[doc] / math.log2(i + 2) for i, doc in enumerate(ranking[:cutoff])
        )
        ndcgs.append(numerator / denominator if denominator else 0.0)
        reciprocal_ranks.append(next(
            (1.0 / (i + 1) for i, doc in enumerate(ranking[:cutoff]) if completed[doc] >= 1),
            0.0,
        ))
    return {
        "ndcg_min": min(ndcgs), "ndcg_max": max(ndcgs),
        "mrr_min": min(reciprocal_ranks), "mrr_max": max(reciprocal_ranks),
    }, len(ndcgs)


def _brute_force_pair(
    labels: Mapping[Hashable, int | None],
    ranking_a: Sequence[Hashable],
    ranking_b: Sequence[Hashable],
    cutoff: int,
) -> dict[str, float]:
    """Independent full-pool ternary oracle for joint B-minus-A bounds."""
    unknown = [doc for doc, grade in labels.items() if grade is None]
    ndcg_deltas, mrr_deltas = [], []
    for grades in itertools.product((0, 1, 2), repeat=len(unknown)):
        completed = dict(labels)
        completed.update(zip(unknown, grades))
        ideal = sorted(completed.values(), reverse=True)[:cutoff]
        denominator = sum(grade / math.log2(i + 2) for i, grade in enumerate(ideal))
        values = []
        for ranking in (ranking_a, ranking_b):
            numerator = sum(
                completed[doc] / math.log2(i + 2) for i, doc in enumerate(ranking[:cutoff])
            )
            ndcg = numerator / denominator if denominator else 0.0
            reciprocal = next(
                (1.0 / (i + 1) for i, doc in enumerate(ranking[:cutoff]) if completed[doc] >= 1),
                0.0,
            )
            values.append((ndcg, reciprocal))
        ndcg_deltas.append(values[1][0] - values[0][0])
        mrr_deltas.append(values[1][1] - values[0][1])
    return {
        "ndcg_min": min(ndcg_deltas), "ndcg_max": max(ndcg_deltas),
        "mrr_min": min(mrr_deltas), "mrr_max": max(mrr_deltas),
    }


def self_check(check_pytrec_eval: bool = False) -> dict[str, Any]:
    """Run reproducible brute-force, input-validation, and optional library checks."""
    fixtures = [
        ({}, [], 3),
        ({"a": 0}, ["a"], 1),
        ({"a": None}, ["a"], 1),
        ({"a": 1, "b": None}, ["a"], 1),
        ({"a": None, "b": 2, "c": None, "d": 1}, ["a", "b", "c"], 3),
        ({"a": 0, "b": None, "c": None}, ["b", "a"], 2),
        ({"a": 1, "b": 2}, [], 2),
    ]
    rng = random.Random(20261201)
    for _ in range(160):
        size = rng.randint(1, 7)
        labels = {f"d{i}": rng.choice((0, 1, 2, None)) for i in range(size)}
        ranking = list(labels)
        rng.shuffle(ranking)
        ranking = ranking[:rng.randint(0, size)]
        fixtures.append((labels, ranking, rng.randint(1, 5)))

    completions = 0
    library_checks = 0
    for labels, ranking, cutoff in fixtures:
        labels_snapshot, ranking_snapshot = dict(labels), list(ranking)
        actual = metric_bounds(labels, ranking, cutoff)
        expected, count = _brute_force(labels, ranking, cutoff)
        completions += count
        for key, value in expected.items():
            if not math.isclose(actual[key], value, rel_tol=0.0, abs_tol=1e-12):
                raise AssertionError((key, actual[key], value, labels, ranking, cutoff))
        ranking_b = list(reversed(list(labels)))
        paired = paired_delta_bounds(labels, ranking, ranking_b, cutoff)
        expected_pair = _brute_force_pair(labels, ranking, ranking_b, cutoff)
        for key, value in expected_pair.items():
            if not math.isclose(paired[key], value, rel_tol=0.0, abs_tol=1e-12):
                raise AssertionError(("paired", key, paired[key], value, labels, ranking, ranking_b, cutoff))
        assert labels == labels_snapshot and ranking == ranking_snapshot
        assert actual["judged_at10"] + actual["unknown_at10"] == len(ranking[:cutoff])
        if check_pytrec_eval and labels:
            # These are explicit synthetic oracle completions, never input qrels.
            for fill in (0, 1, 2):
                completed = {doc: fill if grade is None else grade for doc, grade in labels.items()}
                verify_against_pytrec_eval(completed, ranking, cutoff)
                library_checks += 1

    counterexample = metric_bounds({"known": 1, "outside": None}, ["known"], 1)
    zero_scenario = metric_bounds({"known": 1, "outside": 0}, ["known"], 1)
    assert counterexample["ndcg_min"] == 0.5 < zero_scenario["ndcg_min"] == 1.0
    stress_labels = {"positive_outside": 1, **{f"u{i}": None for i in range(10)}}
    stress = metric_bounds(stress_labels, [f"u{i}" for i in range(10)])
    assert stress["ndcg_assignment_groups"] == 66
    assert stress["ndcg_min"] == 0.0 and math.isclose(stress["ndcg_max"], 1.0)
    try:
        paired_delta_bounds(stress_labels, [f"u{i}" for i in range(10)], [], max_unknown_union=9)
    except ValueError:
        pass
    else:
        raise AssertionError("Paired union guard did not reject an oversized union")

    invalid = [
        ({"a": 1}, ["missing"], 10),
        ({"a": 1}, ["a", "a"], 1),
        ({"a": -1}, ["a"], 10),
        ({"a": 3}, ["a"], 10),
        ({"a": True}, ["a"], 10),
        ({"a": 1}, ["a"], 0),
    ]
    for args in invalid:
        try:
            metric_bounds(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid input accepted: {args!r}")
    # An unobserved tail ID does not enter the cutoff-specific pool estimand.
    assert metric_bounds({"a": 1}, ["a", "tail_outside_pool"], 1)["ndcg_min"] == 1.0
    return {
        "status": "passed",
        "brute_force_fixtures": len(fixtures),
        "brute_force_completions": completions,
        "paired_brute_force_fixtures": len(fixtures),
        "invalid_input_checks": len(invalid),
        "ten_unknown_assignment_groups": stress["ndcg_assignment_groups"],
        "unknown_zero_counterexample": {
            "zero_scenario_ndcg": zero_scenario["ndcg_min"],
            "exact_ndcg_min": counterexample["ndcg_min"],
        },
        "pytrec_eval_checks": library_checks,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true", help="run independent small-fixture checks")
    parser.add_argument("--pytrec-eval", action="store_true", help="also verify completed fixtures with pytrec_eval")
    args = parser.parse_args()
    if args.self_check or args.pytrec_eval:
        print(json.dumps(self_check(args.pytrec_eval), indent=2))
    else:
        parser.print_help()
