from itertools import product
from math import fsum, prod
from random import Random

import pytest

from yeet.world.existence import (
    ExistenceBelief,
    ExistenceConfig,
    ExistenceEvidence,
    ExistenceFilter,
    ExistenceStatus,
    bayesian_update,
    count_distribution,
    count_variance,
    expected_count,
)


def test_initial_belief():
    model = ExistenceFilter()
    belief = model.initialize()

    assert belief.probability == 0.60
    assert belief.observations == 0
    assert not belief.confirmed_destroyed


def test_known_bayesian_update():
    result = bayesian_update(
        prior=0.60,
        likelihood_present=0.90,
        likelihood_absent=0.05,
    )

    assert result == pytest.approx(0.54 / 0.56)


@pytest.mark.parametrize(
    "prior",
    [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99],
)
def test_equal_likelihood_preserves_prior(prior):
    assert bayesian_update(
        prior,
        0.5,
        0.5,
    ) == pytest.approx(prior)


def test_detection_increases_probability():
    model = ExistenceFilter()
    belief = model.initialize()

    updated = model.update(
        belief,
        ExistenceEvidence.DETECTED,
    )

    assert updated.probability > belief.probability
    assert updated.detections == 1
    assert updated.observations == 1


def test_missing_decreases_probability():
    model = ExistenceFilter()
    belief = model.initialize(0.95)

    updated = model.update(
        belief,
        ExistenceEvidence.MISSING,
    )

    assert updated.probability < belief.probability
    assert updated.misses == 1


@pytest.mark.parametrize(
    "visibility",
    [0.0, 0.1, 0.25, 0.5, 0.75, 1.0],
)
def test_visibility_controls_absence_evidence(visibility):
    model = ExistenceFilter()
    belief = model.initialize(0.90)

    updated = model.update(
        belief,
        ExistenceEvidence.MISSING,
        visibility=visibility,
    )

    present = 1.0 - visibility * 0.85
    absent = 1.0 - visibility * 0.05

    expected = bayesian_update(
        0.90,
        present,
        absent,
    )

    assert updated.probability == pytest.approx(expected)


@pytest.mark.parametrize(
    "visibility",
    [0.0, 0.1, 0.25, 0.5, 1.0],
)
def test_unobservable_preserves_belief(visibility):
    model = ExistenceFilter()
    belief = model.initialize(0.95)

    result = model.update(
        belief,
        ExistenceEvidence.UNOBSERVABLE,
        visibility=visibility,
    )

    assert result == belief


def test_zero_visibility_preserves_belief():
    model = ExistenceFilter()
    belief = model.initialize(0.95)

    for _ in range(100):
        belief = model.update(
            belief,
            ExistenceEvidence.MISSING,
            visibility=0.0,
        )

    assert belief.probability == 0.95
    assert belief.observations == 0


@pytest.mark.parametrize(
    "evidence",
    list(ExistenceEvidence),
)
def test_zero_reliability_preserves_belief(evidence):
    model = ExistenceFilter()
    belief = model.initialize()

    result = model.update(
        belief,
        evidence,
        reliability=0.0,
    )

    assert result == belief


@pytest.mark.parametrize(
    "reliability",
    [0.1, 0.25, 0.5, 0.75, 1.0],
)
def test_evidence_discount(reliability):
    model = ExistenceFilter()
    belief = model.initialize(0.60)

    updated = model.update(
        belief,
        ExistenceEvidence.DETECTED,
        reliability=reliability,
    )

    present = 1.0 - reliability + reliability * 0.85

    absent = 1.0 - reliability + reliability * 0.05

    assert updated.probability == pytest.approx(
        bayesian_update(
            0.60,
            present,
            absent,
        )
    )


def test_repeated_detection_saturates():
    model = ExistenceFilter()
    belief = model.initialize()

    for _ in range(100):
        belief = model.update(
            belief,
            ExistenceEvidence.DETECTED,
        )

    assert belief.probability == (model.config.maximum_probability)

    assert belief.detections == 100


def test_repeated_missing_saturates():
    model = ExistenceFilter()
    belief = model.initialize()

    for _ in range(100):
        belief = model.update(
            belief,
            ExistenceEvidence.MISSING,
        )

    assert belief.probability == (model.config.minimum_probability)

    assert not belief.confirmed_destroyed

    assert model.status(belief) == ExistenceStatus.UNLIKELY


def test_recovery_from_low_probability():
    model = ExistenceFilter()
    belief = model.initialize(0.001)

    for _ in range(10):
        belief = model.update(
            belief,
            ExistenceEvidence.DETECTED,
        )

    assert belief.probability >= 0.95


def test_destruction_evidence():
    model = ExistenceFilter()
    belief = model.initialize(0.95)

    updated = model.update(
        belief,
        ExistenceEvidence.DESTRUCTION,
    )

    assert updated.probability < belief.probability
    assert updated.destruction_evidence == 1
    assert not updated.confirmed_destroyed


def test_confirmed_destruction():
    model = ExistenceFilter()
    belief = model.initialize(0.95)

    destroyed = model.confirm_destroyed(belief)

    assert destroyed.probability == 0.0
    assert destroyed.confirmed_destroyed

    assert model.status(destroyed) == ExistenceStatus.DESTROYED


@pytest.mark.parametrize(
    "evidence",
    list(ExistenceEvidence),
)
def test_destroyed_identity_cannot_revive(evidence):
    model = ExistenceFilter()

    destroyed = model.confirm_destroyed(model.initialize())

    result = model.update(
        destroyed,
        evidence,
    )

    assert result == destroyed


@pytest.mark.parametrize(
    "probability,status",
    [
        (0.999, ExistenceStatus.PRESENT),
        (0.95, ExistenceStatus.PRESENT),
        (0.94, ExistenceStatus.PROBABLE),
        (0.70, ExistenceStatus.PROBABLE),
        (0.50, ExistenceStatus.UNCERTAIN),
        (0.21, ExistenceStatus.UNCERTAIN),
        (0.20, ExistenceStatus.UNLIKELY),
        (0.001, ExistenceStatus.UNLIKELY),
    ],
)
def test_status_thresholds(probability, status):
    model = ExistenceFilter()

    belief = model.initialize(probability)

    assert model.status(belief) == status


def test_immutable_belief():
    model = ExistenceFilter()
    original = model.initialize()

    updated = model.update(
        original,
        ExistenceEvidence.DETECTED,
    )

    assert original.probability == 0.60
    assert original.observations == 0
    assert updated.observations == 1


def test_empty_count_distribution():
    result = count_distribution([])

    assert result.probabilities == (1.0,)
    assert result.expected_count == 0.0
    assert result.variance == 0.0
    assert result.most_likely_count == 0
    assert result.probability_empty == 1.0


def test_single_bernoulli():
    result = count_distribution([0.8])

    assert result.probabilities == pytest.approx((0.2, 0.8))


def test_two_bernoulli_variables():
    result = count_distribution([0.6, 0.8])

    assert result.probabilities == pytest.approx((0.08, 0.44, 0.48))


@pytest.mark.parametrize("count", range(1, 21))
def test_certain_entities(count):
    result = count_distribution([1.0] * count)

    assert result.expected_count == count
    assert result.most_likely_count == count
    assert result.probability_exactly(count) == 1.0
    assert result.variance == 0.0


@pytest.mark.parametrize("count", range(1, 21))
def test_absent_entities(count):
    result = count_distribution([0.0] * count)

    assert result.expected_count == 0.0
    assert result.probability_empty == 1.0
    assert result.most_likely_count == 0


def test_mixed_certain_entities():
    result = count_distribution([1.0, 0.0, 1.0, 0.0])

    assert result.probability_exactly(2) == 1.0
    assert result.expected_count == 2.0
    assert result.variance == 0.0


def test_probability_queries():
    result = count_distribution([0.6, 0.8])

    assert result.probability_at_least(1) == pytest.approx(0.92)

    assert result.probability_at_least(2) == pytest.approx(0.48)

    assert result.probability_at_least(3) == 0.0
    assert result.probability_at_least(0) == 1.0
    assert result.probability_exactly(-1) == 0.0
    assert result.probability_exactly(3) == 0.0


@pytest.mark.parametrize("seed", range(20))
def test_distribution_moments(seed):
    rng = Random(seed)

    probabilities = [rng.random() for _ in range(50)]

    result = count_distribution(probabilities)

    assert fsum(result.probabilities) == pytest.approx(1.0)

    assert all(probability >= 0.0 for probability in result.probabilities)

    assert result.expected_count == pytest.approx(expected_count(probabilities))

    assert result.variance == pytest.approx(count_variance(probabilities))


def brute_force_distribution(probabilities):
    result = [0.0] * (len(probabilities) + 1)

    for states in product(
        (0, 1),
        repeat=len(probabilities),
    ):
        probability = prod(
            p if state else 1.0 - p
            for state, p in zip(
                states,
                probabilities,
                strict=True,
            )
        )

        result[sum(states)] += probability

    return result


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("count", [2, 3, 5, 8])
def test_against_brute_force(seed, count):
    rng = Random(seed)

    probabilities = [rng.random() for _ in range(count)]

    result = count_distribution(probabilities)

    expected = brute_force_distribution(probabilities)

    assert result.probabilities == pytest.approx(expected)


@pytest.mark.parametrize(
    "probability",
    [-0.1, 1.1, float("inf"), float("nan")],
)
def test_invalid_probability(probability):
    with pytest.raises(ValueError):
        bayesian_update(
            probability,
            0.8,
            0.1,
        )

    with pytest.raises(ValueError):
        count_distribution([probability])

    with pytest.raises(ValueError):
        ExistenceFilter().initialize(probability)


def test_impossible_evidence():
    with pytest.raises(ValueError):
        bayesian_update(
            0.5,
            0.0,
            0.0,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"initial_probability": -1.0},
        {"detection_probability": 1.1},
        {"false_positive_probability": 0.9},
        {"destruction_if_present": 0.99},
        {"minimum_probability": 0.0},
        {"maximum_probability": 1.0},
        {"present_threshold": 0.5},
        {"unlikely_threshold": 0.8},
        {"probable_threshold": 1.0},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        ExistenceConfig(**kwargs)


def test_invalid_evidence_counts():
    with pytest.raises(ValueError):
        ExistenceBelief(
            probability=0.5,
            observations=2,
            detections=1,
        )


def test_invalid_confirmed_destruction():
    with pytest.raises(ValueError):
        ExistenceBelief(
            probability=0.5,
            confirmed_destroyed=True,
        )
