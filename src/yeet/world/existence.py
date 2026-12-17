from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from math import fsum, isfinite, sqrt


def validate_probability(value: float) -> None:
    if not isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("Invalid probability")


class ExistenceEvidence(StrEnum):
    DETECTED = "detected"
    MISSING = "missing"
    UNOBSERVABLE = "unobservable"
    DESTRUCTION = "destruction"


class ExistenceStatus(StrEnum):
    PRESENT = "present"
    PROBABLE = "probable"
    UNCERTAIN = "uncertain"
    UNLIKELY = "unlikely"
    DESTROYED = "destroyed"


@dataclass(frozen=True, slots=True)
class ExistenceConfig:
    initial_probability: float = 0.60
    detection_probability: float = 0.85
    false_positive_probability: float = 0.05
    destruction_if_present: float = 0.02
    destruction_if_absent: float = 0.95
    minimum_probability: float = 0.001
    maximum_probability: float = 0.999
    present_threshold: float = 0.95
    probable_threshold: float = 0.70
    unlikely_threshold: float = 0.20

    def __post_init__(self) -> None:
        values = (
            self.initial_probability,
            self.detection_probability,
            self.false_positive_probability,
            self.destruction_if_present,
            self.destruction_if_absent,
            self.minimum_probability,
            self.maximum_probability,
            self.present_threshold,
            self.probable_threshold,
            self.unlikely_threshold,
        )

        for value in values:
            validate_probability(value)

        if not (0.0 < self.minimum_probability < self.maximum_probability < 1.0):
            raise ValueError("Invalid probability bounds")

        if not (
            self.minimum_probability
            <= self.initial_probability
            <= self.maximum_probability
        ):
            raise ValueError("Invalid initial probability")

        if not (
            0.0 < self.false_positive_probability < self.detection_probability < 1.0
        ):
            raise ValueError("Invalid observation model")

        if not (0.0 < self.destruction_if_present < self.destruction_if_absent < 1.0):
            raise ValueError("Invalid destruction model")

        if not (
            self.minimum_probability
            < self.unlikely_threshold
            < self.probable_threshold
            < self.present_threshold
            <= self.maximum_probability
        ):
            raise ValueError("Invalid status thresholds")


DEFAULT_CONFIG = ExistenceConfig()


@dataclass(frozen=True, slots=True)
class ExistenceBelief:
    probability: float
    observations: int = 0
    detections: int = 0
    misses: int = 0
    destruction_evidence: int = 0
    confirmed_destroyed: bool = False

    def __post_init__(self) -> None:
        validate_probability(self.probability)

        counts = (
            self.observations,
            self.detections,
            self.misses,
            self.destruction_evidence,
        )

        if any(type(value) is not int or value < 0 for value in counts):
            raise ValueError("Invalid evidence count")

        if self.observations != (
            self.detections + self.misses + self.destruction_evidence
        ):
            raise ValueError("Inconsistent evidence counts")

        if self.confirmed_destroyed and self.probability != 0.0:
            raise ValueError("Invalid destruction state")


def bayesian_update(
    prior: float,
    likelihood_present: float,
    likelihood_absent: float,
) -> float:
    validate_probability(prior)
    validate_probability(likelihood_present)
    validate_probability(likelihood_absent)

    present = likelihood_present * prior
    absent = likelihood_absent * (1.0 - prior)

    evidence = present + absent

    if evidence <= 0.0:
        raise ValueError("Impossible observation")

    return present / evidence


class ExistenceFilter:
    def __init__(
        self,
        config: ExistenceConfig = DEFAULT_CONFIG,
    ) -> None:
        self.config = config

    def initialize(
        self,
        probability: float | None = None,
    ) -> ExistenceBelief:
        value = self.config.initial_probability if probability is None else probability

        validate_probability(value)

        return ExistenceBelief(
            probability=self._clamp(value),
        )

    def _clamp(self, probability: float) -> float:
        return max(
            self.config.minimum_probability,
            min(
                self.config.maximum_probability,
                probability,
            ),
        )

    def status(
        self,
        belief: ExistenceBelief,
    ) -> ExistenceStatus:
        if belief.confirmed_destroyed:
            return ExistenceStatus.DESTROYED

        probability = belief.probability

        if probability >= self.config.present_threshold:
            return ExistenceStatus.PRESENT

        if probability >= self.config.probable_threshold:
            return ExistenceStatus.PROBABLE

        if probability <= self.config.unlikely_threshold:
            return ExistenceStatus.UNLIKELY

        return ExistenceStatus.UNCERTAIN

    def update(
        self,
        belief: ExistenceBelief,
        evidence: ExistenceEvidence,
        visibility: float = 1.0,
        reliability: float = 1.0,
    ) -> ExistenceBelief:
        validate_probability(visibility)
        validate_probability(reliability)

        if not isinstance(evidence, ExistenceEvidence):
            raise TypeError("Invalid evidence")

        if belief.confirmed_destroyed:
            return belief

        if evidence == ExistenceEvidence.UNOBSERVABLE or reliability == 0.0:
            return belief

        detections = belief.detections
        misses = belief.misses
        destruction = belief.destruction_evidence

        if evidence == ExistenceEvidence.DETECTED:
            present = self.config.detection_probability
            absent = self.config.false_positive_probability
            detections += 1

        elif evidence == ExistenceEvidence.MISSING:
            if visibility == 0.0:
                return belief

            present = 1.0 - visibility * self.config.detection_probability

            absent = 1.0 - visibility * self.config.false_positive_probability

            misses += 1

        else:
            present = self.config.destruction_if_present
            absent = self.config.destruction_if_absent
            destruction += 1

        present = (1.0 - reliability) + reliability * present

        absent = (1.0 - reliability) + reliability * absent

        probability = bayesian_update(
            belief.probability,
            present,
            absent,
        )

        return ExistenceBelief(
            probability=self._clamp(probability),
            observations=belief.observations + 1,
            detections=detections,
            misses=misses,
            destruction_evidence=destruction,
        )

    def confirm_destroyed(
        self,
        belief: ExistenceBelief,
    ) -> ExistenceBelief:
        return ExistenceBelief(
            probability=0.0,
            observations=belief.observations,
            detections=belief.detections,
            misses=belief.misses,
            destruction_evidence=belief.destruction_evidence,
            confirmed_destroyed=True,
        )


@dataclass(frozen=True, slots=True)
class CountDistribution:
    probabilities: tuple[float, ...]

    @property
    def expected_count(self) -> float:
        return fsum(
            count * probability for count, probability in enumerate(self.probabilities)
        )

    @property
    def variance(self) -> float:
        mean = self.expected_count

        return fsum(
            (count - mean) ** 2 * probability
            for count, probability in enumerate(self.probabilities)
        )

    @property
    def standard_deviation(self) -> float:
        return sqrt(max(0.0, self.variance))

    @property
    def most_likely_count(self) -> int:
        return max(
            range(len(self.probabilities)),
            key=self.probabilities.__getitem__,
        )

    @property
    def probability_empty(self) -> float:
        return self.probabilities[0]

    def probability_exactly(
        self,
        count: int,
    ) -> float:
        if count < 0 or count >= len(self.probabilities):
            return 0.0

        return self.probabilities[count]

    def probability_at_least(
        self,
        count: int,
    ) -> float:
        if count <= 0:
            return 1.0

        return min(
            1.0,
            fsum(self.probabilities[count:]),
        )


def count_distribution(
    probabilities: Sequence[float],
) -> CountDistribution:
    distribution = [1.0]

    for probability in probabilities:
        validate_probability(probability)

        distribution.append(0.0)

        for count in range(
            len(distribution) - 1,
            0,
            -1,
        ):
            distribution[count] = (
                distribution[count] * (1.0 - probability)
                + distribution[count - 1] * probability
            )

        distribution[0] *= 1.0 - probability

    total = fsum(distribution)

    return CountDistribution(
        probabilities=tuple(value / total for value in distribution),
    )


def expected_count(
    probabilities: Sequence[float],
) -> float:
    for probability in probabilities:
        validate_probability(probability)

    return fsum(probabilities)


def count_variance(
    probabilities: Sequence[float],
) -> float:
    for probability in probabilities:
        validate_probability(probability)

    return fsum(probability * (1.0 - probability) for probability in probabilities)
