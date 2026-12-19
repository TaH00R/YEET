from yeet.control.observation_consensus import (
    EntityCounts,
    ObservationConsensus,
)


def test_empty_consensus():
    result = ObservationConsensus().snapshot()

    assert result.counts is None
    assert not result.stable


def test_single_observation_not_stable():
    consensus = ObservationConsensus()

    result = consensus.observe(EntityCounts(3, 2, 11, True))

    assert not result.stable


def test_three_matching_observations():
    consensus = ObservationConsensus()

    counts = EntityCounts(3, 2, 11, True)

    for _ in range(3):
        result = consensus.observe(counts)

    assert result.stable
    assert result.confidence == 1.0


def test_noisy_live_observations():
    consensus = ObservationConsensus()

    for birds in (3, 1, 3, 3):
        result = consensus.observe(
            EntityCounts(
                birds,
                1,
                10,
                True,
            )
        )

    assert result.stable
    assert result.counts.birds == 3
    assert result.confidence == 0.75


def test_latest_disagreement_blocks_consensus():
    consensus = ObservationConsensus()

    counts = EntityCounts(3, 2, 11, True)

    for _ in range(3):
        consensus.observe(counts)

    result = consensus.observe(EntityCounts(1, 2, 11, False))

    assert not result.stable


def test_window_bounded():
    consensus = ObservationConsensus()

    for _ in range(20):
        result = consensus.observe(EntityCounts(3, 2, 11, True))

    assert result.observations == 5


def test_reset():
    consensus = ObservationConsensus()

    consensus.observe(EntityCounts(3, 2, 11, True))

    consensus.reset()

    assert consensus.snapshot().observations == 0
