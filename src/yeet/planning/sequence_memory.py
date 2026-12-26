from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ShotRecord:
    distance: float
    angle: float
    pigs_before: int
    pigs_after: int

    @property
    def parameters(self):
        return self.distance, self.angle

    @property
    def productive(self):
        return self.pigs_after < self.pigs_before


@dataclass(frozen=True, slots=True)
class SequencePlan:
    prefix: tuple[ShotRecord, ...] = ()
    tried: tuple[tuple[float, float], ...] = ()

    def replay(self, shot_index):
        if not 1 <= shot_index <= len(self.prefix):
            return None

        return self.prefix[shot_index - 1]


def same_shot(first, second, distance_tolerance=0.5, angle_tolerance=0.4):
    return (
        abs(first.distance - second.distance) <= distance_tolerance
        and abs(first.angle - second.angle) <= angle_tolerance
    )


def starts_with(records, prefix):
    return len(records) >= len(prefix) and all(
        same_shot(record, expected) and record.pigs_after == expected.pigs_after
        for record, expected in zip(records, prefix, strict=False)
    )


def shot_records(attempt):
    result = attempt.get("result")

    if not result or result.get("complete") is not True:
        return ()

    reports = [shot for shot in attempt.get("shots", ()) if shot.get("executed")]
    records = []

    for index, report in enumerate(reports):
        shot = report.get("shot")
        before = report.get("pig_count")

        if shot is None or type(before) is not int or before < 1:
            return ()

        if index + 1 < len(reports):
            after = reports[index + 1].get("pig_count")
        elif result.get("state") == "victory":
            after = 0
        else:
            after = before

        if type(after) is not int:
            return ()

        records.append(
            ShotRecord(
                float(shot["distance"]),
                float(shot["angle"]),
                before,
                min(before, after),
            )
        )

    return tuple(records)


def can_improve(prefix, fewest_birds):
    """A won level only gains from an opening that can finish with fewer birds."""
    return fewest_birds is None or (
        len(prefix) + 1 < fewest_birds and all(record.productive for record in prefix)
    )


def plan_sequence(attempts, patience=3):
    if patience < 1:
        raise ValueError("Invalid sequence patience")

    histories = [records for records in map(shot_records, attempts) if records]
    fewest_birds = min(
        (len(records) for records in histories if records[-1].pigs_after == 0),
        default=None,
    )
    nodes = {}

    for records in histories:
        for length in range(1, len(records)):
            if records[length - 1].productive and records[length - 1].pigs_after:
                nodes.setdefault(length, []).append(records[:length])

    prefixes = sorted(
        (
            prefix
            for group in nodes.values()
            for prefix in group
            if can_improve(prefix, fewest_birds)
        ),
        key=lambda prefix: (prefix[-1].pigs_after, len(prefix)),
    )

    for prefix in (*prefixes, ()):
        distinct = []

        for records in histories:
            if len(records) <= len(prefix) or not starts_with(records, prefix):
                continue

            following = records[len(prefix)]

            if not any(same_shot(following, other) for other in distinct):
                distinct.append(following)

        tried = tuple(record.parameters for record in distinct)

        if not prefix or len(tried) < patience:
            return SequencePlan(prefix, tried)

    return SequencePlan()
