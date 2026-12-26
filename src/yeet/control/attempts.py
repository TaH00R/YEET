from enum import Enum


class AttemptDecision(Enum):
    SHOOT = "shoot"
    RETRY = "retry"
    MASTERED = "mastered"
    STOP = "stop"


def decide_attempt(report: dict) -> AttemptDecision:
    if report.get("executed") is not True:
        return AttemptDecision.STOP

    if report.get("settled") is not True:
        return AttemptDecision.STOP

    if report.get("recovery_error"):
        return AttemptDecision.STOP

    result = report.get("level_result")

    if result is not None:
        if result.get("complete") is not True:
            return AttemptDecision.STOP

        if result.get("terminal") is not True:
            return AttemptDecision.STOP

        if result.get("state") == "defeat":
            if result.get("action") == "retry":
                return AttemptDecision.RETRY

            return AttemptDecision.STOP

        if result.get("state") != "victory":
            return AttemptDecision.STOP

        stars = result.get("stars")

        if type(stars) is not int:
            return AttemptDecision.STOP

        if (
            stars == 3
            and result.get("mastered") is True
            and result.get("action") == "advance"
        ):
            return AttemptDecision.MASTERED

        if (
            stars in (1, 2)
            and result.get("mastered") is False
            and result.get("action") == "retry"
        ):
            return AttemptDecision.RETRY

        return AttemptDecision.STOP

    if report.get("outcome_state") != "playing":
        return AttemptDecision.STOP

    observation = report.get("post_shot")

    if not observation:
        return AttemptDecision.STOP

    if observation.get("ready_to_plan") is not True:
        return AttemptDecision.STOP

    if observation.get("birds", 0) <= 0:
        return AttemptDecision.STOP

    if observation.get("pigs", 0) <= 0:
        return AttemptDecision.STOP

    return AttemptDecision.SHOOT


def first_shot_parameters(attempts):
    parameters = []

    for attempt in attempts:
        report = next(
            (shot for shot in attempt.get("shots", []) if shot.get("executed") is True),
            None,
        )

        if report is None:
            continue

        shot = report.get("shot")

        if shot is None:
            continue

        parameters.append(
            (
                float(shot["distance"]),
                float(shot["angle"]),
            )
        )

    return tuple(parameters)
