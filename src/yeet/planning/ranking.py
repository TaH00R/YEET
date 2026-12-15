from collections.abc import Iterable
from dataclasses import dataclass

from yeet.physics.support_graph import SupportGraph
from yeet.planning.candidate import ShotCandidate
from yeet.planning.evaluation import (
    DEFAULT_EVALUATION_CONFIG,
    EvaluationConfig,
    ShotEvaluation,
    evaluate_shot,
)


@dataclass(frozen=True, slots=True)
class RankingResult:
    evaluations: tuple[ShotEvaluation, ...]

    @property
    def best(self) -> ShotEvaluation | None:
        if not self.evaluations:
            return None

        return self.evaluations[0]

    @property
    def evaluated_count(self) -> int:
        return len(self.evaluations)

    @property
    def productive_count(self) -> int:
        return sum(evaluation.reward > 0 for evaluation in self.evaluations)

    @property
    def completion_count(self) -> int:
        return sum(evaluation.level_completed for evaluation in self.evaluations)


def rank_shots(
    graph: SupportGraph,
    candidates: Iterable[ShotCandidate],
    ground_y: float,
    gravity: float,
    config: EvaluationConfig = DEFAULT_EVALUATION_CONFIG,
) -> RankingResult:
    evaluations = []
    seen = set()

    for candidate in candidates:
        if candidate.candidate_id in seen:
            raise ValueError("Duplicate candidate ID")

        seen.add(candidate.candidate_id)

        evaluation = evaluate_shot(
            graph,
            candidate,
            ground_y,
            gravity,
            config,
        )

        evaluations.append(evaluation)

    evaluations.sort(
        key=lambda evaluation: (
            -evaluation.utility,
            -evaluation.eliminated_pigs,
            -evaluation.destroyed_blocks,
            evaluation.candidate.flight_time,
            evaluation.candidate.candidate_id,
        )
    )

    return RankingResult(evaluations=tuple(evaluations))
