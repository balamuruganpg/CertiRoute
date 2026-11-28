"""Strict threshold routing with conservative scope and artifact failure handling."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Literal

from certiroute.calibration.artifact import CalibrationArtifact
from certiroute.config import GatewayConfig
from certiroute.provenance import content_hash as content_hash
from certiroute.router import features as prompt_features
from certiroute.router.predictor import Predictor, load_predictor
from certiroute.router.scope import in_calibrated_scope


@dataclass(frozen=True)
class RoutingDecision:
    tier: Literal["cheap", "strong"]
    epsilon: float
    reason: str
    scope: Literal["in", "out", "bypass"] = "out"
    score: float | None = None
    calibration_id: str | None = None
    degraded: bool = False


def certification(
    score: float,
    threshold: float,
    feature_key: str,
    prompt_key: str,
    zero_regret_features: Mapping[str, Sequence[str]],
) -> tuple[Literal["cheap", "strong"], str]:
    """Cheap only when the score clears the threshold and the prompt is covered.

    A feature vector calibrated entirely at regret 0 does not measure any other
    string that extracts to the same vector. Those prompts stay strong instead of
    inheriting the certified score. Vectors that were never calibrated, and the
    prompts that were, keep the ordinary strict ``score > threshold`` rule.
    """
    owners = zero_regret_features.get(feature_key)
    if score > threshold and owners is not None and prompt_key not in owners:
        return "strong", "feature_collision"
    tier: Literal["cheap", "strong"] = "cheap" if score > threshold else "strong"
    return tier, "calibrated"


def route(
    request: dict[str, object],
    *,
    epsilon: float,
    config: GatewayConfig,
    artifact: CalibrationArtifact | None,
    predictor: Predictor | None = None,
) -> RoutingDecision:
    if artifact is None:
        return RoutingDecision("strong", epsilon, "calibration_unavailable")
    try:
        predictor = predictor or load_predictor(config)
        artifact.validate_runtime(config, predictor)
        if not in_calibrated_scope(request, config.scope):
            return RoutingDecision("strong", epsilon, "out_of_scope")
        features = prompt_features.extract_features(request)
        score = predictor.score(features)
        if not isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid router score.")
        tier, reason = certification(
            score,
            artifact.threshold(epsilon),
            content_hash(features),
            content_hash(request["messages"]),
            artifact.zero_regret_features,
        )
        return RoutingDecision(tier, epsilon, reason, "in", score, artifact.calibration_id)
    except Exception:
        # Never expose request text/secrets or turn a router failure into cheap traffic.
        return RoutingDecision("strong", epsilon, "routing_unavailable")
