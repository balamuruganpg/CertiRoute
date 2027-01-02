"""Content-addressed CRC artifacts bound to the serving policy configuration."""

import sys
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    AwareDatetime,
    Field,
    model_validator,
)

from certiroute import strict_json
from certiroute.calibration.crc import certified_lambda
from certiroute.calibration.losses import regret
from certiroute.config import (
    ConfigModel,
    ExactInteger,
    GatewayConfig,
    IntegerNotBool,
    MetricConfig,
    NumberNotBool,
    ScopeConfig,
)
from certiroute.provenance import content_hash as content_hash
from certiroute.provenance import implementation_digest, overlaps, prompt_signature
from certiroute.provenance import model_identity as model_identity
from certiroute.router import features as prompt_features
from certiroute.router.predictor import Predictor, load_predictor
from certiroute.router.scope import in_calibrated_scope, with_generation_defaults


def router_identity(config: GatewayConfig, predictor: Predictor | None = None) -> dict[str, str]:
    """Identity of the scorer, the live extractor, and the collision-map hash."""
    from certiroute.router import policy

    lookup = implementation_digest(policy.content_hash)
    # Map keys are built with this module's content_hash. Serve-time lookup uses
    # policy.content_hash. Those are one implementation, or the artifact is not certifiable.
    if lookup != implementation_digest(content_hash):
        raise ValueError("Collision lookup hash does not match the calibrated hash.")
    return {
        **(predictor or load_predictor(config)).identity,
        "extractor_sha256": prompt_features.extractor_digest(prompt_features.extract_features),
        "lookup_sha256": lookup,
    }


class CalibrationRow(ConfigModel):
    request: dict[str, object]
    # JSON numbers only: `true` or "1.0" is not a recorded quality score.
    q_strong: NumberNotBool = Field(ge=0, le=1)
    q_cheap: NumberNotBool = Field(ge=0, le=1)


class DataProvenance(ConfigModel):
    sources: list[str] = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    collected_at: AwareDatetime


class CalibrationArtifact(ConfigModel):
    # Strict numbers: the digest covers the validated values, so a coerced `true`,
    # "0.5" or 120.0 would load from different bytes under the same id.
    schema_version: Annotated[Literal[2], ExactInteger] = 2
    calibration_id: str
    method: Literal["crc"] = "crc"
    loss: Literal["clipped_regret_v1"] = "clipped_regret_v1"
    B: NumberNotBool = Field(default=1.0, ge=1, le=1)
    n: IntegerNotBool = Field(gt=0)
    lambda_by_epsilon: dict[str, NumberNotBool] = Field(min_length=1)
    # Feature-vector hash -> prompt hashes calibrated at regret 0, and only when
    # every calibrated row with that vector had regret 0. An unseen prompt that
    # collides with one of these vectors is outside what this artifact measured.
    zero_regret_features: dict[str, list[str]]
    router: dict[str, str]
    models: dict[str, str]
    quality_metric: MetricConfig
    scope: ScopeConfig
    data: DataProvenance
    created_at: AwareDatetime
    expires_at: AwareDatetime

    def digest(self) -> str:
        return "cal_" + content_hash(self.model_dump(mode="json", exclude={"calibration_id"}))

    @model_validator(mode="after")
    def validate_artifact(self) -> Self:
        grid = []
        for key, threshold in self.lambda_by_epsilon.items():
            epsilon = float(key)
            if not 0 < epsilon <= 1 or key != str(epsilon) or not 0 <= threshold <= 1:
                raise ValueError("Invalid epsilon key or threshold.")
            # float(B/(n+1)) can equal epsilon while the exact empty-selection
            # term still exceeds it. A selective threshold is then impossible.
            if threshold != 1 and (
                epsilon < 1 / (self.n + 1)
                or Fraction(epsilon) * (self.n + 1) - Fraction(self.B) < 0
            ):
                raise ValueError("Too few calibration points for a nontrivial threshold.")
            grid.append((epsilon, threshold))
        ordered = sorted(grid)
        if any(left[1] < right[1] for left, right in zip(ordered, ordered[1:], strict=False)):
            raise ValueError("Thresholds must not increase as epsilon increases.")
        if self.expires_at <= self.created_at:
            raise ValueError("Expiry must follow creation.")
        if self.calibration_id != self.digest():
            raise ValueError("Calibration content hash mismatch.")
        return self

    def threshold(self, epsilon: float) -> float:
        value = self.lambda_by_epsilon[str(epsilon)]
        # A stored subnormal is the lambda-0 hole. Do not certify cheap against it.
        if 0 < value < sys.float_info.min:
            return 1.0
        return value

    def validate_runtime(self, config: GatewayConfig, predictor: Predictor | None = None) -> None:
        now = datetime.now(UTC)
        if not self.created_at <= now < self.expires_at:
            raise ValueError("Calibration is expired or future-dated.")
        if self.models != model_identity(config) or self.router != router_identity(
            config, predictor
        ):
            raise ValueError("Model or router identity mismatch.")
        if self.quality_metric != config.quality_metric or self.scope != config.scope:
            raise ValueError("Metric or generation/scope settings mismatch.")
        if set(self.lambda_by_epsilon) != {str(e) for e in config.calibration.allowed_epsilons}:
            raise ValueError("Calibrated epsilon grid does not match config.")


def load_artifact(
    path: Path, config: GatewayConfig, predictor: Predictor | None = None
) -> CalibrationArtifact:
    # strict_json: a repeated key (a second "0.02" threshold) fails instead of last-wins.
    artifact = CalibrationArtifact.model_validate(strict_json.loads(path.read_bytes()))
    artifact.validate_runtime(config, predictor)
    return artifact


def build_artifact(
    rows: list[CalibrationRow],
    config: GatewayConfig,
    provenance: DataProvenance,
    *,
    valid_days: int = 7,
) -> CalibrationArtifact:
    """Calibrate a fixed scorer from paired observations, never from test outcomes."""
    if not rows or valid_days <= 0:
        raise ValueError("Nonempty calibration rows and positive validity days are required.")
    predictor = load_predictor(config)
    scores, regrets = [], []
    seen: set[str] = set()
    signatures: list[frozenset[str]] = []
    feature_rows: dict[str, list[tuple[str, float]]] = {}
    for row in rows:
        request = with_generation_defaults(row.request, config.scope)
        if not in_calibrated_scope(request, config.scope):
            raise ValueError("Calibration request is outside the configured scope.")
        predictor.check_independent(request)
        prompt_hash = content_hash(request["messages"])
        signature = prompt_signature(request, config.router.signature_prefix)
        if prompt_hash in seen or any(overlaps(signature, old) for old in signatures):
            raise ValueError("Duplicate calibration prompt; deduplicate before calibration.")
        seen.add(prompt_hash)
        signatures.append(signature)
        features = prompt_features.extract_features(request)
        loss = regret(row.q_strong, row.q_cheap)
        scores.append(predictor.score(features))
        regrets.append(loss)
        feature_rows.setdefault(content_hash(features), []).append((prompt_hash, loss))
    zero_regret_features = {
        key: sorted({prompt for prompt, loss in group})
        for key, group in feature_rows.items()
        if all(loss == 0 for _, loss in group)
    }
    now = datetime.now(UTC)
    if provenance.collected_at > now:
        raise ValueError("Paired outputs cannot be collected after calibration.")
    try:
        expires_at = now + timedelta(days=valid_days)
    except OverflowError:
        raise ValueError("Validity window is out of the representable date range.") from None
    fields: dict[str, object] = {
        "schema_version": 2,
        "method": "crc",
        "loss": "clipped_regret_v1",
        "B": 1.0,
        "n": len(rows),
        "lambda_by_epsilon": {
            str(e): certified_lambda(scores, regrets, e)
            for e in config.calibration.allowed_epsilons
        },
        "zero_regret_features": zero_regret_features,
        "router": router_identity(config, predictor),
        "models": model_identity(config),
        "quality_metric": config.quality_metric.model_dump(mode="json"),
        "scope": config.scope.model_dump(mode="json"),
        "data": provenance.model_dump(mode="json"),
        "created_at": now.isoformat().replace("+00:00", "Z"),
        "expires_at": expires_at.isoformat().replace("+00:00", "Z"),
    }
    fields["calibration_id"] = "cal_" + content_hash(fields)
    return CalibrationArtifact.model_validate(fields)


def save_artifact(artifact: CalibrationArtifact, path: Path) -> None:
    """Write a new artifact only; existing artifacts are immutable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as target:
        target.write(artifact.model_dump_json(indent=2) + "\n")
