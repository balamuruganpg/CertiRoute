"""Content-addressed router-score reference for the online score-shift monitor.

The reference is a frozen sample of router scores on in-scope source prompts. It
stores scores only, never prompt text or prompt hashes. It is bound to one
calibration artifact and to the live router identity, so activating a new
calibration requires a new reference (and therefore starts a new horizon).
"""

from datetime import UTC, datetime
from math import isfinite
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, Field, model_validator

from certiroute import strict_json
from certiroute.calibration.artifact import CalibrationArtifact, DataProvenance, router_identity
from certiroute.config import (
    ConfigModel,
    ExactInteger,
    GatewayConfig,
    IntegerNotBool,
    NumberNotBool,
)
from certiroute.provenance import content_hash, overlaps, prompt_signature
from certiroute.router import features as prompt_features
from certiroute.router.predictor import Predictor, load_predictor
from certiroute.router.scope import in_calibrated_scope, with_generation_defaults


class ScoreReference(ConfigModel):
    # Strict numbers: the digest covers validated values, so a coerced `true` or a
    # quoted score would load from different bytes under the same id.
    schema_version: Annotated[Literal[1], ExactInteger] = 1
    reference_id: str
    kind: Literal["router_score_reference_v1"] = "router_score_reference_v1"
    calibration_id: str = Field(min_length=1)
    router: dict[str, str]
    n: IntegerNotBool = Field(gt=0)
    scores: list[NumberNotBool] = Field(min_length=1)
    data: DataProvenance
    created_at: AwareDatetime

    def digest(self) -> str:
        return "ref_" + content_hash(self.model_dump(mode="json", exclude={"reference_id"}))

    @model_validator(mode="after")
    def validate_reference(self) -> Self:
        if len(self.scores) != self.n:
            raise ValueError("Reference size does not match its scores.")
        if any(not isfinite(score) or not 0 <= score <= 1 for score in self.scores):
            raise ValueError("Reference scores must be finite and in [0,1].")
        if self.reference_id != self.digest():
            raise ValueError("Reference content hash mismatch.")
        return self

    def validate_runtime(
        self,
        config: GatewayConfig,
        artifact: CalibrationArtifact,
        predictor: Predictor | None = None,
    ) -> None:
        if self.created_at > datetime.now(UTC):
            raise ValueError("Reference is future-dated.")
        if self.calibration_id != artifact.calibration_id:
            raise ValueError("Reference belongs to another calibration artifact.")
        if self.router != router_identity(config, predictor):
            raise ValueError("Reference scores came from another router.")


def build_reference(
    requests: list[dict[str, object]],
    config: GatewayConfig,
    artifact: CalibrationArtifact,
    provenance: DataProvenance,
    predictor: Predictor | None = None,
) -> ScoreReference:
    """Score in-scope source prompts with the live router; no provider calls.

    Prompts must be outside the router's training data (scores on training
    prompts are optimistically fitted) and pairwise distinct, using the same
    exact and near-duplicate rules as calibration.
    """
    if not requests:
        raise ValueError("A nonempty reference sample is required.")
    predictor = predictor or load_predictor(config)
    artifact.validate_runtime(config, predictor)
    scores: list[float] = []
    seen: set[str] = set()
    signatures: list[frozenset[str]] = []
    for raw in requests:
        request = with_generation_defaults(raw, config.scope)
        if not in_calibrated_scope(request, config.scope):
            raise ValueError("Reference request is outside the configured scope.")
        predictor.check_independent(request)
        prompt_hash = content_hash(request["messages"])
        signature = prompt_signature(request, config.router.signature_prefix)
        if prompt_hash in seen or any(overlaps(signature, old) for old in signatures):
            raise ValueError("Duplicate reference prompt; deduplicate before building.")
        seen.add(prompt_hash)
        signatures.append(signature)
        score = predictor.score(prompt_features.extract_features(request))
        if not isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid router score.")
        scores.append(score)
    fields: dict[str, object] = {
        "schema_version": 1,
        "kind": "router_score_reference_v1",
        "calibration_id": artifact.calibration_id,
        "router": router_identity(config, predictor),
        "n": len(scores),
        "scores": scores,
        "data": provenance.model_dump(mode="json"),
        "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    }
    fields["reference_id"] = "ref_" + content_hash(fields)
    return ScoreReference.model_validate(fields)


def load_reference(
    path: Path,
    config: GatewayConfig,
    artifact: CalibrationArtifact,
    predictor: Predictor | None = None,
) -> ScoreReference:
    # strict_json: a repeated key (a second "scores") fails instead of last-wins.
    reference = ScoreReference.model_validate(strict_json.loads(path.read_bytes()))
    reference.validate_runtime(config, artifact, predictor)
    return reference


def save_reference(reference: ScoreReference, path: Path) -> None:
    """Write a new reference only; existing references are immutable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as target:
        target.write(reference.model_dump_json(indent=2) + "\n")
