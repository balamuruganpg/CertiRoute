"""Build a router-score reference for the online monitor; makes no provider calls.

Input is unlabeled: a JSON object with ``sources``, ``collected_at`` and a list of
OpenAI-style ``requests`` drawn from the distribution the calibration artifact
represents. The output stores scores only, bound to that artifact.
"""

import argparse
import hashlib
from pathlib import Path

from pydantic import AwareDatetime, Field

from certiroute import strict_json
from certiroute.calibration.artifact import DataProvenance, load_artifact
from certiroute.config import ConfigModel, load_config
from certiroute.monitor.drift import can_alert, shift_threshold
from certiroute.monitor.reference import build_reference, save_reference
from certiroute.router.predictor import load_predictor


class ReferencePrompts(ConfigModel):
    sources: list[str] = Field(min_length=1)
    collected_at: AwareDatetime
    requests: list[dict[str, object]] = Field(min_length=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/gateway.yaml"))
    parser.add_argument("--input", type=Path, required=True, help="Unlabeled source prompts JSON")
    parser.add_argument("--out", type=Path, required=True, help="New immutable reference path")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        predictor = load_predictor(config)
        artifact = load_artifact(config.calibration.artifact, config, predictor)
        raw = args.input.read_bytes()
        # strict_json: a repeated "requests" array fails instead of last-wins.
        prompts = ReferencePrompts.model_validate(strict_json.loads(raw))
        provenance = DataProvenance(
            sources=prompts.sources,
            sha256=hashlib.sha256(raw).hexdigest(),
            collected_at=prompts.collected_at,
        )
        reference = build_reference(prompts.requests, config, artifact, provenance, predictor)
        save_reference(reference, args.out)
    except (OSError, ValueError) as exc:
        # Validation details can contain prompt text: do not echo them to logs.
        parser.exit(2, f"Reference failed ({type(exc).__name__}); check inputs and output path.\n")
    print(f"Saved {reference.reference_id} (n={reference.n}) for {artifact.calibration_id}")
    if config.monitor is not None:
        window, horizon, alpha = (
            config.monitor.window_size,
            config.monitor.horizon_windows,
            config.monitor.alpha,
        )
        if can_alert(reference.n, window, alpha=alpha, windows=horizon):
            threshold = shift_threshold(reference.n, window, alpha=alpha, windows=horizon)
            print(f"Alert threshold for window {window}, horizon {horizon}: {threshold:.6f}")
        else:
            print("Configured window/horizon can never alert with this reference size.")


if __name__ == "__main__":
    main()
