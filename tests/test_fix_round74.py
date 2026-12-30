"""Regressions for the deferred config and budget MEDIUMs in the Grok reviews of 29 Dec 2026.

YAML 1.1 reads `010` as octal 8, `0x10` as 16, `1_0` as 10 and `1:30` as 90, keeps
the last of two equal keys, and pydantic's lax mode turns a quoted `"0.02"` into a
number. None of these may change the calibrated contract or the fixture prices.
Threads that share one live `Budget` must not pass its cap. Synthetic files only;
no provider is called.
"""

import threading
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from certiroute.config import load_config
from eval.fixtures import read_pricing
from eval.live import Budget

CONFIG = """models:
  cheap: {base_url: "https://cheap.test/v1", model: fixture-cheap-v1, api_key_env: TEST_CHEAP}
  strong: {base_url: "https://strong.test/v1", model: fixture-strong-v1, api_key_env: TEST_STRONG}
calibration:
  artifact: calibration.json
  allowed_epsilons: %s
  default_epsilon: %s
router:
  kind: length_v1
  length_scale: %s
scope:
  max_chars: %s
  max_tokens: %s
%s"""

HONEST = {
    "epsilons": "[0.01, 0.02]",
    "default": "0.02",
    "length_scale": "1000",
    "max_chars": "16000",
    "max_tokens": "256",
    "extra": "",
}


def _config(tmp_path: Path, **fields: str) -> Path:
    values = {**HONEST, **fields}
    path = tmp_path / "gateway.yaml"
    path.write_text(
        CONFIG
        % (
            values["epsilons"],
            values["default"],
            values["length_scale"],
            values["max_chars"],
            values["max_tokens"],
            values["extra"],
        ),
        encoding="utf-8",
    )
    return path


def test_honest_config_still_loads(tmp_path: Path) -> None:
    config = load_config(_config(tmp_path))
    assert config.calibration.allowed_epsilons == [0.01, 0.02]
    assert config.calibration.default_epsilon == 0.02
    assert config.router.length_scale == 1000.0
    assert config.scope.max_chars == 16000 and config.scope.max_tokens == 256


@pytest.mark.parametrize(
    ("epsilons", "default"),
    [
        ('["0.01", "0.02"]', "0.02"),
        ("[0.01, 0.02]", '"0.02"'),
        ('[0.01, "0.02"]', "0.02"),
        ("['0.01', '0.02']", "'0.02'"),
        ("[0.01, !!str 0.02]", "0.02"),
    ],
)
def test_quoted_epsilons_are_rejected(tmp_path: Path, epsilons: str, default: str) -> None:
    """r8#9: a quoted epsilon kept /readyz at 200 and routed "Hi" cheap at 0.02."""
    with pytest.raises(ValidationError):
        load_config(_config(tmp_path, epsilons=epsilons, default=default))


@pytest.mark.parametrize(
    ("field", "value"),
    [("max_chars", '"16000"'), ("max_tokens", '"256"'), ("length_scale", '"1000"')],
)
def test_quoted_scope_and_router_numbers_are_rejected(
    tmp_path: Path, field: str, value: str
) -> None:
    with pytest.raises(ValidationError):
        load_config(_config(tmp_path, **{field: value}))


@pytest.mark.parametrize("field", ["max_chars", "max_tokens"])
def test_float_spelled_scope_integers_are_rejected(tmp_path: Path, field: str) -> None:
    with pytest.raises(ValidationError):
        load_config(_config(tmp_path, **{field: "256.0"}))


NON_DECIMAL = ["010", "0400", "00", "+010", "0x10", "0b10", "1_0", "1:30", "!!int 010"]


@pytest.mark.parametrize("value", NON_DECIMAL)
@pytest.mark.parametrize("field", ["max_chars", "max_tokens", "length_scale"])
def test_non_decimal_integers_are_rejected(tmp_path: Path, field: str, value: str) -> None:
    """r3#3 / r6#11 / review-4: `010` loaded as 8, so the scope bound or score moved."""
    with pytest.raises(ValueError, match="plain decimal"):
        load_config(_config(tmp_path, **{field: value}))


@pytest.mark.parametrize("field", ["window_size", "horizon_windows"])
@pytest.mark.parametrize("value", ["010", "0x10", "1_0"])
def test_non_decimal_monitor_integers_are_rejected(tmp_path: Path, field: str, value: str) -> None:
    """`strict=True` did not help: YAML had already turned `010` into the int 8."""
    sizes = {"window_size": "10", "horizon_windows": "4", field: value}
    extra = (
        "monitor:\n  reference: reference.json\n"
        f"  window_size: {sizes['window_size']}\n"
        f"  horizon_windows: {sizes['horizon_windows']}\n"
    )
    with pytest.raises(ValueError, match="plain decimal"):
        load_config(_config(tmp_path, extra=extra))


@pytest.mark.parametrize(
    ("field", "value"),
    [("epsilons", "[0.0_1, 0.02]"), ("default", "0.0_2"), ("length_scale", "1:30.0")],
)
def test_underscore_and_base60_floats_are_rejected(tmp_path: Path, field: str, value: str) -> None:
    with pytest.raises(ValueError, match="underscores or base 60"):
        load_config(_config(tmp_path, **{field: value}))


@pytest.mark.parametrize(
    ("field", "value", "attribute", "expected"),
    [
        ("max_chars", "10", "max_chars", 10),
        ("max_chars", "+16000", "max_chars", 16000),
        ("length_scale", "0.5", "length_scale", 0.5),
        ("length_scale", "5.0e+2", "length_scale", 500.0),
        ("length_scale", "010.0", "length_scale", 10.0),
    ],
)
def test_plain_decimal_neighbors_still_load(
    tmp_path: Path, field: str, value: str, attribute: str, expected: float
) -> None:
    config = load_config(_config(tmp_path, **{field: value}))
    section = config.router if attribute == "length_scale" else config.scope
    assert getattr(section, attribute) == expected


SECOND_DEFAULT = "  default_epsilon: 0.01\n"


@pytest.mark.parametrize(
    "duplicate",
    [
        # r3#4: the second default_epsilon replaced the first and moved routing.
        CONFIG.replace("  default_epsilon: %s\n", "  default_epsilon: %s\n" + SECOND_DEFAULT),
        CONFIG.replace("router:\n", "router:\n  kind: logistic_surface_v1\n"),
        CONFIG + "router: {kind: length_v1}\n",
        CONFIG.replace("{base_url:", "{model: x, base_url:", 1),
    ],
)
def test_duplicate_yaml_keys_are_rejected(tmp_path: Path, duplicate: str) -> None:
    path = tmp_path / "gateway.yaml"
    text = duplicate % ("[0.01, 0.02]", "0.02", "1000", "16000", "256", "")
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key"):
        load_config(path)


def test_strict_errors_are_yaml_and_value_errors(tmp_path: Path) -> None:
    """CLIs that sanitize `ValueError` (eval.calibrate, eval.monitor_reference) stay exit 2."""
    from certiroute.config import StrictYAMLError

    with pytest.raises(StrictYAMLError) as caught:
        load_config(_config(tmp_path, max_chars="010"))
    assert isinstance(caught.value, ValueError) and isinstance(caught.value, yaml.YAMLError)


def test_shipped_yaml_loads_unchanged() -> None:
    from certiroute.config import load_yaml

    paths = sorted(Path("configs").glob("*.yaml")) + sorted(Path("results").rglob("*.yaml"))
    assert len(paths) >= 8
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert load_yaml(text) == yaml.safe_load(text), path


def test_safe_loader_tags_still_refused() -> None:
    from certiroute.config import load_yaml

    with pytest.raises(yaml.YAMLError):
        load_yaml("!!python/object/apply:os.getcwd []")


PRICING = """as_of: "2026-10-23"
currency: USD
synthetic: true
models:
  fixture-cheap-v1:
    input_per_million: %s
    output_per_million: 0.40
  fixture-strong-v1:
    input_per_million: 1.00
    output_per_million: 4.00
"""


@pytest.mark.parametrize(
    "cheap_input",
    ["010", "0x10", "1_0", "0.10\n    input_per_million: 9.99"],
)
def test_pricing_octal_and_duplicates_are_rejected(tmp_path: Path, cheap_input: str) -> None:
    """r6#9: `input_per_million: 010` priced at 8, and a duplicate rate won."""
    config = load_config(Path("configs/offline.yaml"))
    path = tmp_path / "pricing.yaml"
    path.write_text(PRICING % cheap_input, encoding="utf-8")
    with pytest.raises(ValueError, match="plain decimal|duplicate key"):
        read_pricing(path, config)


def test_honest_pricing_still_loads(tmp_path: Path) -> None:
    config = load_config(Path("configs/offline.yaml"))
    path = tmp_path / "pricing.yaml"
    path.write_text(PRICING % "0.10", encoding="utf-8")
    pricing = read_pricing(path, config)
    assert pricing.models["fixture-cheap-v1"].input_per_million == pytest.approx(0.1)
    shipped = read_pricing(Path("configs/pricing.fixture.yaml"), config)
    assert shipped.models["fixture-strong-v1"].output_per_million == pytest.approx(4.0)


def _race(budget: Budget, threads: int, usd: float) -> tuple[list[str], list[str]]:
    succeeded: list[str] = []
    refused: list[str] = []
    errors: list[BaseException] = []
    barrier = threading.Barrier(threads)

    def work() -> None:
        barrier.wait()
        try:
            ident = budget.reserve(usd, {"tier": "cheap"})
            succeeded.append(ident)
            assert budget.charged <= budget.limit
            budget.settle(ident, usd, {"tier": "cheap"})
        except ValueError as exc:
            refused.append(str(exc))
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    workers = [threading.Thread(target=work) for _ in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert not errors
    return succeeded, refused


@pytest.mark.parametrize("trial", range(3))
def test_threaded_reserves_cannot_pass_the_cap(tmp_path: Path, trial: int) -> None:
    """r8#8: 20 threads reserving $0.20 against $2.50 charged $3.40 (here $4.00)."""
    path = tmp_path / "journal.jsonl"
    budget = Budget(path, 2.5)
    succeeded, refused = _race(budget, 20, 0.2)
    assert len(succeeded) == 12 and len(set(succeeded)) == 12
    assert len(refused) == 8 and all("exhausted" in reason for reason in refused)
    assert budget.charged == pytest.approx(2.4)
    assert Budget(path, 2.5).charged == pytest.approx(2.4)
    assert len(path.read_bytes().splitlines()) == 24


def test_threaded_run_limit_holds(tmp_path: Path) -> None:
    budget = Budget(tmp_path / "journal.jsonl", 2.5, run_limit=1.0)
    succeeded, refused = _race(budget, 12, 0.2)
    assert len(succeeded) == 5 and len(refused) == 7
    assert all("Pilot budget exhausted" in reason for reason in refused)
    assert budget.run_charged == pytest.approx(1.0)
