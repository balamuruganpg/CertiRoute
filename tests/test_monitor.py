"""Online score-shift monitor: synthetic contract fixtures, not evaluation evidence."""

import hashlib
import json
import random
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from certiroute.calibration.artifact import (
    CalibrationRow,
    DataProvenance,
    build_artifact,
    save_artifact,
)
from certiroute.config import GatewayConfig, Settings, load_config
from certiroute.gateway.app import create_app
from certiroute.monitor.drift import can_alert, score_shift, shift_threshold
from certiroute.monitor.online import ScoreMonitor
from certiroute.monitor.reference import (
    ScoreReference,
    build_reference,
    load_reference,
    save_reference,
)
from certiroute.provenance import content_hash

GATEWAY_KEY = "gateway-" + "test-key"
ADMIN_KEY = "admin-" + "test-key"
AUTH = {"Authorization": f"Bearer {GATEWAY_KEY}"}
ADMIN = {"Authorization": f"Bearer {ADMIN_KEY}"}
WINDOW, HORIZON, ALPHA = 20, 3, 0.05


def payload(text, **kwargs):
    return {"model": "certiroute/auto", "messages": [{"role": "user", "content": text}], **kwargs}


def prompt(index, length):
    # One unique word token: distinct exact and near-duplicate signatures, and a
    # length_v1 score of exactly 1 / (1 + length / 1000).
    head = f"q{index:05d}"
    return head + "z" * (length - len(head))


def source_prompts(start, count, seed):
    rng = random.Random(seed)
    return [prompt(start + i, rng.randint(20, 400)) for i in range(count)]


def shifted_prompts(start, count, seed):
    # Scores 0.53-0.63: still above the 0.5 threshold, so only the monitor stops them.
    rng = random.Random(seed)
    return [prompt(start + i, rng.randint(600, 900)) for i in range(count)]


def completion(model):
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": f"from {model}"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
    }


def upstream(request):
    body = json.loads(request.content)
    return httpx.Response(200, json=completion(body["model"]))


def write_config(tmp_path, *, monitor=True, reference=None):
    fields = {
        "models": {
            "cheap": {
                "base_url": "https://cheap.test/v1",
                "model": "cheap-v1",
                "api_key_env": "TEST_CHEAP_KEY",
            },
            "strong": {
                "base_url": "https://strong.test/v1",
                "model": "strong-v1",
                "api_key_env": "TEST_STRONG_KEY",
            },
        },
        "calibration": {
            "artifact": str(tmp_path / "calibration.json"),
            "allowed_epsilons": [0.01, 0.02],
            "default_epsilon": 0.02,
        },
        "router": {"kind": "length_v1"},
    }
    if monitor:
        fields["monitor"] = {
            "reference": str(reference or tmp_path / "reference.json"),
            "window_size": WINDOW,
            "horizon_windows": HORIZON,
            "alpha": ALPHA,
        }
    path = tmp_path / "gateway.yaml"
    path.write_text(yaml.safe_dump(fields), encoding="utf-8")
    return path


def provenance():
    return DataProvenance(
        sources=["synthetic-test-only"], sha256="a" * 64, collected_at=datetime.now(UTC)
    )


def calibrate(config):
    rows = [
        CalibrationRow(request=payload(f"short-{i}"), q_strong=1, q_cheap=1) for i in range(100)
    ]
    rows += [
        CalibrationRow(request=payload(f"hard-{i:03d}".ljust(1000, "x")), q_strong=1, q_cheap=0)
        for i in range(20)
    ]
    artifact = build_artifact(rows, config, provenance())
    assert artifact.threshold(0.02) == 0.5
    save_artifact(artifact, config.calibration.artifact)
    return artifact


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("TEST_CHEAP_KEY", "cheap-secret")
    monkeypatch.setenv("TEST_STRONG_KEY", "strong-secret")


@pytest.fixture
def monitored(tmp_path, env):
    config_path = write_config(tmp_path)
    config = load_config(config_path)
    artifact = calibrate(config)
    requests = [payload(text) for text in source_prompts(0, 200, seed=1)]
    reference = build_reference(requests, config, artifact, provenance())
    save_reference(reference, config.monitor.reference)
    settings = Settings(
        _env_file=None,
        config_file=config_path,
        api_key=SecretStr(GATEWAY_KEY),
        admin_api_key=SecretStr(ADMIN_KEY),
    )
    return settings, config, artifact, reference


def send(client, text, **kwargs):
    response = client.post("/v1/chat/completions", json=payload(text, **kwargs), headers=AUTH)
    assert response.status_code == 200
    return response.headers["x-certiroute-tier"], response.headers["x-certiroute-reason"]


# -- detector helpers ---------------------------------------------------------


def test_shift_threshold_matches_score_shift_and_rejects_bad_horizons():
    result = score_shift([0.1] * 50 + [0.9] * 50, [0.9] * 100, alpha=0.05, windows=2)
    assert result["statistic"] == 0.5
    assert result["threshold"] == shift_threshold(100, 100, alpha=0.05, windows=2)
    assert result["detected"] is True
    for bad in ({"alpha": 0.0}, {"alpha": 1.0}, {"alpha": float("nan")}, {"windows": 0}):
        with pytest.raises(ValueError):
            shift_threshold(10, 10, **{"alpha": 0.05, "windows": 1, **bad})
    with pytest.raises(ValueError):
        can_alert(0, 10)


def test_can_alert_matches_whether_a_full_separation_alerts():
    # The statistic is at most 1 (complete separation), so threshold >= 1 never alerts.
    for n_ref, window in ((1, 1), (2, 2), (5, 3), (10, 10), (200, 20)):
        separated = score_shift([0.0] * n_ref, [1.0] * window, alpha=0.05, windows=3)
        assert can_alert(n_ref, window, alpha=0.05, windows=3) is separated["detected"]
    assert not can_alert(1, 1, alpha=0.05, windows=3)
    assert can_alert(200, 20, alpha=0.05, windows=3)


# -- monitor state machine ----------------------------------------------------


def make_monitor(reference, window=WINDOW, horizon=HORIZON, alpha=ALPHA):
    return ScoreMonitor(
        reference,
        window_size=window,
        horizon_windows=horizon,
        alpha=alpha,
        reference_id="ref_test",
        calibration_id="cal_test",
    )


def test_monitor_rejects_a_configuration_that_can_never_alert():
    with pytest.raises(ValueError, match="never alert|at least 1"):
        make_monitor([0.5], window=1)
    with pytest.raises(ValueError):
        make_monitor([])
    with pytest.raises(ValueError):
        make_monitor([0.5, float("nan")] * 100)
    with pytest.raises(ValueError):
        make_monitor([0.5, 1.5] * 100)


def test_monitor_alerts_exactly_when_the_window_fills_and_latches():
    rng = random.Random(7)
    monitor = make_monitor([rng.uniform(0.6, 1.0) for _ in range(200)])
    for _ in range(WINDOW - 1):
        monitor.observe(rng.uniform(0.0, 0.3))
    assert monitor.state == "observing" and monitor.blocking_reason is None
    assert monitor.status()["current_window_observations"] == WINDOW - 1
    monitor.observe(0.1)
    assert monitor.state == "alert" and monitor.blocking_reason == "drift_alert"
    status = monitor.status()
    assert status["windows_completed"] == 1 and status["alerts_total"] == 1
    assert status["alert"]["statistic"] == 1.0
    assert status["alert"]["statistic"] > status["alert"]["threshold"] == monitor.threshold
    # Latched: later in-distribution scores neither clear the alert nor fill a window.
    for _ in range(3 * WINDOW):
        monitor.observe(0.9)
    assert monitor.state == "alert" and monitor.status()["current_window_observations"] == 0
    monitor.reset()
    status = monitor.status()
    assert status["state"] == "observing" and status["horizon"] == 2
    assert status["alert"] is None and status["alerts_total"] == 1
    assert status["windows_completed"] == 0 and status["last_window"] is None


def test_monitor_exhausts_its_horizon_without_an_alert():
    rng = random.Random(11)
    reference = [rng.random() for _ in range(400)]
    monitor = make_monitor(reference, window=50, horizon=2)
    for window in range(2):
        for _ in range(50):
            monitor.observe(rng.random())
        assert monitor.last_window["detected"] is False
        assert monitor.windows_completed == window + 1
    assert monitor.state == "horizon_exhausted"
    assert monitor.blocking_reason == "monitor_horizon_exhausted"
    monitor.observe(0.5)
    assert monitor.status()["current_window_observations"] == 0


def test_monitor_rejects_invalid_live_scores():
    monitor = make_monitor([i / 199 for i in range(200)])
    for bad in (float("nan"), float("inf"), -0.1, 1.1):
        with pytest.raises(ValueError):
            monitor.observe(bad)
    assert monitor.status()["current_window_observations"] == 0


def test_null_false_alarm_rate_per_horizon_stays_within_alpha():
    # IID scores from the reference distribution: P(any alert in a horizon) <= alpha.
    rng = random.Random(2026)
    alpha, horizons, alarms = 0.2, 300, 0
    for _ in range(horizons):
        monitor = make_monitor([rng.random() for _ in range(200)], 40, 4, alpha)
        while monitor.state == "observing":
            monitor.observe(rng.random())
        alarms += monitor.state == "alert"
    assert alarms / horizons <= alpha


def test_null_false_alarm_rate_stays_within_alpha_with_heavily_tied_scores():
    # Discrete routers (length_v1 on bucketed lengths) produce many tied scores.
    # DKW stays valid for discontinuous distributions, so ties only make it stricter.
    rng = random.Random(2027)
    levels = [0.2, 0.5, 0.8]
    alpha, horizons, alarms = 0.2, 300, 0
    for _ in range(horizons):
        monitor = make_monitor([rng.choice(levels) for _ in range(200)], 40, 4, alpha)
        while monitor.state == "observing":
            monitor.observe(rng.choice(levels))
        alarms += monitor.state == "alert"
    assert alarms / horizons <= alpha


def test_shifted_scores_alert_in_the_first_window_with_high_power():
    # Reference U(0,1), window U(0.5,1): population KS distance 0.5 against a
    # threshold of about 0.389 (n=200, m=40, W=4, alpha=0.05). Simulated power at
    # this shift is about 0.999. A smaller U(0.4,1) shift (distance 0.4) sits just
    # above the threshold and alerts only about 80% of the time.
    assert 0.38 < shift_threshold(200, 40, alpha=0.05, windows=4) < 0.40
    rng = random.Random(99)
    detected = 0
    for _ in range(100):
        monitor = make_monitor([rng.random() for _ in range(200)], 40, 4, 0.05)
        for _ in range(40):
            monitor.observe(rng.uniform(0.5, 1.0))
        detected += monitor.state == "alert"
    assert detected >= 95


# -- reference artifact -------------------------------------------------------


def test_reference_round_trip_is_content_addressed(tmp_path, env):
    config = load_config(write_config(tmp_path))
    artifact = calibrate(config)
    texts = source_prompts(0, 50, seed=3)
    reference = build_reference([payload(t) for t in texts], config, artifact, provenance())
    assert reference.n == 50 and reference.calibration_id == artifact.calibration_id
    assert reference.scores == [1 / (1 + len(t) / 1000) for t in texts]
    assert reference.reference_id == reference.digest()
    save_reference(reference, config.monitor.reference)
    with pytest.raises(FileExistsError):
        save_reference(reference, config.monitor.reference)
    assert load_reference(config.monitor.reference, config, artifact) == reference
    # The file holds scores and provenance only, never prompt text.
    stored = config.monitor.reference.read_text(encoding="utf-8")
    assert "q00000" not in stored and "zzz" not in stored

    tampered = json.loads(stored)
    tampered["scores"][0] = 0.25
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_reference(path, config, artifact)


def test_reference_rejects_wrong_calibration_router_and_future_dates(tmp_path, env):
    config = load_config(write_config(tmp_path))
    artifact = calibrate(config)
    reference = build_reference(
        [payload(t) for t in source_prompts(0, 30, seed=4)], config, artifact, provenance()
    )
    other = artifact.model_copy(update={"calibration_id": "cal_other"})
    with pytest.raises(ValueError, match="another calibration"):
        reference.validate_runtime(config, other)
    rescaled = GatewayConfig.model_validate(
        {
            **config.model_dump(mode="json"),
            "router": {"kind": "length_v1", "length_scale": 500},
        }
    )
    with pytest.raises(ValueError, match="another router"):
        reference.validate_runtime(rescaled, artifact)
    fields = reference.model_dump(mode="json", exclude={"reference_id"})
    # The digest covers the canonical JSON dump, which writes UTC as "Z".
    future_at = datetime.now(UTC) + timedelta(days=1)
    fields["created_at"] = future_at.isoformat().replace("+00:00", "Z")
    fields["reference_id"] = "ref_" + content_hash(fields)
    future = ScoreReference.model_validate(fields)
    with pytest.raises(ValueError, match="future"):
        future.validate_runtime(config, artifact)


def test_reference_rejects_bad_samples(tmp_path, env):
    config = load_config(write_config(tmp_path))
    artifact = calibrate(config)
    with pytest.raises(ValueError, match="nonempty"):
        build_reference([], config, artifact, provenance())
    with pytest.raises(ValueError, match="outside the configured scope"):
        build_reference([payload("q1zzz", temperature=0.7)], config, artifact, provenance())
    with pytest.raises(ValueError, match="Duplicate"):
        build_reference([payload("q1zzz"), payload("q1zzz")], config, artifact, provenance())
    expired = artifact.model_copy(update={"expires_at": datetime.now(UTC) - timedelta(days=1)})
    with pytest.raises(ValueError, match="expired"):
        build_reference([payload("q1zzz")], config, expired, provenance())
    with pytest.raises(ValidationError):
        ScoreReference.model_validate(
            {
                "reference_id": "ref_x",
                "calibration_id": "cal_x",
                "router": {},
                "n": 2,
                "scores": [0.5],
                "data": provenance().model_dump(mode="json"),
                "created_at": datetime.now(UTC).isoformat(),
            }
        )


# -- configuration and settings ----------------------------------------------


def test_config_dump_omits_an_unset_monitor(tmp_path):
    plain = load_config(write_config(tmp_path, monitor=False))
    assert plain.monitor is None and "monitor" not in plain.model_dump(mode="json")
    assert GatewayConfig.model_validate(plain.model_dump(mode="json")) == plain
    watched = load_config(write_config(tmp_path))
    dumped = watched.model_dump(mode="json")
    assert dumped["monitor"]["window_size"] == WINDOW
    assert GatewayConfig.model_validate(dumped) == watched


@pytest.mark.parametrize(
    "override",
    [
        {"window_size": 0},
        {"window_size": True},
        {"window_size": 2.0},
        {"horizon_windows": 0},
        {"alpha": 0},
        {"alpha": 1},
        {"alpha": float("nan")},
        {"unknown": 1},
    ],
)
def test_monitor_config_rejects_invalid_declarations(tmp_path, override):
    fields = load_config(write_config(tmp_path)).model_dump(mode="json")
    fields["monitor"].update(override)
    with pytest.raises(ValidationError):
        GatewayConfig.model_validate(fields)
    del fields["monitor"]["window_size"]
    with pytest.raises(ValidationError):
        GatewayConfig.model_validate(fields)


def test_admin_key_must_differ_from_client_bearers():
    with pytest.raises(ValidationError, match="differ"):
        Settings(_env_file=None, api_key=SecretStr("same-key"), admin_api_key=SecretStr("same-key"))
    with pytest.raises(ValidationError, match="published local"):
        Settings(_env_file=None, admin_api_key=SecretStr("certiroute" + "-local"))
    assert Settings(_env_file=None, admin_api_key=SecretStr("  ")).admin_api_key is None
    assert Settings(_env_file=None, admin_api_key="").admin_api_key is None


# -- gateway integration ------------------------------------------------------


def test_gateway_contains_a_score_shift_and_resumes_after_reset(monitored):
    settings, _, artifact, reference = monitored
    app = create_app(settings, transport=httpx.MockTransport(upstream))
    with TestClient(app) as client:
        ready = client.get("/readyz")
        assert ready.status_code == 200
        assert ready.json() == {
            "ready": True,
            "calibration_id": artifact.calibration_id,
            "monitor": "observing",
        }
        # One in-distribution window: routing unchanged and the window passes.
        for text in source_prompts(1000, WINDOW, seed=2):
            assert send(client, text) == ("cheap", "calibrated")
        status = client.get("/admin/monitor", headers=ADMIN).json()
        assert status["state"] == "observing" and status["windows_completed"] == 1
        assert status["last_window"]["detected"] is False
        assert status["reference_id"] == reference.reference_id

        # Bypass and out-of-scope requests carry no score and are not observed.
        bypass = client.post(
            "/v1/chat/completions",
            json={**payload("q99999zz"), "model": "certiroute/cheap"},
            headers=AUTH,
        )
        assert bypass.headers["x-certiroute-reason"] == "explicit_bypass"
        assert send(client, "q99998zz", temperature=0.7) == ("strong", "out_of_scope")
        assert (
            client.get("/admin/monitor", headers=ADMIN).json()["current_window_observations"] == 0
        )

        # A shifted window: every prompt clears the CRC threshold, yet the request
        # that completes the window and every later one are held on strong.
        shifted = shifted_prompts(2000, WINDOW + 3, seed=5)
        for text in shifted[: WINDOW - 1]:
            assert send(client, text) == ("cheap", "calibrated")
        assert send(client, shifted[WINDOW - 1]) == ("strong", "drift_alert")
        for text in shifted[WINDOW:] + source_prompts(3000, 2, seed=6):
            assert send(client, text) == ("strong", "drift_alert")
        response = client.post("/v1/chat/completions", json=payload(shifted[0]), headers=AUTH)
        assert response.headers["x-certiroute-calibration-id"] == artifact.calibration_id
        assert response.json()["model"] == "strong-v1"

        ready = client.get("/readyz")
        assert ready.status_code == 503
        assert ready.json()["monitor"] == "drift_alert"
        status = client.get("/admin/monitor", headers=ADMIN).json()
        assert status["state"] == "alert" and status["windows_completed"] == 2
        assert status["alert"]["index"] == 2
        assert status["alert"]["statistic"] > status["alert"]["threshold"]

        # Operator reset starts horizon 2; cheap routing resumes for calibrated traffic.
        reset = client.post("/admin/monitor/reset", headers=ADMIN)
        assert reset.status_code == 200
        assert reset.json()["state"] == "observing" and reset.json()["horizon"] == 2
        assert client.get("/readyz").status_code == 200
        assert send(client, source_prompts(4000, 1, seed=7)[0]) == ("cheap", "calibrated")


def stream_upstream(request):
    body = json.loads(request.content)
    if not body.get("stream"):
        return upstream(request)
    frame = json.dumps({"choices": [{"delta": {"content": f"from {body['model']}"}}]})
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=f"data: {frame}\n\ndata: [DONE]\n\n".encode(),
    )


def test_gateway_observes_streaming_requests_and_holds_them_on_strong(monitored):
    settings, *_ = monitored
    app = create_app(settings, transport=httpx.MockTransport(stream_upstream))
    with TestClient(app) as client:
        shifted = shifted_prompts(5000, WINDOW + 1, seed=15)
        for index, text in enumerate(shifted):
            response = client.post(
                "/v1/chat/completions", json=payload(text, stream=True), headers=AUTH
            )
            assert response.status_code == 200
            expected = ("cheap", "calibrated") if index < WINDOW - 1 else ("strong", "drift_alert")
            tier = response.headers["x-certiroute-tier"], response.headers["x-certiroute-reason"]
            assert tier == expected
            assert f"from {tier[0]}-v1" in response.text and "[DONE]" in response.text
        status = client.get("/admin/monitor", headers=ADMIN).json()
        assert status["state"] == "alert" and status["windows_completed"] == 1


def test_gateway_holds_strong_after_the_horizon_is_exhausted(monitored):
    settings, *_ = monitored
    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream))) as client:
        texts = source_prompts(1000, WINDOW * HORIZON + 1, seed=8)
        for text in texts[: WINDOW * HORIZON - 1]:
            assert send(client, text) == ("cheap", "calibrated")
        assert send(client, texts[WINDOW * HORIZON - 1]) == (
            "strong",
            "monitor_horizon_exhausted",
        )
        assert send(client, texts[-1]) == ("strong", "monitor_horizon_exhausted")
        assert client.get("/readyz").json()["monitor"] == "monitor_horizon_exhausted"
        status = client.get("/admin/monitor", headers=ADMIN).json()
        assert status["windows_completed"] == HORIZON and status["alert"] is None


class FailingStrong:
    """Mock upstream whose strong tier can be switched to HTTP 503."""

    def __init__(self):
        self.fail_strong = False
        self.calls = []

    def __call__(self, request):
        model = json.loads(request.content)["model"]
        self.calls.append(model)
        if self.fail_strong and model == "strong-v1":
            return httpx.Response(503)
        return httpx.Response(200, json=completion(model))


DOWNGRADE = {**AUTH, "x-certiroute-allow-downgrade": "true"}


def assert_hold_survives_strong_failure(client, upstream_mock, text, reason):
    upstream_mock.fail_strong = True
    upstream_mock.calls.clear()
    response = client.post("/v1/chat/completions", json=payload(text), headers=DOWNGRADE)
    assert response.status_code == 502
    assert response.headers["x-certiroute-tier"] == "strong"
    assert response.headers["x-certiroute-reason"] == reason
    assert upstream_mock.calls == ["strong-v1"]
    upstream_mock.fail_strong = False


def test_monitor_hold_is_not_undone_by_an_allowed_downgrade(monitored):
    # Grok review 1, finding 3: a strong failure plus x-certiroute-allow-downgrade
    # used to serve cheap while the monitor held auto traffic on strong.
    settings, *_ = monitored
    upstream_mock = FailingStrong()
    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream_mock))) as client:
        # Control: an ordinary strong decision still honors the downgrade.
        upstream_mock.fail_strong = True
        response = client.post(
            "/v1/chat/completions", json=payload("q99997zz", temperature=0.7), headers=DOWNGRADE
        )
        assert response.status_code == 200
        assert response.headers["x-certiroute-tier"] == "cheap"
        assert response.headers["x-certiroute-reason"] == "explicit_downgrade"
        upstream_mock.fail_strong = False

        shifted = shifted_prompts(6000, WINDOW + 1, seed=16)
        for text in shifted[: WINDOW - 1]:
            assert send(client, text) == ("cheap", "calibrated")
        assert send(client, shifted[WINDOW - 1]) == ("strong", "drift_alert")
        assert_hold_survives_strong_failure(client, upstream_mock, shifted[WINDOW], "drift_alert")
        # Explicit strong is a bypass, not a monitor hold: its downgrade still works.
        upstream_mock.fail_strong = True
        bypass = client.post(
            "/v1/chat/completions",
            json={**payload("q99996zz"), "model": "certiroute/strong"},
            headers=DOWNGRADE,
        )
        assert bypass.headers["x-certiroute-reason"] == "explicit_downgrade"


def test_exhausted_horizon_hold_is_not_undone_by_an_allowed_downgrade(monitored):
    settings, *_ = monitored
    upstream_mock = FailingStrong()
    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream_mock))) as client:
        texts = source_prompts(7000, WINDOW * HORIZON + 1, seed=17)
        for text in texts[:-1]:
            send(client, text)
        assert client.get("/readyz").json()["monitor"] == "monitor_horizon_exhausted"
        assert_hold_survives_strong_failure(
            client, upstream_mock, texts[-1], "monitor_horizon_exhausted"
        )


def test_unavailable_monitor_hold_is_not_undone_by_an_allowed_downgrade(tmp_path, env):
    config_path = write_config(tmp_path)
    calibrate(load_config(config_path))
    settings = Settings(
        _env_file=None,
        config_file=config_path,
        api_key=SecretStr(GATEWAY_KEY),
        admin_api_key=SecretStr(ADMIN_KEY),
    )
    upstream_mock = FailingStrong()
    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream_mock))) as client:
        assert client.get("/readyz").json()["monitor"] == "monitor_unavailable"
        assert_hold_survives_strong_failure(
            client, upstream_mock, "q00003zzzz", "monitor_unavailable"
        )


@pytest.mark.parametrize("problem", ["missing", "other_calibration", "tampered", "too_small"])
def test_gateway_serves_strong_when_a_declared_monitor_cannot_run(tmp_path, env, problem):
    config_path = write_config(tmp_path)
    config = load_config(config_path)
    artifact = calibrate(config)
    requests = [payload(t) for t in source_prompts(0, 200, seed=1)]
    if problem == "other_calibration":
        other = artifact.model_copy(update={"calibration_id": "cal_other"})
        reference = build_reference(requests, config, artifact, provenance())
        fields = reference.model_dump(mode="json", exclude={"reference_id"})
        fields["calibration_id"] = other.calibration_id
        fields["reference_id"] = "ref_" + content_hash(fields)
        config.monitor.reference.write_text(json.dumps(fields), encoding="utf-8")
    elif problem == "tampered":
        reference = build_reference(requests, config, artifact, provenance())
        fields = reference.model_dump(mode="json")
        fields["scores"][0] = 0.01
        config.monitor.reference.write_text(json.dumps(fields), encoding="utf-8")
    elif problem == "too_small":
        # One reference score with a 20-request window: the threshold exceeds 1.
        save_reference(
            build_reference(requests[:1], config, artifact, provenance()),
            config.monitor.reference,
        )
    settings = Settings(
        _env_file=None,
        config_file=config_path,
        api_key=SecretStr(GATEWAY_KEY),
        admin_api_key=SecretStr(ADMIN_KEY),
    )
    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream))) as client:
        assert send(client, "q00001zzzz") == ("strong", "monitor_unavailable")
        ready = client.get("/readyz")
        assert ready.status_code == 503 and ready.json()["monitor"] == "monitor_unavailable"
        assert client.get("/admin/monitor", headers=ADMIN).json()["state"] == "unavailable"
        reset = client.post("/admin/monitor/reset", headers=ADMIN)
        assert reset.status_code == 409
        assert reset.json()["error"]["code"] == "monitor_unavailable"
        # Explicit tiers are untouched by the monitor.
        bypass = client.post(
            "/v1/chat/completions",
            json={**payload("q00002zz"), "model": "certiroute/cheap"},
            headers=AUTH,
        )
        assert bypass.headers["x-certiroute-tier"] == "cheap"


def test_admin_routes_fail_closed(monitored):
    settings, *_ = monitored
    no_admin = settings.model_copy(update={"admin_api_key": None})
    with TestClient(create_app(no_admin, transport=httpx.MockTransport(upstream))) as client:
        for method, path in (("get", "/admin/monitor"), ("post", "/admin/monitor/reset")):
            for headers in ({}, AUTH, ADMIN):
                response = getattr(client, method)(path, headers=headers)
                assert response.status_code == 401
                assert response.json()["error"]["code"] == "admin_key_not_configured"
                assert response.headers["WWW-Authenticate"] == "Bearer"
    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream))) as client:
        for method, path in (("get", "/admin/monitor"), ("post", "/admin/monitor/reset")):
            for headers in ({}, AUTH, {"Authorization": "Bearer wrong"}):
                response = getattr(client, method)(path, headers=headers)
                assert response.status_code == 401
                assert response.json()["error"]["code"] == "invalid_admin_key"
        # The admin bearer is not a gateway client bearer.
        chat = client.post("/v1/chat/completions", json=payload("q1zzzz"), headers=ADMIN)
        assert chat.status_code == 401
        assert client.get("/v1/models", headers=ADMIN).status_code == 401


def test_gateway_auth_stays_fail_closed_with_a_monitor(monitored):
    settings, *_ = monitored
    keyless = settings.model_copy(update={"api_key": None, "allow_insecure_local_key": False})
    with TestClient(create_app(keyless, transport=httpx.MockTransport(upstream))) as client:
        for headers in ({}, AUTH, ADMIN, {"Authorization": "Bearer certiroute" + "-local"}):
            response = client.post("/v1/chat/completions", json=payload("q1zzzz"), headers=headers)
            assert response.status_code == 401
            assert response.json()["error"]["code"] == "api_key_not_configured"
        assert client.get("/admin/monitor").status_code == 401


def test_unmonitored_gateway_is_unchanged(tmp_path, env):
    config_path = write_config(tmp_path, monitor=False)
    artifact = calibrate(load_config(config_path))
    settings = Settings(
        _env_file=None,
        config_file=config_path,
        api_key=SecretStr(GATEWAY_KEY),
        admin_api_key=SecretStr(ADMIN_KEY),
    )
    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream))) as client:
        assert client.get("/readyz").json() == {
            "ready": True,
            "calibration_id": artifact.calibration_id,
        }
        for text in shifted_prompts(0, 3 * WINDOW, seed=9):
            assert send(client, text) == ("cheap", "calibrated")
        response = client.get("/admin/monitor", headers=ADMIN)
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "monitor_not_configured"
        assert client.post("/admin/monitor/reset", headers=ADMIN).status_code == 404


# -- reference CLI ------------------------------------------------------------


def write_prompts(path, texts):
    path.write_text(
        json.dumps(
            {
                "sources": ["synthetic-test-only"],
                "collected_at": datetime.now(UTC).isoformat(),
                "requests": [payload(text) for text in texts],
            }
        ),
        encoding="utf-8",
    )


def run_reference_cli(monkeypatch, *args):
    from eval import monitor_reference

    monkeypatch.setattr("sys.argv", ["monitor_reference", *map(str, args)])
    monitor_reference.main()


def test_reference_cli_saves_a_loadable_reference_and_reports_the_threshold(
    tmp_path, env, monkeypatch, capsys
):
    config_path = write_config(tmp_path)
    config = load_config(config_path)
    artifact = calibrate(config)
    texts = source_prompts(0, 200, seed=12)
    prompts_path = tmp_path / "prompts.json"
    write_prompts(prompts_path, texts)
    out = config.monitor.reference
    run_reference_cli(monkeypatch, "--config", config_path, "--input", prompts_path, "--out", out)
    printed = capsys.readouterr().out
    reference = load_reference(out, config, artifact)
    assert reference.n == 200 and reference.calibration_id == artifact.calibration_id
    assert reference.data.sha256 == hashlib.sha256(prompts_path.read_bytes()).hexdigest()
    assert f"Saved {reference.reference_id} (n=200) for {artifact.calibration_id}" in printed
    threshold = shift_threshold(200, WINDOW, alpha=ALPHA, windows=HORIZON)
    assert f"{threshold:.6f}" in printed
    assert "q00000" not in out.read_text(encoding="utf-8")


def test_reference_cli_warns_when_the_window_can_never_alert(tmp_path, env, monkeypatch, capsys):
    config_path = write_config(tmp_path)
    calibrate(load_config(config_path))
    prompts_path = tmp_path / "prompts.json"
    write_prompts(prompts_path, source_prompts(0, 2, seed=13))
    out = tmp_path / "tiny-reference.json"
    run_reference_cli(monkeypatch, "--config", config_path, "--input", prompts_path, "--out", out)
    assert "can never alert" in capsys.readouterr().out
    assert out.exists()


@pytest.mark.parametrize("problem", ["existing_output", "duplicate_prompt", "out_of_scope"])
def test_reference_cli_fails_without_echoing_prompt_text(
    tmp_path, env, monkeypatch, capsys, problem
):
    config_path = write_config(tmp_path)
    calibrate(load_config(config_path))
    secret_prompt = "q77777" + "private" * 10
    texts = [secret_prompt, *source_prompts(0, 10, seed=14)]
    if problem == "duplicate_prompt":
        texts.append(secret_prompt)
    prompts_path = tmp_path / "prompts.json"
    write_prompts(prompts_path, texts)
    if problem == "out_of_scope":
        raw = json.loads(prompts_path.read_text(encoding="utf-8"))
        raw["requests"][0]["temperature"] = 0.7
        prompts_path.write_text(json.dumps(raw), encoding="utf-8")
    out = tmp_path / "reference.json"
    if problem == "existing_output":
        out.write_text("keep", encoding="utf-8")
    with pytest.raises(SystemExit) as exited:
        run_reference_cli(
            monkeypatch, "--config", config_path, "--input", prompts_path, "--out", out
        )
    assert exited.value.code == 2
    captured = capsys.readouterr()
    assert "Reference failed" in captured.err
    assert "private" not in captured.err + captured.out
    if problem == "existing_output":
        assert out.read_text(encoding="utf-8") == "keep"
    else:
        assert not out.exists()


def test_packaged_modules_do_not_import_the_unpackaged_eval_directory(tmp_path):
    # The installed wheel ships src/certiroute only. Import the gateway, monitor and
    # dashboard with the repository root (which holds eval/) off sys.path.
    import certiroute

    src = Path(certiroute.__file__).resolve().parents[1]
    code = (
        "import sys\n"
        "import certiroute.dashboard.data, certiroute.monitor.online\n"
        "import certiroute.monitor.reference, certiroute.calibration.crc\n"
        "assert not any(name == 'eval' or name.startswith('eval.') for name in sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(src)!r})\n" + code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
