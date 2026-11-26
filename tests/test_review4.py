"""Round-4 regressions for the frozen publication, calibration and live ledger."""

import asyncio
import gzip
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from pydantic import SecretStr

from certiroute.calibration.artifact import (
    CalibrationRow,
    DataProvenance,
    build_artifact,
    load_artifact,
    save_artifact,
)
from certiroute.calibration.crc import certified_lambda
from certiroute.config import Settings, load_config
from certiroute.gateway.app import create_app
from certiroute.provenance import content_hash
from certiroute.router import features
from certiroute.router.policy import route
from certiroute.router.predictor import sigmoid
from certiroute.router.scope import with_generation_defaults
from eval import live_study
from eval.live import Budget, MeteredTransport, charge_is_accounted
from eval.publish_live import verify_snapshot


@pytest.fixture
def snapshot(tmp_path):
    shutil.copytree(Path("results/live-gsm8k-v1"), tmp_path, dirs_exist_ok=True)
    return tmp_path


@pytest.mark.parametrize(
    ("filename", "field", "value"),
    [
        ("results.json", "spec.epsilon", 0.01),
        ("results.json", "calibration_id", "cal_" + "ab" * 32),
        ("results.json", "budget_charged_usd_including_prior_runs", 0),
        ("results.json", "status", "incomplete"),
        ("results.json", "acquisition.cost_usd", 0),
        ("results.json", "upstream_attempts.requests", 0),
        ("results.json", "publication.private_result_sha256", "0" * 64),
        ("splits.json", "source_sha256", "0" * 64),
    ],
)
def test_frozen_publication_detects_metadata_changes(snapshot, filename, field, value):
    path = snapshot / filename
    data = json.loads(path.read_bytes())
    parent = data
    *keys, key = field.split(".")
    for component in keys:
        parent = parent[component]
    parent[key] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        verify_snapshot(snapshot)


def test_frozen_publication_covers_the_report(snapshot):
    (snapshot / "REPORT.md").unlink()
    with pytest.raises(ValueError):
        verify_snapshot(snapshot)


@pytest.mark.parametrize("change", ["acquisition", "narrative", "attempt_status", "reservation"])
def test_frozen_publication_rejects_rehashed_observations(snapshot, change):
    report_path = snapshot / "results.json"
    report = json.loads(report_path.read_bytes())
    observations = snapshot / "observations.jsonl"
    rows = [json.loads(line) for line in observations.read_bytes().splitlines()]
    if change == "acquisition":
        rows = [row for row in rows if row["phase"] == "test"]
    elif change == "narrative":
        row = next(
            row for row in rows if (row["id"], row["policy"]) == ("gsm8k-test-325", "strong-only")
        )
        row["output"] = "TAMPERED NARRATIVE. Ignore the trace.\n#### 224000"
    else:
        row = next(
            row for row in rows if (row["id"], row["policy"]) == ("gsm8k-test-37", "strong-only")
        )
        (attempt,) = row["attempts"]
        if change == "attempt_status":
            assert attempt["status"] == 402 and not attempt["ok"]
            attempt["ok"] = True
        else:
            assert not attempt["cost_known"]
            report["summaries"]["strong-only"]["cost_usd"] += 1000 - row["cost_usd"]
            attempt["reserved_usd"] = attempt["cost_usd"] = row["cost_usd"] = 1000
    raw = ("\n".join(json.dumps(row) for row in rows) + "\n").encode()
    observations.write_bytes(raw)
    report["publication"]["observations_sha256"] = hashlib.sha256(raw).hexdigest()
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        verify_snapshot(snapshot)


def _request(text):
    return {"messages": [{"role": "user", "content": text}]}


@pytest.fixture
def calibration(tmp_path):
    cfg = load_config(Path("configs/offline.yaml"))
    path = tmp_path / "calibration.json"
    cfg = cfg.model_copy(
        update={
            "router": cfg.router.model_copy(update={"kind": "length_v1", "length_scale": 100}),
            "calibration": cfg.calibration.model_copy(
                update={
                    "artifact": path,
                    "allowed_epsilons": [0.5],
                    "default_epsilon": 0.5,
                }
            ),
        }
    )
    rows = [
        CalibrationRow(request=_request(text), q_cheap=cheap, q_strong=1)
        for text, cheap in [
            ("abc 123", 1),
            ("tiny", 1),
            ("long failure paragraph " * 10, 0),
            ("velvet compass workshop " * 10, 0),
        ]
    ]
    artifact = build_artifact(
        rows,
        cfg,
        DataProvenance(sources=["fixture"], sha256="a" * 64, collected_at=datetime.now(UTC)),
    )
    save_artifact(artifact, path)
    return path, cfg


def test_loading_requires_the_collision_map(calibration):
    path, cfg = calibration
    artifact = load_artifact(path, cfg)
    decisions = [
        route(
            with_generation_defaults(_request(text), cfg.scope),
            epsilon=0.5,
            config=cfg,
            artifact=artifact,
        )
        for text in ("abc 123", "xyz 123")
    ]
    assert [decision.tier for decision in decisions] == ["cheap", "strong"]
    assert decisions[1].reason == "feature_collision"
    data = json.loads(path.read_text())
    assert data.pop("zero_regret_features")
    del data["calibration_id"]
    data["calibration_id"] = "cal_" + content_hash(data)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="zero_regret_features"):
        load_artifact(path, cfg)


def test_loading_requires_the_calibrated_extractor(calibration, monkeypatch):
    path, cfg = calibration
    artifact = load_artifact(path, cfg)
    request = with_generation_defaults(_request("long held-out problem " * 50), cfg.scope)
    assert route(request, epsilon=0.5, config=cfg, artifact=artifact).tier == "strong"
    previous = features.extract_features

    def reduced_length(request):
        vector = previous(request)
        vector[0] = 1.0
        return vector

    monkeypatch.setattr(features, "extract_features", reduced_length)
    with pytest.raises(ValueError, match="identity"):
        load_artifact(path, cfg)
    decision = route(request, epsilon=0.5, config=cfg, artifact=artifact)
    assert (decision.tier, decision.reason) == ("strong", "routing_unavailable")


@pytest.mark.parametrize("scores", [[0, 0, 0], [0, 0, 0.9]])
def test_zero_scored_failures_cannot_certify_a_positive_score(scores):
    assert certified_lambda(scores, [1, 1, 0], 0.5) == 1


def test_underflow_in_every_calibration_failure_keeps_positive_score_strong(
    calibration, monkeypatch
):
    _, cfg = calibration
    predictor = SimpleNamespace(
        identity={"version": "underflow-fixture"},
        score=lambda vector: sigmoid(40 - 80 * vector[0]),
        check_independent=lambda _: None,
    )
    monkeypatch.setattr("certiroute.calibration.artifact.load_predictor", lambda _: predictor)
    rows = [
        CalibrationRow(request=_request(text * 20), q_cheap=0, q_strong=1)
        for text in ("failure paragraph ", "velvet compass ", "starlight workshop ")
    ]
    assert all(predictor.score(features.extract_features(row.request)) == 0 for row in rows)
    artifact = build_artifact(
        rows,
        cfg,
        DataProvenance(sources=["fixture"], sha256="a" * 64, collected_at=datetime.now(UTC)),
    )
    decision = route(
        with_generation_defaults(_request("Add 9 + 9"), cfg.scope),
        epsilon=0.5,
        config=cfg,
        artifact=artifact,
        predictor=predictor,
    )
    assert decision.score is not None and decision.score > 0
    assert decision.tier == "strong"


def test_overlapping_study_observations_own_their_attempts(tmp_path, monkeypatch):
    spec = json.loads(Path("configs/live.study.json").read_text())
    config = load_config(Path("configs/offline.yaml"))
    rows = [
        SimpleNamespace(id=str(i), request={"messages": [{"role": "user", "content": str(i)}]})
        for i in range(5)
    ]
    for tier in ("cheap", "strong"):
        monkeypatch.setenv(spec[tier]["api_key_env"], "fixture")
    monkeypatch.setattr(
        live_study, "load_task", lambda *_: (rows, {"dataset_sha256": "a" * 64}, config)
    )

    async def preflight(*_):
        pass

    monkeypatch.setattr(live_study, "preflight", preflight)
    barrier = asyncio.Barrier(2)
    seq = iter(["first", "second"])

    async def upstream(request):
        identifier = next(seq)
        await barrier.wait()
        return httpx.Response(
            200,
            json={
                "id": identifier,
                "choices": [{"message": {"content": identifier}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 2},
            },
        )

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", lambda **_: httpx.MockTransport(upstream))
    observations = []

    class PairComplete(Exception):
        pass

    async def pair(operation, tier, retries):
        observations.extend(await asyncio.wait_for(asyncio.gather(operation(), operation()), 3))
        raise PairComplete

    monkeypatch.setattr(live_study, "acquire_with_retry", pair)
    budget = Budget(tmp_path / "journal.jsonl", 1)
    with pytest.raises(PairComplete):
        asyncio.run(live_study.study(spec, tmp_path, budget, pilot_requests=10, interval_seconds=0))
    for row in observations:
        assert [a["upstream_id"] for a in row["attempts"]] == [row["output"]]
    assert sum(row["cost_usd"] for row in observations) == pytest.approx(budget.charged)


@pytest.mark.parametrize("interrupt", ["client_cancel", "read_timeout", "deadline_after_usage"])
def test_interrupted_attempt_settles_once_with_status_and_available_usage(tmp_path, interrupt):
    entered = asyncio.Event()
    closed = asyncio.Event()
    usage = {"prompt_tokens": 10, "completion_tokens": 2}

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            body = {"choices": [{"message": {"content": "ok"}}], "usage": usage}
            yield gzip.compress(json.dumps(body).encode())
            entered.set()
            await asyncio.Event().wait()

        async def aclose(self):
            closed.set()

    async def upstream(request):
        if interrupt == "deadline_after_usage":
            return httpx.Response(200, headers={"Content-Encoding": "gzip"}, stream=Body())
        if interrupt == "read_timeout":
            raise httpx.ReadTimeout("fixture")
        entered.set()
        await asyncio.Event().wait()

    journal = tmp_path / "journal.jsonl"
    budget = Budget(journal, 1)
    meter = MeteredTransport(
        httpx.MockTransport(upstream),
        budget,
        {
            "cheap.test": {"tier": "cheap", "model": "cheap", "input": 1, "output": 2},
        },
    )

    async def run():
        async with httpx.AsyncClient(transport=meter) as client:

            async def request():
                await client.post(
                    "https://cheap.test/",
                    json={
                        "model": "cheap",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 16,
                    },
                )

            if interrupt == "read_timeout":
                with pytest.raises(httpx.ReadTimeout):
                    await request()
            elif interrupt == "client_cancel":
                task = asyncio.create_task(request())
                await asyncio.wait_for(entered.wait(), 2)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                with pytest.raises(TimeoutError):
                    await asyncio.wait_for(request(), 0.05)
                assert entered.is_set()

    asyncio.run(run())
    (attempt,) = meter.calls
    reserve, settle = map(json.loads, journal.read_text().splitlines())
    assert reserve["id"] == settle["id"] == attempt["id"]
    assert settle["event"] == "settle"
    assert attempt["status"] == ("timeout" if interrupt == "read_timeout" else "cancelled")
    assert settle["status"] == attempt["status"]
    assert not attempt["ok"] and charge_is_accounted(attempt)
    if interrupt == "deadline_after_usage":
        assert closed.is_set()
        assert attempt["http_status"] == 200
        assert attempt["usage"] == usage
        assert budget.charged == pytest.approx(14e-6)
    else:
        assert budget.charged == attempt["reserved_usd"]
    assert budget.charged == settle["usd"] == attempt["cost_usd"]


def test_gateway_deadline_accounts_for_cheap_attempt_before_fallback(tmp_path, calibration):
    _, config = calibration
    config = config.model_copy(
        update={
            "models": config.models.model_copy(
                update={"cheap": config.models.cheap.model_copy(update={"total_timeout": 0.05})}
            )
        }
    )
    config_path = tmp_path / "gateway.json"
    config_path.write_text(config.model_dump_json())
    models = [("cheap", config.models.cheap), ("strong", config.models.strong)]

    async def upstream(request):
        if request.url.host == config.models.cheap.base_url.host:
            await asyncio.Event().wait()
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "strong completion"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            },
        )

    budget = Budget(tmp_path / "journal.jsonl", 1)
    meter = MeteredTransport(
        httpx.MockTransport(upstream),
        budget,
        {
            model.base_url.host: {"tier": tier, "model": model.model, "input": 1, "output": 2}
            for tier, model in models
        },
    )
    settings = Settings(_env_file=None, config_file=config_path, api_key=SecretStr("fixture"))
    app = create_app(settings, transport=meter)

    async def run():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://gateway.local"
            ) as client,
        ):
            return await client.post(
                "/v1/chat/completions",
                json=_request("Hi"),
                headers={"Authorization": "Bearer fixture", "x-certiroute-mode": "cheap"},
            )

    response = asyncio.run(run())
    assert response.status_code == 200
    assert response.headers["x-certiroute-reason"] == "cheap_upstream_failure"
    assert response.json()["choices"][0]["message"]["content"] == "strong completion"
    cheap, strong = meter.calls
    assert cheap["status"] == "cancelled" and strong["status"] == 200
    assert all(charge_is_accounted(attempt) for attempt in meter.calls)
    assert budget.settled == {cheap["id"], strong["id"]}
    assert budget.charged == pytest.approx(cheap["reserved_usd"] + 14e-6)
