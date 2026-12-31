"""Regressions for the Round 49 MEDIUMs from the Grok reviews of 29 Dec 2026 (r8#3-#7).

Dashboard: a non-string model identity was HTTP 500, JSON `true` quality served as
1.0, and negative cost or savings above 1 were served as HTTP 200. Gateway: an
upstream 429 dropped `Retry-After`. Live meter: the in-scope `max_tokens: 256.0`
that the gateway forwards was refused. Synthetic data and mock transports only.
"""

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import test_integration as integration
from fastapi.testclient import TestClient

from certiroute.dashboard.app import create_app as create_dashboard
from certiroute.dashboard.data import load_results
from certiroute.gateway.app import create_app
from eval.live import Budget, MeteredTransport

setup = integration.setup
ROOT = Path(__file__).resolve().parents[1] / "results"
MAIN = ROOT / "gsm8k-sensitivity/results.json"
SHIFT = ROOT / "gsm8k-shift/results.json"


def _write(tmp_path: Path, name: str, data: dict[str, Any]) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _assert_503(main: Path, shift: Path) -> None:
    with pytest.raises(ValueError):
        load_results(main, shift)
    with TestClient(create_dashboard(main, shift)) as client:
        assert client.get("/api/results").status_code == 503


@pytest.mark.parametrize("value", [["not", "a", "string"], 1, None, {"a": "b"}])
def test_dashboard_non_string_model_identity_is_503(value: object, tmp_path: Path) -> None:
    main, shift = json.loads(MAIN.read_bytes()), json.loads(SHIFT.read_bytes())
    for study in (main, shift):
        study["dataset_manifest"]["models"]["cheap"] = value
    _assert_503(_write(tmp_path, "main.json", main), _write(tmp_path, "shift.json", shift))


def _mutate(rows: list[dict[str, Any]], field: str, value: object) -> None:
    for row in rows:
        row[field] = value
        row.pop(field + "_exact", None)


@pytest.mark.parametrize("value", [True, False, "0.5", None])
@pytest.mark.parametrize("field", ["mean_quality", "mean_regret", "mean_cost_usd"])
def test_dashboard_baseline_metric_must_be_number(
    field: str, value: object, tmp_path: Path
) -> None:
    main = json.loads(MAIN.read_bytes())
    _mutate([r for r in main["baselines"] if r["policy"] == "cheap-only"], field, value)
    _assert_503(_write(tmp_path, "main.json", main), SHIFT)


@pytest.mark.parametrize("value", [True, "0.5"])
@pytest.mark.parametrize(
    "field", ["mean_quality", "mean_savings_vs_strong", "fraction_exceeding_epsilon"]
)
def test_dashboard_operating_point_metric_must_be_number(
    field: str, value: object, tmp_path: Path
) -> None:
    main = json.loads(MAIN.read_bytes())
    _mutate([r for r in main["summaries"] if r["policy"] == "CRC"], field, value)
    _assert_503(_write(tmp_path, "main.json", main), SHIFT)


def test_dashboard_negative_cost_is_503(tmp_path: Path) -> None:
    main = json.loads(MAIN.read_bytes())
    _mutate([r for r in main["baselines"] if r["policy"] == "cheap-only"], "mean_cost_usd", -1)
    _assert_503(_write(tmp_path, "main.json", main), SHIFT)


def test_dashboard_savings_above_one_is_503(tmp_path: Path) -> None:
    main = json.loads(MAIN.read_bytes())
    _mutate([r for r in main["summaries"] if r["policy"] == "CRC"], "mean_savings_vs_strong", 2.0)
    _assert_503(_write(tmp_path, "main.json", main), SHIFT)


def test_dashboard_negative_savings_still_loads(tmp_path: Path) -> None:
    # Routing costs more than strong-only when the cheap tier is priced higher.
    main = json.loads(MAIN.read_bytes())
    _mutate([r for r in main["summaries"] if r["policy"] == "CRC"], "mean_savings_vs_strong", -0.25)
    data = load_results(_write(tmp_path, "main.json", main), SHIFT)
    assert {p["savings"] for p in data["operating_points"]} == {-0.25}


def test_dashboard_published_results_still_load() -> None:
    data = load_results(MAIN, SHIFT)
    assert data["operating_points"] and data["baselines"]
    assert all(isinstance(v, str) for v in data["provenance"]["models"].values())


def _strong_429(setup: Any, headers: dict[str, str] | list[tuple[str, str]]) -> httpx.Response:
    settings = setup[0]

    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers=headers, text="secret upstream body")

    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream))) as client:
        return client.post(
            "/v1/chat/completions",
            json=integration.payload(),
            headers={**integration.AUTH, "x-certiroute-mode": "strong"},
        )


@pytest.mark.parametrize(("header", "expected"), [("12", "12"), (" 007 ", "7"), ("0", "0")])
def test_passed_through_429_keeps_delta_seconds_retry_after(
    setup: Any, header: str, expected: str
) -> None:
    response = _strong_429(setup, {"Retry-After": header})
    assert response.status_code == 429
    assert response.headers["retry-after"] == expected
    assert response.headers["x-certiroute-reason"] == "explicit_bypass"
    assert "secret" not in response.text


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"},
        {"Retry-After": "1.5"},
        {"Retry-After": "-1"},
        {"Retry-After": "12345678901"},
        [(b"Retry-After", "\N{ARABIC-INDIC DIGIT ONE}\N{ARABIC-INDIC DIGIT TWO}".encode())],
        [("Retry-After", "1"), ("Retry-After", "2")],
    ],
)
def test_429_drops_unusable_retry_after(setup: Any, headers: Any) -> None:
    response = _strong_429(setup, headers)
    assert response.status_code == 429
    assert "retry-after" not in response.headers


def test_non_429_error_never_carries_retry_after(setup: Any) -> None:
    settings = setup[0]

    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, headers={"Retry-After": "5"})

    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream))) as client:
        response = client.post(
            "/v1/chat/completions",
            json=integration.payload(),
            headers={**integration.AUTH, "x-certiroute-mode": "strong"},
        )
    assert response.status_code == 502
    assert "retry-after" not in response.headers


def _meter_post(tmp_path: Path, max_tokens: object) -> tuple[httpx.Response, list[Any]]:
    seen: list[Any] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content)["max_tokens"])
        return httpx.Response(200, json={"usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    meter = MeteredTransport(
        httpx.MockTransport(upstream),
        Budget(tmp_path / "journal.jsonl", 2.5),
        {"cheap.test": {"tier": "cheap", "model": "cheap-v1", "input": 1, "output": 1}},
    )

    async def run() -> httpx.Response:
        async with httpx.AsyncClient(transport=meter) as client:
            return await client.post(
                "https://cheap.test/v1/chat/completions",
                json={
                    "model": "cheap-v1",
                    "messages": [{"role": "user", "content": "Hi"}],
                    "max_tokens": max_tokens,
                },
            )

    return asyncio.run(run()), seen


@pytest.mark.parametrize("value", [256, 256.0, 1.0, 1024.0])
def test_meter_accepts_integral_max_tokens(value: object, tmp_path: Path) -> None:
    response, seen = _meter_post(tmp_path, value)
    assert response.status_code == 200
    assert seen == [value]


@pytest.mark.parametrize("value", [True, 256.5, 0.0, 1025.0, "256", None, 1e300])
def test_meter_rejects_unbounded_or_boolean_max_tokens(value: object, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Bounded max_tokens required"):
        _meter_post(tmp_path, value)
