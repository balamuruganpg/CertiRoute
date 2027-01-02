"""Minimal calibrated gateway with pooled provider forwarding and strong fallback."""

import json
import logging
import os
import re
import secrets
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import replace
from typing import Annotated
from uuid import uuid4

import httpx
from dotenv import dotenv_values
from fastapi import Depends, FastAPI, Header
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.background import BackgroundTask

from certiroute.calibration.artifact import CalibrationArtifact, load_artifact
from certiroute.config import INSECURE_LOCAL_API_KEY, Settings, load_config
from certiroute.gateway.schemas import ChatRequest, StrictJSONRoute
from certiroute.monitor.online import ScoreMonitor
from certiroute.monitor.reference import load_reference
from certiroute.providers.base import ProviderError, ProviderStream
from certiroute.providers.openai_compat import OpenAICompatProvider
from certiroute.router.policy import RoutingDecision, route
from certiroute.router.predictor import Predictor, load_predictor
from certiroute.router.scope import with_generation_defaults

bearer = HTTPBearer(auto_error=False)
logger = logging.getLogger(__name__)
# Score-monitor holds. While one is active, in-scope auto traffic stays strong even
# if strong fails and the client allows a downgrade.
_MONITOR_HOLD_REASONS = frozenset(
    {"drift_alert", "monitor_horizon_exhausted", "monitor_unavailable"}
)
# httpx 0.28 parses NO_PROXY as a URL and rejects the bracketed IPv6 form real
# environments use. Unbracketed addresses, including ::1, are accepted.
_BRACKETED_IPV6 = re.compile(r"^\[([^\[\]]+)\](?::\d+)?(?:/\d+)?$")


def _normalize_no_proxy(value: str) -> str:
    entries = []
    for raw in value.split(","):
        entry = raw.strip()
        match = _BRACKETED_IPV6.fullmatch(entry)
        entries.append(match.group(1) if match else entry)
    return ",".join(entries)


@contextmanager
def _httpx_safe_proxy_env() -> Iterator[None]:
    saved: dict[str, str] = {}
    for key, value in list(os.environ.items()):
        if key.lower() != "no_proxy":
            continue
        normalized = _normalize_no_proxy(value)
        if normalized != value:
            saved[key] = value
            os.environ[key] = normalized
    try:
        yield
    finally:
        os.environ.update(saved)


def error_response(status: int, message: str, code: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": code, "param": None, "code": code}},
    )


def routing_headers(decision: RoutingDecision, request_id: str) -> dict[str, str]:
    return {
        "x-certiroute-request-id": request_id,
        "x-certiroute-tier": decision.tier,
        "x-certiroute-score": str(decision.score) if decision.score is not None else "unavailable",
        "x-certiroute-epsilon": str(decision.epsilon),
        "x-certiroute-calibration-id": decision.calibration_id or "none",
        "x-certiroute-degraded": str(decision.degraded).lower(),
        "x-certiroute-scope": decision.scope,
        "x-certiroute-reason": decision.reason,
    }


def create_app(
    settings: Settings | None = None, *, transport: httpx.AsyncBaseTransport | None = None
) -> FastAPI:
    settings = settings if settings is not None else Settings()
    config = load_config(settings.config_file)
    api_key = settings.resolved_api_key()
    if settings.api_key is None and settings.allow_insecure_local_key:
        logger.warning(
            "INSECURE LOCAL KEY: CERTIROUTE_ALLOW_INSECURE_LOCAL_KEY is set and "
            "CERTIROUTE_API_KEY is unset. This process accepts the published bearer %r. "
            "Do not expose it beyond a trusted local machine.",
            INSECURE_LOCAL_API_KEY,
        )
    elif api_key is None:
        logger.error(
            "CERTIROUTE_API_KEY is not configured. Authenticated routes are disabled and "
            "reject every bearer, including the published local key. Set CERTIROUTE_API_KEY, "
            "or set CERTIROUTE_ALLOW_INSECURE_LOCAL_KEY=1 only for a trusted local process."
        )
    admin_key = settings.admin_api_key
    artifact: CalibrationArtifact | None = None
    predictor: Predictor | None = None
    monitor: ScoreMonitor | None = None
    providers: dict[str, OpenAICompatProvider] = {}

    def start_monitor() -> ScoreMonitor | None:
        if config.monitor is None:
            return None
        try:
            if artifact is None:
                raise ValueError("No artifact")
            reference = load_reference(config.monitor.reference, config, artifact, predictor)
            return ScoreMonitor(
                reference.scores,
                window_size=config.monitor.window_size,
                horizon_windows=config.monitor.horizon_windows,
                alpha=config.monitor.alpha,
                reference_id=reference.reference_id,
                calibration_id=artifact.calibration_id,
            )
        except (OSError, ValueError):
            # A declared monitor that cannot run must not leave cheap routing unwatched.
            logger.warning("Score monitor reference unavailable or invalid; serving strong-only.")
            return None

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        nonlocal artifact, predictor, monitor
        try:
            predictor = load_predictor(config)
            artifact = load_artifact(config.calibration.artifact, config, predictor)
        except (OSError, ValueError):
            # Do not log validation inputs (they may contain sensitive metadata).
            logger.warning("Calibration unavailable or invalid; serving strong-only.")
            artifact = None
        monitor = start_monitor()
        env_values = dotenv_values(".env")
        with _httpx_safe_proxy_env():
            client = httpx.AsyncClient(transport=transport, follow_redirects=False)
        async with client:
            for tier in ("cheap", "strong"):
                provider_config = getattr(config.models, tier)
                key = os.environ.get(
                    provider_config.api_key_env, env_values.get(provider_config.api_key_env)
                )
                providers[tier] = OpenAICompatProvider(provider_config, client, key)
            yield
        providers.clear()

    application = FastAPI(title="CertiRoute", version="0.0.2", lifespan=lifespan)
    application.router.route_class = StrictJSONRoute

    def authenticated(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> bool:
        if api_key is None or credentials is None:
            return False
        return secrets.compare_digest(
            credentials.credentials.encode(), api_key.get_secret_value().encode()
        )

    def unauthorized() -> JSONResponse:
        if api_key is None:
            response = error_response(
                401,
                "Gateway API key is not configured. Set CERTIROUTE_API_KEY. "
                "Authenticated routes are disabled.",
                "api_key_not_configured",
            )
        else:
            response = error_response(
                401, "A valid gateway bearer key is required.", "invalid_api_key"
            )
        response.headers["WWW-Authenticate"] = "Bearer"
        return response

    def admin_authenticated(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> bool:
        if admin_key is None or credentials is None:
            return False
        return secrets.compare_digest(
            credentials.credentials.encode(), admin_key.get_secret_value().encode()
        )

    def admin_unauthorized() -> JSONResponse:
        if admin_key is None:
            response = error_response(
                401,
                "Admin API key is not configured. Set CERTIROUTE_ADMIN_API_KEY. "
                "Admin routes are disabled.",
                "admin_key_not_configured",
            )
        else:
            response = error_response(
                401, "A valid admin bearer key is required.", "invalid_admin_key"
            )
        response.headers["WWW-Authenticate"] = "Bearer"
        return response

    def monitored(decision: RoutingDecision) -> RoutingDecision:
        """Record a calibrated score, then hold cheap routing while the monitor blocks it."""
        if config.monitor is None or decision.scope != "in" or decision.score is None:
            return decision
        if monitor is None:
            return replace(decision, tier="strong", reason="monitor_unavailable")
        was_observing = monitor.blocking_reason is None
        monitor.observe(decision.score)
        reason = monitor.blocking_reason
        if reason is None:
            return decision
        if was_observing:
            # Scores and statistics only; never prompt text.
            logger.warning(
                "Score monitor %s after window %d of horizon %d (calibration %s); "
                "serving strong-only.",
                reason,
                monitor.windows_completed,
                monitor.horizon,
                monitor.calibration_id,
            )
        return replace(decision, tier="strong", reason=reason)

    def monitor_status() -> dict[str, object]:
        if monitor is None:
            return {"state": "unavailable", "blocking_reason": "monitor_unavailable"}
        return monitor.status()

    @application.get("/healthz")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/readyz")
    async def ready() -> JSONResponse:
        try:
            if artifact is None:
                raise ValueError("No artifact")
            artifact.validate_runtime(config, predictor)
        except ValueError:
            return JSONResponse(
                status_code=503,
                content={"ready": False, "reason": "No valid calibration; serving strong-only."},
            )
        if config.monitor is None:
            return JSONResponse(content={"ready": True, "calibration_id": artifact.calibration_id})
        reason = "monitor_unavailable" if monitor is None else monitor.blocking_reason
        if reason is not None:
            messages = {
                "monitor_unavailable": "Score monitor unavailable; serving strong-only.",
                "drift_alert": "Score-shift alert; serving strong-only.",
                "monitor_horizon_exhausted": "Monitoring horizon exhausted; serving strong-only.",
            }
            return JSONResponse(
                status_code=503,
                content={"ready": False, "reason": messages[reason], "monitor": reason},
            )
        return JSONResponse(
            content={
                "ready": True,
                "calibration_id": artifact.calibration_id,
                "monitor": "observing",
            }
        )

    @application.get("/admin/monitor")
    async def admin_monitor(
        authorized: Annotated[bool, Depends(admin_authenticated)],
    ) -> JSONResponse:
        if not authorized:
            return admin_unauthorized()
        if config.monitor is None:
            return error_response(404, "No score monitor is configured.", "monitor_not_configured")
        return JSONResponse(content=monitor_status(), headers={"Cache-Control": "no-store"})

    @application.post("/admin/monitor/reset")
    async def admin_monitor_reset(
        authorized: Annotated[bool, Depends(admin_authenticated)],
    ) -> JSONResponse:
        if not authorized:
            return admin_unauthorized()
        if config.monitor is None:
            return error_response(404, "No score monitor is configured.", "monitor_not_configured")
        if monitor is None:
            return error_response(
                409,
                "Score monitor is unavailable; restart with a valid reference.",
                "monitor_unavailable",
            )
        previous = monitor.state
        monitor.reset()
        logger.warning(
            "Score monitor reset by admin from %s; horizon %d begins.", previous, monitor.horizon
        )
        return JSONResponse(content=monitor_status(), headers={"Cache-Control": "no-store"})

    @application.get("/v1/models")
    async def models(authorized: Annotated[bool, Depends(authenticated)]) -> JSONResponse:
        if not authorized:
            return unauthorized()
        return JSONResponse(
            content={
                "object": "list",
                "data": [
                    {
                        "id": f"certiroute/{tier}",
                        "object": "model",
                        "created": 0,
                        "owned_by": "certiroute",
                    }
                    for tier in ("auto", "strong", "cheap")
                ],
            }
        )

    @application.post("/v1/chat/completions", response_model=None)
    async def chat(
        request: ChatRequest,
        authorized: Annotated[bool, Depends(authenticated)],
        epsilon_header: Annotated[str | None, Header(alias="x-certiroute-epsilon")] = None,
        mode: Annotated[str | None, Header(alias="x-certiroute-mode")] = None,
        allow_downgrade: Annotated[str | None, Header(alias="x-certiroute-allow-downgrade")] = None,
    ) -> JSONResponse | StreamingResponse:
        if not authorized:
            return unauthorized()
        try:
            epsilon = (
                config.calibration.default_epsilon
                if epsilon_header is None
                else float(epsilon_header)
            )
        except ValueError:
            return error_response(
                400, "Epsilon must be a number on the allowed grid.", "invalid_epsilon"
            )
        if epsilon not in config.calibration.allowed_epsilons:
            return error_response(400, "Epsilon is not on the allowed grid.", "invalid_epsilon")
        alias = request.model.removeprefix("certiroute/")
        if mode is not None and (
            mode not in ("auto", "cheap", "strong") or (alias != "auto" and mode != alias)
        ):
            return error_response(400, "Invalid or conflicting routing mode.", "invalid_mode")
        if allow_downgrade not in (None, "true", "false"):
            return error_response(
                400, "Downgrade header must be true or false.", "invalid_downgrade"
            )
        selected_mode = mode or alias
        payload = with_generation_defaults(request.model_dump(), config.scope)
        if selected_mode == "cheap":
            decision = RoutingDecision("cheap", epsilon, "explicit_bypass", "bypass", degraded=True)
        elif selected_mode == "strong":
            decision = RoutingDecision("strong", epsilon, "explicit_bypass", "bypass")
        else:
            decision = monitored(
                route(
                    payload, epsilon=epsilon, config=config, artifact=artifact, predictor=predictor
                )
            )
        request_id = str(uuid4())
        try:
            try:
                result = await providers[decision.tier].chat(payload)
            except ProviderError:
                if decision.tier == "cheap":
                    decision = replace(
                        decision, tier="strong", reason="cheap_upstream_failure", degraded=False
                    )
                elif allow_downgrade == "true" and decision.reason not in _MONITOR_HOLD_REASONS:
                    decision = RoutingDecision(
                        "cheap", epsilon, "explicit_downgrade", "bypass", degraded=True
                    )
                else:
                    raise
                result = await providers[decision.tier].chat(payload)
        except ProviderError as exc:
            response = error_response(exc.status_code, str(exc), "upstream_error")
            if exc.status_code == 429 and exc.retry_after is not None:
                response.headers["Retry-After"] = exc.retry_after
            response.headers.update(routing_headers(decision, request_id))
            return response

        headers = routing_headers(decision, request_id)
        if isinstance(result, ProviderStream):
            stream = result

            async def stream_body() -> AsyncIterator[bytes]:
                try:
                    async for chunk in stream.chunks:
                        yield chunk
                except ProviderError as exc:
                    # Once any bytes are committed, never splice in another model.
                    logger.warning("Upstream stream failed for request %s", request_id)
                    error = json.dumps({"error": {"message": str(exc), "type": "upstream_error"}})
                    yield f"\n\nevent: error\ndata: {error}\n\n".encode()
                finally:
                    await stream.close()

            return StreamingResponse(
                stream_body(),
                media_type="text/event-stream",
                headers=headers,
                background=BackgroundTask(stream.close),
            )
        return JSONResponse(content=result, headers=headers)

    return application


app = create_app()
