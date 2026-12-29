"""Environment secrets and validated YAML configuration; no network side effects."""

from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    HttpUrl,
    SecretStr,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

# Published development bearer. It is not a startup default: resolved_api_key()
# returns it only when allow_insecure_local_key is set and api_key is unset.
# Setting api_key to this exact string is rejected.
INSECURE_LOCAL_API_KEY = "certiroute-local"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CERTIROUTE_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    config_file: Path = Path("configs/gateway.yaml")
    api_key: SecretStr | None = Field(default=None, min_length=1)
    admin_api_key: SecretStr | None = None
    allow_insecure_local_key: bool = False

    @field_validator("api_key", mode="before")
    @classmethod
    def blank_api_key_is_unset(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, SecretStr):
            secret = value.get_secret_value()
        elif isinstance(value, str):
            secret = value
        else:
            return value
        if not secret.strip():
            return None
        return value

    @field_validator("api_key")
    @classmethod
    def reject_published_local_key(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and value.get_secret_value() == INSECURE_LOCAL_API_KEY:
            raise ValueError(
                "CERTIROUTE_API_KEY must not be the published local bearer "
                f"{INSECURE_LOCAL_API_KEY!r}. Leave CERTIROUTE_API_KEY unset and set "
                "CERTIROUTE_ALLOW_INSECURE_LOCAL_KEY=1 to accept that bearer on a "
                "trusted local process."
            )
        return value

    @field_validator("allow_insecure_local_key", mode="before")
    @classmethod
    def parse_local_key_opt_in(cls, value: object) -> object:
        if isinstance(value, str):
            return value == "1"
        return value

    @field_validator("admin_api_key", mode="before")
    @classmethod
    def blank_admin_key_is_unset(cls, value: object) -> object:
        secret = value.get_secret_value() if isinstance(value, SecretStr) else value
        if isinstance(secret, str) and not secret.strip():
            return None
        return value

    @model_validator(mode="after")
    def separate_admin_key(self) -> Self:
        # Admin routes can lift a drift containment, so no gateway client bearer
        # (including the published local key) may also be the admin bearer.
        if self.admin_api_key is None:
            return self
        admin = self.admin_api_key.get_secret_value()
        if admin == INSECURE_LOCAL_API_KEY:
            raise ValueError(
                f"CERTIROUTE_ADMIN_API_KEY must not be the published local bearer "
                f"{INSECURE_LOCAL_API_KEY!r}."
            )
        if self.api_key is not None and admin == self.api_key.get_secret_value():
            raise ValueError("CERTIROUTE_ADMIN_API_KEY must differ from CERTIROUTE_API_KEY.")
        return self

    def resolved_api_key(self) -> SecretStr | None:
        """Configured key, or the published local key only after an explicit opt-in."""
        if self.api_key is not None:
            return self.api_key
        if self.allow_insecure_local_key:
            return SecretStr(INSECURE_LOCAL_API_KEY)
        return None


class ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


def _reject_boolean(value: object) -> object:
    # YAML 1.1 reads yes/no/on/off/true as booleans, and pydantic would coerce
    # them to 1 or 0: `default_epsilon: yes` would become the vacuous target 1.0.
    if isinstance(value, bool):
        raise ValueError("A boolean is not a number.")
    return value


NumberNotBool = Annotated[float, BeforeValidator(_reject_boolean)]
IntegerNotBool = Annotated[int, BeforeValidator(_reject_boolean)]


class ProviderConfig(ConfigModel):
    base_url: HttpUrl
    model: str = Field(min_length=1)
    api_key_env: str = Field(min_length=1)
    connect_timeout: float = Field(default=5, gt=0)
    read_timeout: float = Field(default=60, gt=0)
    total_timeout: float = Field(default=120, gt=0)


class ModelsConfig(ConfigModel):
    cheap: ProviderConfig
    strong: ProviderConfig


class CalibrationConfig(ConfigModel):
    artifact: Path
    allowed_epsilons: list[NumberNotBool] = Field(min_length=1)
    default_epsilon: NumberNotBool = Field(gt=0, le=1)

    @model_validator(mode="after")
    def validate_grid(self) -> Self:
        if any(not 0 < epsilon <= 1 for epsilon in self.allowed_epsilons):
            raise ValueError("Allowed epsilons must be finite and in (0, 1].")
        if len(set(self.allowed_epsilons)) != len(self.allowed_epsilons):
            raise ValueError("Allowed epsilons must be unique.")
        if self.default_epsilon not in self.allowed_epsilons:
            raise ValueError("Default epsilon must belong to the allowed grid.")
        return self


class AuditConfig(ConfigModel):
    sample_rate: float = Field(default=0.02, ge=0, le=1)


class SafetyConfig(ConfigModel):
    fail_open_to: Literal["strong"] = "strong"
    log_prompt_text: bool = False


class RouterConfig(ConfigModel):
    kind: Literal["length_v1", "logistic_surface_v1"] = "logistic_surface_v1"
    artifact: Path = Path("artifacts/router.json")
    length_scale: float = Field(default=1000, gt=0)
    signature_prefix: str = ""

    @model_validator(mode="after")
    def bind_signature_rule(self) -> Self:
        if self.signature_prefix and self.kind != "logistic_surface_v1":
            raise ValueError("A signature prefix requires a learned, hash-bound router.")
        return self


class ScopeConfig(ConfigModel):
    max_chars: IntegerNotBool = Field(default=16000, gt=0)
    temperature: Literal[0] = 0
    max_tokens: IntegerNotBool = Field(default=256, gt=0)
    top_p: Literal[1] = 1
    stop: list[str] | None = Field(default=None, min_length=1, max_length=4)

    @model_serializer(mode="wrap")
    def serialize_scope(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        # Keep hashes of existing no-stop artifacts compatible.
        result: dict[str, object] = handler(self)
        if self.stop is None:
            result.pop("stop", None)
        return result


class MetricConfig(ConfigModel):
    name: str = "exact_match"
    version: str = "1"


class MonitorConfig(ConfigModel):
    """Opt-in online score-shift monitor. Window and horizon must be declared."""

    reference: Path
    window_size: int = Field(gt=0, strict=True)
    horizon_windows: int = Field(gt=0, strict=True)
    alpha: float = Field(default=0.05, gt=0, lt=1)


class GatewayConfig(ConfigModel):
    models: ModelsConfig
    calibration: CalibrationConfig
    audit: AuditConfig = Field(default_factory=AuditConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    router: RouterConfig = Field(default_factory=RouterConfig)
    scope: ScopeConfig = Field(default_factory=ScopeConfig)
    quality_metric: MetricConfig = Field(default_factory=MetricConfig)
    monitor: MonitorConfig | None = None

    @model_serializer(mode="wrap")
    def serialize_gateway(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        # Configs saved by earlier studies have no monitor key; keep their dumps unchanged.
        result: dict[str, object] = handler(self)
        if self.monitor is None:
            result.pop("monitor", None)
        return result


def load_config(path: Path) -> GatewayConfig:
    """Reject missing/malformed config rather than silently changing policy."""
    with path.open(encoding="utf-8") as source:
        return GatewayConfig.model_validate(yaml.safe_load(source))
