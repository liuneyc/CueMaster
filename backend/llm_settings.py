"""Local administration and persistence for the AI coach model."""

import ipaddress
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator

from .coach import CoachModel, ModelUnavailable


SETTINGS_PATH = Path(__file__).resolve().parents[1] / ".cache" / "llm" / "settings.json"
COMPLETIONS_PATH = "/chat/completions"
_lock = Lock()
_environment_revision = uuid4().hex
logger = logging.getLogger(__name__)


def normalize_base_url(value: str) -> str:
    value = value.strip()
    if any(character.isspace() or ord(character) < 32 for character in value) or "\\" in value:
        raise ValueError("Invalid URL")
    parsed = urlsplit(value)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.port == 0
    ):
        raise ValueError("Invalid API base URL")

    host = parsed.hostname
    host = f"[{host}]" if ":" in host else host.encode("idna").decode("ascii")
    default_port = 80 if parsed.scheme == "http" else 443
    authority = f"{host}:{parsed.port}" if parsed.port and parsed.port != default_port else host
    path = parsed.path.rstrip("/")
    while path.endswith(COMPLETIONS_PATH):
        path = path.removesuffix(COMPLETIONS_PATH).rstrip("/")
    return urlunsplit((parsed.scheme, authority, path, "", ""))


class SettingsInput(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    baseUrl: str = Field(min_length=1, max_length=2048)
    model: str = Field(min_length=1, max_length=256)
    apiKey: SecretStr | None = Field(default=None, max_length=4096)

    @field_validator("baseUrl")
    @classmethod
    def base_url(cls, value: str) -> str:
        return normalize_base_url(value)

    @field_validator("model")
    @classmethod
    def model_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Missing model name")
        return value

    @field_validator("apiKey")
    @classmethod
    def clean_key(cls, value: SecretStr | None) -> SecretStr | None:
        key = value.get_secret_value().strip() if value else ""
        if key and (not key.isascii() or any(ord(char) < 33 or ord(char) == 127 for char in key)):
            raise ValueError("Invalid API key")
        return SecretStr(key) if key else None


class StoredSettings(SettingsInput):
    useEnvironmentKey: bool = False
    revision: str


def environment_settings() -> SettingsInput | None:
    try:
        return SettingsInput(
            baseUrl=os.getenv("CUEMASTER_LLM_BASE_URL", ""),
            model=os.getenv("CUEMASTER_LLM_MODEL", ""),
            apiKey=os.getenv("CUEMASTER_LLM_API_KEY", ""),
        )
    except ValidationError:
        return None


def read_saved() -> StoredSettings | None:
    try:
        return StoredSettings.model_validate_json(SETTINGS_PATH.read_bytes())
    except FileNotFoundError:
        return None
    except (OSError, ValidationError):
        logger.warning("Unable to read the local model settings file")
        return None


def model_for(saved: StoredSettings | None, environment: SettingsInput | None) -> CoachModel | None:
    settings = saved or environment
    if settings is None:
        return None
    key = settings.apiKey
    if saved and saved.useEnvironmentKey and environment and saved.baseUrl == environment.baseUrl:
        key = environment.apiKey
    return CoachModel(
        settings.baseUrl + COMPLETIONS_PATH,
        settings.model,
        key.get_secret_value() if key else "",
        saved.revision if saved else _environment_revision,
    )


def configured_model() -> CoachModel | None:
    with _lock:
        return model_for(read_saved(), environment_settings())


def browser_state(saved: StoredSettings | None, environment: SettingsInput | None) -> dict:
    effective = model_for(saved, environment)
    settings = saved or environment
    return {
        "source": "web" if saved else "environment" if environment else "none",
        "baseUrl": settings.baseUrl if settings else "",
        "model": settings.model if settings else "",
        "hasApiKey": bool(effective and effective.api_key),
        "aiCoachEnabled": effective is not None,
        "aiCoachRevision": effective.revision if effective else None,
    }


def settings_for_draft(
    draft: SettingsInput, saved: StoredSettings | None, environment: SettingsInput | None
) -> StoredSettings:
    key = draft.apiKey
    use_environment_key = False
    current = saved or environment
    if key is None and current and draft.baseUrl == current.baseUrl:
        if saved:
            key = saved.apiKey
            use_environment_key = saved.useEnvironmentKey
        else:
            use_environment_key = bool(current.apiKey)
    return StoredSettings(
        baseUrl=draft.baseUrl,
        model=draft.model,
        apiKey=key,
        useEnvironmentKey=use_environment_key,
        revision=uuid4().hex,
    )


def write_saved(settings: StoredSettings):
    directory = SETTINGS_PATH.parent
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    staged_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as staged:
            staged_path = Path(staged.name)
            payload = settings.model_dump(exclude={"apiKey"})
            payload["apiKey"] = settings.apiKey.get_secret_value() if settings.apiKey else None
            json.dump(payload, staged, ensure_ascii=False)
            staged.flush()
            os.fsync(staged.fileno())
        os.replace(staged_path, SETTINGS_PATH)
    finally:
        if staged_path is not None:
            staged_path.unlink(missing_ok=True)


def loopback(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    mapped = ip.ipv4_mapped if isinstance(ip, ipaddress.IPv6Address) else None
    return ip.is_loopback or bool(mapped and mapped.is_loopback)


def local_settings_allowed(request: Request) -> bool:
    if not request.client or not loopback(request.client.host):
        return False
    if any(name in request.headers for name in (
        "forwarded", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto",
    )):
        return False

    authority = request.headers.get("host", "")
    if not authority or any(char.isspace() for char in authority):
        return False
    try:
        parsed = urlsplit("//" + authority)
        if (
            not parsed.hostname or parsed.username is not None or parsed.path
            or parsed.query or parsed.fragment or parsed.port == 0
        ):
            return False
    except ValueError:
        return False
    return parsed.hostname == "localhost" or loopback(parsed.hostname)


def require_local_settings(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    if not local_settings_allowed(request):
        raise HTTPException(403, "请在演示机上用本机地址打开模型设置。")
    if request.method != "GET" and request.headers.get("origin") != (
        f"{request.url.scheme}://{request.headers['host']}"
    ):
        raise HTTPException(403, "请从 CueMaster 的设置页面提交。")


router = APIRouter(prefix="/api/settings/llm", dependencies=[Depends(require_local_settings)])


@router.get("")
def get_settings():
    with _lock:
        return browser_state(read_saved(), environment_settings())


@router.put("")
def update_settings(draft: SettingsInput):
    with _lock:
        environment = environment_settings()
        settings = settings_for_draft(draft, read_saved(), environment)
        try:
            write_saved(settings)
        except OSError:
            raise HTTPException(503, "无法保存模型配置，请检查本机缓存目录权限。") from None
        return browser_state(settings, environment)


@router.delete("")
def delete_settings():
    global _environment_revision
    with _lock:
        try:
            SETTINGS_PATH.unlink(missing_ok=True)
        except OSError:
            raise HTTPException(503, "无法清除模型配置，请检查本机缓存目录权限。") from None
        _environment_revision = uuid4().hex
        return browser_state(None, environment_settings())


TEST_MESSAGES = {
    "auth": "鉴权失败，请检查 API 密钥和模型权限。",
    "timeout": "连接超时，请检查服务状态后重试。",
    "truncated": "模型回复提前结束，请重试或选择其他模型。",
    "unreachable": "无法连接模型服务，请检查 API 地址和网络。",
    "invalid_response": "响应格式不符合要求，请确认此模型支持 Chat Completions 和 JSON 文本。",
    "limited": "模型服务限流或额度不足，请稍后重试。",
    "upstream": "模型服务拒绝了请求，请检查 API 地址和模型名称。",
}


@router.post("/test")
def test_connection(draft: SettingsInput):
    with _lock:
        environment = environment_settings()
        settings = settings_for_draft(draft, read_saved(), environment)
        client = model_for(settings, environment)
    started = monotonic()
    try:
        result = client.complete(
            '这是接口连通性测试。仅返回 JSON 对象 {"ok":true}。',
            {"test": "connection"},
            256,
            timeout=10,
        )
        if result.get("ok") is not True:
            raise ModelUnavailable("invalid_response")
    except ModelUnavailable as error:
        return {"status": error.reason, "message": TEST_MESSAGES.get(error.reason, TEST_MESSAGES["upstream"])}
    return {
        "status": "ok",
        "message": "连接成功，模型已返回有效响应。",
        "elapsedMs": round((monotonic() - started) * 1000),
    }
