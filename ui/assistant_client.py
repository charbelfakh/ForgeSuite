"""Credential resolution, OAuth login, and Anthropic client construction.

Kept separate from the ViewModel so the VM module imports without the optional
``anthropic`` SDK present. Nothing here touches Qt.

Authentication offers two paths — an Anthropic API key or "Login with Claude"
(OAuth). Credentials are resolved in this order::

    stored "Login with Claude" OAuth token  →  stored API key
                                            →  ANTHROPIC_AUTH_TOKEN
                                            →  legacy ant-login profile

"Login with Claude" is a self-contained OAuth 2.0 + PKCE flow (pure stdlib, no
external CLI), so the app stays portable to other PCs:

1. :func:`start_oauth` builds the authorize URL; the View opens it in a browser.
2. Anthropic shows the user a ``code#state`` string after they approve access.
3. :func:`finish_oauth` exchanges that for access/refresh tokens and stores them.

Tokens live in a JSON file under the per-user config dir and are refreshed
transparently by :func:`build_client`. With no credential at all the panel stays
inert (offline) and makes zero network calls.
"""

from __future__ import annotations

import base64
import hashlib
import importlib
import json
import os
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

# Public OAuth client used by the "Login with Claude" flow. This client only
# supports the console copy-paste redirect (not arbitrary localhost), so we use
# the manual paste flow rather than a loopback callback server.
_OAUTH_CLIENT_ID = "9d1c250a-e61b-44d9-88ed-5944d1962f5e"
_OAUTH_AUTHORIZE_URL = "https://claude.ai/oauth/authorize"
_OAUTH_TOKEN_URL = "https://console.anthropic.com/v1/oauth/token"
_OAUTH_REDIRECT_URI = "https://console.anthropic.com/oauth/code/callback"
_OAUTH_SCOPES = "org:create_api_key user:profile user:inference"
# OAuth (Bearer) tokens require this beta header on every Messages API request.
OAUTH_BETA_HEADER = "oauth-2025-04-20"

_TOKEN_HTTP_TIMEOUT_S = 30.0
# Refresh a little early so a request never goes out with a just-expired token.
_REFRESH_SKEW_S = 60.0

# ── providers ──────────────────────────────────────────────────────────────────
# Supported chat providers. "anthropic" additionally supports OAuth login; the
# others are API-key only. Each maps to its SDK module + default/family model.
PROVIDERS = ("anthropic", "openai", "gemini")
PROVIDER_LABELS = {
    "anthropic": "Claude (Anthropic)",
    "openai": "ChatGPT (OpenAI)",
    "gemini": "Gemini (Google)",
}
_PROVIDER_SDK = {"anthropic": "anthropic", "openai": "openai", "gemini": "google.genai"}
_DEFAULT_MODELS = {
    "anthropic": "claude-haiku-4-5-20251001",
    "openai": "gpt-4o",
    "gemini": "gemini-2.0-flash",
}
# Selectable models per provider, as (id, label) pairs. The panel reads these to
# populate its model picker once a credential resolves; the first entry of each
# list should match _DEFAULT_MODELS so the default is offered too.
PROVIDER_MODELS: dict[str, tuple[tuple[str, str], ...]] = {
    "anthropic": (
        ("claude-opus-4-8", "Opus 4.8 (most capable)"),
        ("claude-opus-4-7", "Opus 4.7"),
        ("claude-opus-4-6", "Opus 4.6"),
        ("claude-sonnet-5", "Sonnet 5 (balanced)"),
        ("claude-sonnet-4-6", "Sonnet 4.6"),
        ("claude-haiku-4-5-20251001", "Haiku 4.5 (fastest, default)"),
    ),
    "openai": (
        ("gpt-4o", "GPT-4o"),
        ("gpt-4o-mini", "GPT-4o mini"),
    ),
    "gemini": (
        ("gemini-2.0-flash", "Gemini 2.0 Flash"),
        ("gemini-1.5-pro", "Gemini 1.5 Pro"),
    ),
}


def models_for(provider: str | None = None) -> list[tuple[str, str]]:
    """(id, label) model choices for ``provider`` (default: the selected one)."""
    provider = provider or get_selected_provider()
    return list(PROVIDER_MODELS.get(provider, ()))


def normalize_model(model: str, provider: str | None = None) -> str:
    """The model to use for ``provider`` (default: selected), falling back to the
    provider default when ``model`` belongs to a different family."""
    provider = provider or get_selected_provider()
    return _model_for(provider, model or "")


# Effort levels the reasoning-tuning control offers, as (id, label) pairs. Only
# meaningful for Anthropic today; other providers ignore the value.
EFFORT_LEVELS: tuple[tuple[str, str], ...] = (
    ("low", "Low (fastest)"),
    ("medium", "Medium"),
    ("high", "High (default)"),
    ("xhigh", "Extra high"),
    ("max", "Max (most thorough)"),
)
DEFAULT_EFFORT = "high"


def effort_levels() -> list[tuple[str, str]]:
    """(id, label) effort choices for the reasoning-effort picker."""
    return list(EFFORT_LEVELS)


def normalize_effort(effort: str | None) -> str:
    """A valid effort id, falling back to the default for unknown values."""
    valid = {eid for eid, _ in EFFORT_LEVELS}
    return effort if effort in valid else DEFAULT_EFFORT


# Permission modes the assistant runs under, as (id, label) pairs. They gate the
# two canvas-mutating/running tools (set_pipeline, run_pipeline); read-only tools
# are always allowed. See ui.viewmodels.assistant_vm for the enforcement table.
ASSISTANT_MODES: tuple[tuple[str, str], ...] = (
    ("ask", "Ask questions"),          # confirm every edit and run (default)
    ("accept_edits", "Accept edits"),  # auto-apply edits; still confirm runs
    ("plan", "Plan mode"),             # read-only: propose a plan, no edits/runs
    ("auto", "Auto"),                  # edit and run without asking
    ("bypass", "Bypass permissions"),  # no gating at all
)
DEFAULT_MODE = "ask"


def assistant_modes() -> list[tuple[str, str]]:
    """(id, label) choices for the permission-mode picker."""
    return list(ASSISTANT_MODES)


def normalize_mode(mode: str | None) -> str:
    """A valid mode id, falling back to the default for unknown values."""
    valid = {mid for mid, _ in ASSISTANT_MODES}
    return mode if mode in valid else DEFAULT_MODE
# Model-id prefixes used to tell whether a stored model belongs to a provider, so
# we never send e.g. a Claude id to OpenAI when the user switches providers.
_MODEL_PREFIXES = {
    "anthropic": ("claude",),
    "openai": ("gpt", "o1", "o3", "o4", "chatgpt"),
    "gemini": ("gemini",),
}
# Environment-variable fallbacks per provider (checked after stored keys).
_ENV_API_KEYS = {
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
}


def sdk_available(provider: str | None = None) -> bool:
    """True when the given provider's optional SDK is importable.

    Defaults to the currently selected provider, so the no-arg call still answers
    "can the active provider run?".
    """
    provider = provider or get_selected_provider()
    module = _PROVIDER_SDK.get(provider)
    if not module:
        return False
    try:
        importlib.import_module(module)
    except Exception:  # noqa: BLE001 - any import error means "not available"
        return False
    return True


# ── token storage (per-user config dir, Qt-free) ───────────────────────────────
def _config_dir() -> str:
    appdata = os.environ.get("APPDATA")
    base = appdata or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "ForgeStation")


def _token_path() -> str:
    return os.path.join(_config_dir(), "oauth_tokens.json")


def _api_keys_path() -> str:
    return os.path.join(_config_dir(), "api_keys.json")


def _provider_path() -> str:
    return os.path.join(_config_dir(), "provider.json")


def _read_json(path: str) -> dict:
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def get_selected_provider() -> str:
    """The provider the panel will use; defaults to ``"anthropic"``."""
    provider = _read_json(_provider_path()).get("provider")
    return provider if provider in PROVIDERS else "anthropic"


def set_selected_provider(provider: str) -> None:
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}")
    os.makedirs(_config_dir(), exist_ok=True)
    Path(_provider_path()).write_text(
        json.dumps({"provider": provider}), encoding="utf-8"
    )


def save_api_key(api_key: str, provider: str = "anthropic") -> None:
    """Persist an API key for ``provider`` and make it the selected provider."""
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}")
    keys = _read_json(_api_keys_path())
    keys[provider] = api_key
    os.makedirs(_config_dir(), exist_ok=True)
    path = Path(_api_keys_path())
    path.write_text(json.dumps(keys), encoding="utf-8")
    try:  # best-effort: restrict to the owner on POSIX (no-op on Windows)
        os.chmod(path, 0o600)
    except OSError:
        pass
    set_selected_provider(provider)


def _load_api_key(provider: str) -> str | None:
    key = _read_json(_api_keys_path()).get(provider)
    return key or None


def has_stored_api_key(provider: str) -> bool:
    return bool(_load_api_key(provider))


def _env_api_key(provider: str) -> str | None:
    for name in _ENV_API_KEYS.get(provider, ()):
        value = os.environ.get(name)
        if value:
            return value
    return None


def _resolved_api_key(provider: str) -> str | None:
    return _load_api_key(provider) or _env_api_key(provider)


def _store_tokens(payload: dict) -> dict:
    record = {
        "access_token": payload["access_token"],
        "refresh_token": payload.get("refresh_token"),
        "expires_at": time.time() + float(payload.get("expires_in", 3600)),
    }
    os.makedirs(_config_dir(), exist_ok=True)
    path = Path(_token_path())
    path.write_text(json.dumps(record), encoding="utf-8")
    try:  # best-effort: restrict to the owner on POSIX (no-op on Windows)
        os.chmod(path, 0o600)
    except OSError:
        pass
    return record


def _load_tokens() -> dict | None:
    try:
        return json.loads(Path(_token_path()).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def logout(provider: str | None = None) -> None:
    """Forget the stored credential(s) for ``provider`` (default: the selected one).

    For Anthropic this clears both the OAuth token and any stored API key; for the
    other providers it clears that provider's stored API key.
    """
    provider = provider or get_selected_provider()
    if provider == "anthropic":
        try:
            os.remove(_token_path())
        except OSError:
            pass
    keys = _read_json(_api_keys_path())
    if keys.pop(provider, None) is not None:
        Path(_api_keys_path()).write_text(json.dumps(keys), encoding="utf-8")


def has_stored_oauth() -> bool:
    record = _load_tokens()
    return bool(record and record.get("access_token"))


def _post_json(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            # A default "Python-urllib/x" UA is commonly rejected (403) by the edge;
            # identify ourselves explicitly.
            "User-Agent": "ForgeStation-Assistant/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=_TOKEN_HTTP_TIMEOUT_S) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # Surface the endpoint's own error body — the bare HTTPError ("403: Forbidden")
        # hides the OAuth reason (invalid_grant, expired code, etc.).
        try:
            body = exc.read().decode("utf-8", "replace").strip()
        except Exception:  # noqa: BLE001
            body = ""
        raise RuntimeError(
            f"Token endpoint returned HTTP {exc.code}: {body or exc.reason}"
        ) from None


def _refresh_tokens(record: dict) -> dict:
    payload = {
        "grant_type": "refresh_token",
        "refresh_token": record["refresh_token"],
        "client_id": _OAUTH_CLIENT_ID,
    }
    return _store_tokens(_post_json(_OAUTH_TOKEN_URL, payload))


def _valid_access_token() -> str | None:
    """Stored access token, refreshed in place when it is near expiry."""
    record = _load_tokens()
    if not record or not record.get("access_token"):
        return None
    if record.get("expires_at", 0) - time.time() > _REFRESH_SKEW_S:
        return record["access_token"]
    if record.get("refresh_token"):
        try:
            record = _refresh_tokens(record)
        except Exception:  # noqa: BLE001 - fall back to the (possibly stale) token
            pass
    return record.get("access_token")


# ── OAuth login flow ───────────────────────────────────────────────────────────
@dataclass(frozen=True)
class OAuthFlow:
    """An in-progress login: the URL to open and the PKCE/state to finish it."""

    authorize_url: str
    verifier: str
    state: str


def _pkce_pair() -> tuple[str, str]:
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode()
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return verifier, challenge


def start_oauth() -> OAuthFlow:
    """Build the authorize URL (with PKCE + state) for the browser step."""
    verifier, challenge = _pkce_pair()
    state = secrets.token_urlsafe(32)
    params = {
        "code": "true",
        "client_id": _OAUTH_CLIENT_ID,
        "response_type": "code",
        "redirect_uri": _OAUTH_REDIRECT_URI,
        "scope": _OAUTH_SCOPES,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "state": state,
    }
    url = f"{_OAUTH_AUTHORIZE_URL}?{urllib.parse.urlencode(params)}"
    return OAuthFlow(authorize_url=url, verifier=verifier, state=state)


def finish_oauth(flow: OAuthFlow, pasted_code: str) -> "CredentialStatus":
    """Exchange the pasted ``code#state`` for tokens and store them.

    Raises ``ValueError`` if the user pastes nothing or the returned state does
    not match (CSRF guard); network/HTTP errors propagate from the exchange.
    """
    pasted = (pasted_code or "").strip()
    if not pasted:
        raise ValueError("No authorization code provided.")
    code, _, returned_state = pasted.partition("#")
    if returned_state and returned_state != flow.state:
        raise ValueError("State mismatch — start the login again.")
    payload = {
        "grant_type": "authorization_code",
        "code": code,
        "state": returned_state or flow.state,
        "client_id": _OAUTH_CLIENT_ID,
        "redirect_uri": _OAUTH_REDIRECT_URI,
        "code_verifier": flow.verifier,
    }
    _store_tokens(_post_json(_OAUTH_TOKEN_URL, payload))
    return resolve_status()


# ── status + client construction ───────────────────────────────────────────────
@dataclass(frozen=True)
class CredentialStatus:
    available: bool
    # "oauth" | "api_key" | "env_auth_token" | "login" | "none" | "no_sdk"
    source: str
    provider: str = "anthropic"

    @property
    def label(self) -> str:
        name = PROVIDER_LABELS.get(self.provider, self.provider)
        if self.source == "api_key":
            return f"Connected ({name} API key)"
        return {
            "oauth": "Connected (Login with Claude)",
            "env_auth_token": "Connected (Claude login token)",
            "login": "Connected (Login with Claude)",
            "none": f"ForgeAssist disabled (offline) — connect {name}",
            "no_sdk": "ForgeAssist unavailable — install requirements-dev.txt",
        }[self.source]


def _login_profile_present() -> bool:
    """Best-effort check for a legacy ``ant auth login`` OAuth profile on disk."""
    candidates = []
    appdata = os.environ.get("APPDATA")
    if appdata:
        candidates.append(os.path.join(appdata, "Anthropic", "credentials"))
    config_dir = os.environ.get("ANTHROPIC_CONFIG_DIR")
    if config_dir:
        candidates.append(os.path.join(config_dir, "credentials"))
    candidates.append(
        os.path.join(os.path.expanduser("~"), ".config", "anthropic", "credentials")
    )
    for path in candidates:
        try:
            if os.path.isdir(path) and any(os.scandir(path)):
                return True
        except OSError:
            continue
    return False


def _anthropic_source() -> str | None:
    """Which Anthropic credential resolves, or ``None`` (resolution order)."""
    if has_stored_oauth():
        return "oauth"
    if has_stored_api_key("anthropic"):
        return "api_key"
    if os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return "env_auth_token"
    if _login_profile_present():
        return "login"
    return None


def resolve_status() -> CredentialStatus:
    """Determine whether the assistant can run and which credential it would use.

    Scoped to the currently selected provider (see :func:`get_selected_provider`).
    """
    provider = get_selected_provider()
    if not sdk_available(provider):
        return CredentialStatus(False, "no_sdk", provider)
    source = _anthropic_source() if provider == "anthropic" else (
        "api_key" if _resolved_api_key(provider) else None
    )
    if source:
        return CredentialStatus(True, source, provider)
    return CredentialStatus(False, "none", provider)


def _model_for(provider: str, requested: str) -> str:
    """The model to use for ``provider``: the requested id if it belongs to that
    provider's family, otherwise the provider's default (so switching providers
    never sends a foreign model id)."""
    prefixes = _MODEL_PREFIXES.get(provider, ())
    if requested and requested.lower().startswith(prefixes):
        return requested
    return _DEFAULT_MODELS[provider]


def build_client():
    """Construct an ``anthropic.Anthropic`` client, or raise if no credential.

    Raises ``RuntimeError`` when the SDK is missing or no credential resolves, so
    callers surface a structured error instead of a bare SDK exception.
    """
    status = resolve_status()
    if not status.available:
        raise RuntimeError(status.label)
    import anthropic

    token = _valid_access_token()
    if token:
        # OAuth Bearer token: pass it explicitly and add the required beta header.
        return anthropic.Anthropic(
            auth_token=token,
            default_headers={"anthropic-beta": OAUTH_BETA_HEADER},
        )
    api_key = _load_api_key("anthropic")
    if api_key:
        return anthropic.Anthropic(api_key=api_key)
    # ANTHROPIC_AUTH_TOKEN env var or legacy ant-login profile: bare client picks it up.
    return anthropic.Anthropic()


def build_provider(model: str, effort: str | None = None):
    """Construct the :class:`~ui.providers.base.ChatProvider` for the selected
    provider's resolved credential, or raise ``RuntimeError`` if none resolves.

    Dispatches on the selected provider; ``model`` is normalized to that provider's
    family (see :func:`_model_for`).
    """
    status = resolve_status()
    if not status.available:
        raise RuntimeError(status.label)
    provider = status.provider
    use_model = _model_for(provider, model)

    if provider == "anthropic":
        from ui.providers.anthropic_provider import AnthropicProvider

        return AnthropicProvider(build_client(), use_model, effort=effort)
    if provider == "openai":
        import openai

        from ui.providers.openai_provider import OpenAIProvider

        client = openai.OpenAI(api_key=_resolved_api_key("openai"))
        return OpenAIProvider(client, use_model)
    if provider == "gemini":
        from google import genai

        from ui.providers.gemini_provider import GeminiProvider

        client = genai.Client(api_key=_resolved_api_key("gemini"))
        return GeminiProvider(client, use_model)
    raise RuntimeError(f"Provider {provider!r} is not supported yet.")
