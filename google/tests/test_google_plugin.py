"""Cross-platform tests for the official ``google`` model-provider plugin."""

from __future__ import annotations

import base64
import json
import shutil
import sys

import httpx
import pytest

from conftest import PLUGIN_ROOT, load_plugin_module


def _b64url_json(segment: str) -> dict:
    padded = segment + "=" * (-len(segment) % 4)
    return json.loads(base64.urlsafe_b64decode(padded))


def test_plugin_manifest_and_zero_python_dependencies():
    from pm.workspace import read_python_declaration

    manifest = (PLUGIN_ROOT / "plugin.yaml").read_text(encoding="utf-8")
    assert "name: google" in manifest
    assert "kind: model-provider" in manifest
    assert "oauth" not in manifest.lower()

    decl = read_python_declaration(PLUGIN_ROOT)
    assert decl.installs_packages is False


def test_discovery_registers_gemini_and_google_ai_ultra(tmp_path, monkeypatch):
    import providers

    home = tmp_path / "hermes-home"
    installed = home / "plugins" / "google"
    shutil.copytree(PLUGIN_ROOT, installed, ignore=shutil.ignore_patterns("tests", "__pycache__"))
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text("plugins:\n  enabled:\n    - google\n", encoding="utf-8")

    for mod_name in tuple(sys.modules):
        if mod_name.startswith("_hermes_user_provider_"):
            monkeypatch.delitem(sys.modules, mod_name)
    monkeypatch.setattr(providers, "_REGISTRY", {})
    monkeypatch.setattr(providers, "_ALIASES", {})
    monkeypatch.setattr(providers, "_PROVIDER_LIST_CACHE", None)
    monkeypatch.setattr(providers, "_discovered", False)
    providers._discover_providers()

    gemini = providers.get_provider_profile("gemini")
    ultra = providers.get_provider_profile("google-ai-ultra")
    assert gemini is not None and gemini.name == "gemini"
    assert ultra is not None and ultra.name == "google-ai-ultra"
    assert providers.get_provider_profile("solstice") is ultra
    assert providers.get_provider_profile("google-account") is ultra


def test_branding_metadata_and_shortlinks():
    acct = load_plugin_module("account")
    ep = load_plugin_module("error_policy")

    assert ep.UPGRADE_URL == "https://ai.dev/ultra"
    assert ep.USER_GUIDE_URL == "https://ai.dev/connect"
    assert ep.ANTIGRAVITY_URL == "https://antigravity.google/"

    ultra = acct.google_ai_ultra
    assert ultra.hidden is False
    assert ultra.display_name == "Google AI Ultra plan"
    assert ultra.description == "Sign in with Google (AI Ultra)"
    assert ultra.signup_url == "https://ai.dev/connect"
    assert ultra.static_models == ()

    card = ultra.account_card
    assert card["name"] == "Google AI Ultra plan"
    assert card["sign_in_label"] == "Sign in with Google (AI Ultra)"
    assert card["subtitle"] == "Using your Google AI Ultra plan"
    assert card["docs_url"] == "https://ai.dev/connect"
    assert card["split_sign_out"] is True
    assert card["sign_out_label"] == "Sign out on this device"
    assert card["disconnect_label"] == "Disconnect Google Account"

    links = {item["label"]: item["url"] for item in card["links"]}
    assert links["Google AI plans"] == "https://ai.dev/ultra"
    assert links["Learn more"] == "https://ai.dev/connect"
    assert links["Google Account Connections"] == "https://myaccount.google.com/connections"
    assert links["Unpaid Services Terms"] == "https://ai.google.dev/gemini-api/terms"

    serialized = json.dumps(card)
    for banned in ("Connect with Gemini", "Gemini Auth", "Gemini Connect", "Google AI Ultra Plan", "Solstice"):
        assert banned not in serialized


def test_monthly_allowance_429_classification_and_retry_after_threshold():
    ep = load_plugin_module("error_policy")

    # Short default Retry-After (< 300s) is suppressed on monthly allowance 429
    d_short = ep.classify_google_error(
        429,
        {
            "error": {
                "code": "too_many_requests",
                "message": (
                    "You've reached your monthly Google AI Ultra allowance in third-party apps. "
                    "Switch to a Gemini API key (https://aistudio.google.com/apikey) or wait for it to reset."
                ),
            }
        },
        retry_after="30",
        model="gemini-4-hydrogen",
    )
    assert d_short.kind == "allowance_limit"
    assert d_short.reset_after_s is None
    assert d_short.alternates == ()
    assert d_short.upgrade_url is None
    assert d_short.retryable is False
    assert d_short.should_rotate_credential is False
    assert "antigravity.google" not in d_short.user_message
    assert "Use a Gemini API key" in d_short.user_message
    assert "https://aistudio.google.com/apikey" in d_short.user_message
    assert "30 seconds" not in d_short.user_message

    # Retry-After >= 300s displays countdown
    d_long = ep.classify_google_error(
        429,
        {"error": {"code": "too_many_requests", "message": "You've reached your monthly Google AI Ultra allowance."}},
        retry_after="183600",
        model="gemini-4-neon",
    )
    assert d_long.kind == "allowance_limit"
    assert d_long.reset_after_s == 183600.0
    assert "2 days, 3 hours" in d_long.user_message
    assert "antigravity.google" not in d_long.user_message

    # QuotaFailure monthly/weekly/daily IDs classify as allowance_limit
    for qid in ("TokensPerMonth", "UsagePer30Days", "RequestsPerWeek", "TokensPerDay"):
        d_q = ep.classify_google_error(
            429,
            {
                "error": {
                    "code": 429,
                    "message": "Quota exceeded",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                            "violations": [{"quotaId": qid, "quotaValue": "1000"}],
                        }
                    ],
                }
            },
        )
        assert d_q.kind == "allowance_limit"


def test_zero_limit_rpm_and_400_403_branches():
    ep = load_plugin_module("error_policy")

    # Zero-limit 429 -> model_unavailable
    d_zero = ep.classify_google_error(
        429,
        {"error": {"message": "Rate limit exceeded for model gemini-2.5-pro (limit: 0 tokens per month)"}},
    )
    assert d_zero.kind == "model_unavailable"
    assert d_zero.model == "gemini-2.5-pro"

    d_upgrade_only = ep.classify_google_error(429, {"error": {"message": "Quota exceeded. Please upgrade your tier."}})
    assert d_upgrade_only.kind == "model_unavailable"

    # RPM burst 429 -> retryable
    d_rpm = ep.classify_google_error(429, {"error": {"code": "too_many_requests", "message": "Busy"}}, retry_after="12")
    assert d_rpm.kind == "rate_limited"
    assert d_rpm.retryable is True
    assert d_rpm.retry_after_s == 12.0

    # 400 unsupported feature
    d_feat = ep.classify_google_error(400, {"error": {"message": "google_search isn't supported for this request"}})
    assert d_feat.kind == "model_unavailable"

    # 403 branches
    d_ent = ep.classify_google_error(403, {"error": {"code": "permission_denied", "message": "Ultra required"}})
    assert d_ent.kind == "not_entitled" and d_ent.upgrade_url == "https://ai.dev/ultra"

    d_scope = ep.classify_google_error(403, {"error": {"message": "Request had insufficient authentication scopes."}})
    assert d_scope.kind == "scope_missing"

    d_client = ep.classify_google_error(403, {"error": {"message": "OAuth client is not authorized."}})
    assert d_client.kind == "client_or_api_disabled"


def test_account_level_monthly_cooldown_pauses_all_models_for_account():
    ep = load_plugin_module("error_policy")
    ac = load_plugin_module("account_client")

    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            429,
            headers={"Retry-After": "1200"},
            json={"error": {"code": "too_many_requests", "message": "You've reached your monthly Google AI Ultra allowance in third-party apps."}},
        )

    now = [1000.0]
    tracker = ep.QuotaCooldownTracker(clock=lambda: now[0])
    client = ac.GoogleAccountClient(
        api_key="ya29.test-token",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        cooldown_tracker=tracker,
        account_scope="sub-acct-1",
        sleep=lambda _: None,
        jitter=lambda: 0.0,
    )

    with pytest.raises(Exception) as exc1:
        client.chat.completions.create(model="gemini-4-hydrogen", messages=[{"role": "user", "content": "hi"}])
    assert exc1.value.details["kind"] == "allowance_limit"
    assert exc1.value.details["from_cooldown"] is False
    assert len(calls) == 1

    # Different release model on the same account short-circuits without hitting the network
    with pytest.raises(Exception) as exc2:
        client.chat.completions.create(model="gemini-4-neon", messages=[{"role": "user", "content": "hi"}])
    assert exc2.value.details["kind"] == "allowance_limit"
    assert exc2.value.details["from_cooldown"] is True
    assert len(calls) == 1

    # Another account is unaffected
    assert tracker.active_decision("gemini-4-hydrogen", account_scope="sub-acct-2") is None

    # Expires after cooldown elapses
    now[0] += 1201.0
    assert tracker.active_decision("gemini-4-neon", account_scope="sub-acct-1") is None


def test_dpop_es256_proof_structure():
    dpop = load_plugin_module("dpop")

    jwk = dpop.generate_dpop_keypair()
    proof = dpop.build_refresh_proof(
        jwk,
        token_url="https://oauth2.googleapis.com/token",
        nonce="server-nonce-123",
    )
    parts = proof.split(".")
    assert len(parts) == 3
    header = _b64url_json(parts[0])
    payload = _b64url_json(parts[1])
    sig_raw = base64.urlsafe_b64decode(parts[2] + "=" * (-len(parts[2]) % 4))

    assert header["typ"] == "dpop+jwt"
    assert header["alg"] == "ES256"
    assert "d" not in header["jwk"]
    assert payload["htm"] == "POST"
    assert payload["htu"] == "https://oauth2.googleapis.com/token"
    assert payload["nonce"] == "server-nonce-123"
    assert len(sig_raw) == 64  # IEEE P1363 R||S for P-256


def test_account_store_roundtrip_and_sub_isolation(tmp_path):
    store = load_plugin_module("account_store")
    dpop = load_plugin_module("dpop")

    path = tmp_path / "credentials" / "google_accounts.json"
    acct_store = store.GoogleAccountStore(store_path=path, auto_detect_keychain=False)
    record = store.GoogleAccountRecord(
        sub="100000000000000000001",
        email="alice@example.com",
        access_token="ya29.fake-access",
        refresh_token="1//fake-refresh",
        expires_at=4_000_000_000,
        dpop_jwk_private=dpop.generate_dpop_keypair(),
        granted_scopes=("openid", "email", "https://www.googleapis.com/auth/generative-language.peruserquota"),
    )
    acct_store.save_account(record, set_active=True)

    loaded = acct_store.get_account()
    assert loaded is not None
    assert loaded.sub == "100000000000000000001"
    assert loaded.email == "alice@example.com"
    assert loaded.access_token == "ya29.fake-access"
    assert loaded.refresh_token == "1//fake-refresh"

    assert acct_store.delete_account("100000000000000000001") is True
    assert acct_store.get_account() is None


def test_expired_7day_grant_surfaces_clean_relogin_in_status_and_desktop(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool

    auth = load_plugin_module("account_auth")
    store = load_plugin_module("account_store")
    dpop = load_plugin_module("dpop")

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "credentials" / "google_accounts.json"
    acct_store = store.GoogleAccountStore(store_path=path, auto_detect_keychain=False)

    # 1. Active account with elapsed 7-day refresh_token_expires_at reports logged_in=False for Desktop
    acct_store.save_account(
        store.GoogleAccountRecord(
            sub="100000000000000000002",
            email="expired@example.com",
            access_token="ya29.old",
            refresh_token="1//old",
            expires_at=1_700_000_000,
            refresh_token_expires_at=1_700_000_500,
            dpop_jwk_private=dpop.generate_dpop_keypair(),
        ),
        set_active=True,
    )
    status_expired = auth.google_account_status(store=acct_store, now=1_700_001_000)
    assert status_expired["logged_in"] is False
    assert status_expired["expired"] is True
    assert status_expired["email"] == "expired@example.com"

    # Active before expiry reports logged_in=True and refresh_token_expires_at
    status_active = auth.google_account_status(store=acct_store, now=1_699_500_000)
    assert status_active["logged_in"] is True
    assert status_active["refresh_token_expires_at"] is not None

    # 2. CLI status after invalid_grant cleared google_accounts.json but left a dead pool row
    # must say "session expired", NOT "legacy pilot session detected"
    acct_store.delete_account("100000000000000000002")
    pool = load_pool("google-ai-ultra")
    pool.add_entry(
        PooledCredential(
            provider="google-ai-ultra",
            id="dead01",
            label="expired@example.com",
            auth_type=AUTH_TYPE_OAUTH,
            priority=0,
            source="manual:loopback_pkce",
            access_token="ya29.old",
            refresh_token="1//old",
            last_status="dead",
            last_error_reason="invalid_grant",
            extra={"google_sub": "100000000000000000002", "email": "expired@example.com"},
        )
    )
    handler = auth.google_auth_handler(store=acct_store)
    assert handler("status", SimpleNamespace(provider="google-ai-ultra")) is True
    out = capsys.readouterr().out
    assert "session expired for expired@example.com" in out
    assert "7 days" in out
    assert "hermes auth add google-ai-ultra" in out
    assert "legacy pilot" not in out.lower()
    assert "oauth" not in out.lower()


def test_classify_profile_api_error_allows_explicit_fallback_and_attaches_reset_context(monkeypatch):
    import time
    from types import SimpleNamespace

    ep = load_plugin_module("error_policy")
    monkeypatch.setattr(ep, "_core_supports_nonretryable_rate_limit_fallback", lambda: True)

    # 1. Live monthly allowance 429 with long Retry-After: non-retryable, explicit fallback allowed,
    #    quota_exhausted=True, and absolute reset_at computed from reset_after_s.
    before = time.time()
    decision = ep.classify_google_error(
        429,
        {"error": {"code": "too_many_requests", "message": "You've reached your monthly Google AI Ultra allowance."}},
        retry_after="7200",
        model="gemini-4-neon",
    )
    err = ep.error_from_decision(decision)
    verdict = ep.classify_profile_api_error(err, status_code=429, model="gemini-4-neon")
    after = time.time()

    assert verdict is not None
    assert verdict["reason"] == "rate_limit"
    assert verdict["retryable"] is False
    assert verdict["should_rotate_credential"] is False
    assert verdict["should_fallback"] is True
    assert verdict["error_context"]["google_error_kind"] == "allowance_limit"
    assert verdict["error_context"]["quota_exhausted"] is True
    assert before + 7200 <= verdict["error_context"]["reset_at"] <= after + 7200

    # 2. Cached local cooldown decision (no HTTP response) preserves should_fallback=True + reset_at.
    now = [1000.0]
    tracker = ep.QuotaCooldownTracker(clock=lambda: now[0])
    tracker.record_allowance_limit("gemini-4-neon", decision.reset_after_s, account_scope="acct-1")
    cached_decision = tracker.active_decision("gemini-4-carbon", account_scope="acct-1")
    assert cached_decision is not None
    assert cached_decision.should_fallback is True
    cached_err = ep.error_from_decision(cached_decision, from_cooldown=True)
    cached_verdict = ep.classify_profile_api_error(cached_err, status_code=429, model="gemini-4-carbon")
    assert cached_verdict is not None
    assert cached_verdict["should_fallback"] is True
    assert cached_verdict["retryable"] is False
    assert cached_verdict["error_context"]["from_cooldown"] is True
    assert cached_verdict["error_context"]["quota_exhausted"] is True
    assert "reset_at" in cached_verdict["error_context"]

    # 3. Monthly allowance without Retry-After >= 300s omits reset_at while still setting quota_exhausted.
    short_decision = ep.classify_google_error(
        429,
        {"error": {"code": "too_many_requests", "message": "You've reached your monthly Google AI Ultra allowance."}},
        retry_after="30",
        model="gemini-4-neon",
    )
    short_verdict = ep.classify_profile_api_error(ep.error_from_decision(short_decision), status_code=429)
    assert short_verdict is not None
    assert short_verdict["should_fallback"] is True
    assert short_verdict["error_context"]["quota_exhausted"] is True
    assert "reset_at" not in short_verdict["error_context"]

    # 4. Raw exception path (no .details) honors response Retry-After headers and attaches reset_at.
    raw_err = SimpleNamespace(
        status_code=429,
        response=SimpleNamespace(headers={"Retry-After": "3600"}),
    )
    raw_before = time.time()
    raw_verdict = ep.classify_profile_api_error(
        raw_err,
        status_code=429,
        body={"error": {"code": "too_many_requests", "message": "You've reached your monthly Google AI Ultra allowance."}},
        model="gemini-4-neon",
    )
    raw_after = time.time()
    assert raw_verdict is not None
    assert raw_verdict["reason"] == "rate_limit"
    assert raw_verdict["retryable"] is False
    assert raw_verdict["should_fallback"] is True
    assert raw_verdict["error_context"]["quota_exhausted"] is True
    assert raw_before + 3600 <= raw_verdict["error_context"]["reset_at"] <= raw_after + 3600

    # 5. _allowance_error_context rejects bool, non-finite, and non-positive reset_after_s values.
    for bad_reset in (True, False, float("inf"), float("nan"), 0, -5):
        ctx: dict[str, object] = {}
        ep._allowance_error_context(ctx, kind="allowance_limit", reset_after_s=bad_reset)
        assert ctx == {"quota_exhausted": True}

    # 6. Provider/account-level failures allow explicit fallback; request-shape 400s still decline it.
    for status, body, expected_kind, expected_reason in (
        (401, {"error": {"message": "Request had invalid authentication credentials."}}, "unauthorized", "auth"),
        (402, {"error": {"message": "Google AI Ultra required."}}, "not_entitled", "billing"),
        (403, {"error": {"message": "Plan not eligible."}}, "not_entitled", "billing"),
        (
            403,
            {"error": {"message": "Request had insufficient authentication scopes.", "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "ACCESS_TOKEN_SCOPE_INSUFFICIENT"}]}},
            "scope_missing",
            "auth_permanent",
        ),
        (
            403,
            {"error": {"message": "Generative Language API has not been used.", "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "SERVICE_DISABLED"}]}},
            "client_or_api_disabled",
            "auth_permanent",
        ),
        (404, {"error": {"message": "Model not found."}}, "not_found", "model_not_found"),
        (429, {"error": {"message": "Too many requests per minute."}}, "rate_limited", "rate_limit"),
        (
            429,
            {"error": {"message": "Quota exceeded for metric, limit: 0", "details": [{"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaValue": "0"}]}]}},
            "model_unavailable",
            "model_not_found",
        ),
        (503, {"error": {"message": "Service temporarily unavailable."}}, "transient", "overloaded"),
        (504, {"error": {"message": "Deadline exceeded."}}, "transient", "timeout"),
        (400, {"error": {"message": "User location is not supported for the API use."}}, "unsupported_location", "region_blocked"),
        (400, {"error": {"message": "Model is not supported for per-user quota."}}, "model_unavailable", "model_not_found"),
    ):
        d = ep.classify_google_error(status, body, model="gemini-4-neon")
        assert d.kind == expected_kind, f"unexpected kind for {status}: {d.kind}"
        assert d.failover_reason == expected_reason, f"unexpected failover_reason for {status} {d.kind}: {d.failover_reason}"
        assert d.should_fallback is True, f"expected should_fallback=True for {status} {d.kind}"

    for body in (
        {"error": {"message": "Invalid value at 'generationConfig.temperature'."}},
        {"error": {"message": "Stored interactions with previous_interaction_id are not supported."}},
    ):
        d = ep.classify_google_error(400, body, model="gemini-4-neon")
        assert d.should_fallback is False, f"expected should_fallback=False for 400 {d.kind}"
        v = ep.classify_profile_api_error(ep.error_from_decision(d), status_code=400)
        assert v is not None and v["should_fallback"] is False

    # 7. Backward-compatibility guard: on Hermes cores lacking non-retryable rate_limit fallback support,
    #    allowance_limit declines fallback so users without fallback_providers keep fail-fast zero-retry behavior.
    monkeypatch.setattr(ep, "_core_supports_nonretryable_rate_limit_fallback", lambda: False)
    old_core_details = ep.classify_profile_api_error(err, status_code=429, model="gemini-4-neon")
    old_core_raw = ep.classify_profile_api_error(
        raw_err,
        status_code=429,
        body={"error": {"code": "too_many_requests", "message": "You've reached your monthly Google AI Ultra allowance."}},
        model="gemini-4-neon",
    )
    assert old_core_details is not None and old_core_details["should_fallback"] is False
    assert old_core_raw is not None and old_core_raw["should_fallback"] is False
    assert old_core_details["error_context"]["quota_exhausted"] is True
    assert "reset_at" in old_core_details["error_context"]
