"""Cross-platform tests for the official ``google`` model-provider plugin."""

from __future__ import annotations

import base64
import json
from pathlib import Path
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


def test_classify_profile_api_error_exports_allowance_metadata_and_keeps_no_fallback(monkeypatch):
    from types import SimpleNamespace

    ep = load_plugin_module("error_policy")
    fixed_now = 1_800_000_000.0
    monkeypatch.setattr(ep.time, "time", lambda: fixed_now)

    # 1. Structured monthly allowance with Retry-After >= 300s exports quota_exhausted + reset_at and keeps should_fallback=False
    resp_long = httpx.Response(
        429,
        headers={"Retry-After": "7200"},
        json={"error": {"code": "too_many_requests", "message": "You've reached your monthly Google AI Ultra allowance."}},
    )
    _, err_long = ep.build_per_user_quota_error(resp_long, model="gemini-4-neon")
    verdict_long = ep.classify_profile_api_error(err_long, model="gemini-4-neon")
    assert verdict_long is not None
    assert verdict_long["reason"] == "rate_limit"
    assert verdict_long["retryable"] is False
    assert verdict_long["should_rotate_credential"] is False
    assert verdict_long["should_fallback"] is False
    assert verdict_long["error_context"]["quota_exhausted"] is True
    assert verdict_long["error_context"]["reset_at"] == fixed_now + 7200.0

    # 2. Cached local cooldown (from_cooldown=True, response=None) exports reset_at for core reset notices
    tracker = ep.QuotaCooldownTracker(clock=lambda: 100.0)
    tracker.record_allowance_limit("gemini-4-neon", 1800.0, account_scope="acct-1")
    cached_decision = tracker.active_decision("gemini-4-neon", account_scope="acct-1")
    assert cached_decision is not None
    cached_err = ep.error_from_decision(cached_decision, from_cooldown=True)
    assert cached_err.response is None
    verdict_cached = ep.classify_profile_api_error(cached_err, model="gemini-4-neon")
    assert verdict_cached is not None
    assert verdict_cached["should_fallback"] is False
    assert verdict_cached["error_context"]["quota_exhausted"] is True
    assert verdict_cached["error_context"]["from_cooldown"] is True
    assert verdict_cached["error_context"]["reset_at"] == fixed_now + 1800.0

    # 3. Short Retry-After (< 300s) explicitly sets reset_at=None so core suppresses bogus "in 1m" countdowns
    resp_short = httpx.Response(
        429,
        headers={"Retry-After": "30"},
        json={"error": {"code": "too_many_requests", "message": "You've reached your monthly Google AI Ultra allowance."}},
    )
    _, err_short = ep.build_per_user_quota_error(resp_short, model="gemini-4-hydrogen")
    verdict_short = ep.classify_profile_api_error(err_short, model="gemini-4-hydrogen")
    assert verdict_short is not None
    assert verdict_short["should_fallback"] is False
    assert verdict_short["error_context"]["quota_exhausted"] is True
    assert "reset_at" in verdict_short["error_context"]
    assert verdict_short["error_context"]["reset_at"] is None

    # 4. Raw exception path reads response Retry-After headers and handles empty body={} passed by core
    raw_resp = httpx.Response(429, headers={"Retry-After": "3600"})
    raw_err = SimpleNamespace(status_code=429, response=raw_resp)
    verdict_raw = ep.classify_profile_api_error(
        raw_err,
        status_code=429,
        error_code="quota_limit_exceeded",
        message="You've reached your monthly Google AI Ultra allowance.",
        body={},
        model="gemini-4-neon",
    )
    assert verdict_raw is not None
    assert verdict_raw["reason"] == "rate_limit"
    assert verdict_raw["retryable"] is False
    assert verdict_raw["should_fallback"] is False
    assert verdict_raw["error_context"]["google_error_kind"] == "allowance_limit"
    assert verdict_raw["error_context"]["quota_exhausted"] is True
    assert verdict_raw["error_context"]["reset_at"] == fixed_now + 3600.0

    # 5. Raw exception with short Retry-After and body={} still classifies as allowance_limit with explicit reset_at=None
    raw_short_err = SimpleNamespace(status_code=429, response=httpx.Response(429, headers={"Retry-After": "25"}))
    verdict_raw_short = ep.classify_profile_api_error(
        raw_short_err,
        status_code=429,
        message="You've reached your monthly Google AI Ultra allowance.",
        body={},
        model="gemini-4-neon",
    )
    assert verdict_raw_short is not None
    assert verdict_raw_short["error_context"]["google_error_kind"] == "allowance_limit"
    assert verdict_raw_short["error_context"]["quota_exhausted"] is True
    assert "reset_at" in verdict_raw_short["error_context"]
    assert verdict_raw_short["error_context"]["reset_at"] is None

    # 6. Transient RPM 429 stays retryable and does NOT stamp quota_exhausted or reset_at=None
    resp_rpm = httpx.Response(429, headers={"Retry-After": "12"}, json={"error": {"code": "too_many_requests", "message": "Busy"}})
    _, err_rpm = ep.build_per_user_quota_error(resp_rpm, model="gemini-4-neon")
    verdict_rpm = ep.classify_profile_api_error(err_rpm, model="gemini-4-neon")
    assert verdict_rpm is not None
    assert verdict_rpm["reason"] == "rate_limit"
    assert verdict_rpm["retryable"] is True
    assert verdict_rpm["should_fallback"] is False
    assert "quota_exhausted" not in verdict_rpm["error_context"]
    assert "reset_at" not in verdict_rpm["error_context"]


def test_unsupported_location_400_maps_to_region_blocked_without_fallback():
    ep = load_plugin_module("error_policy")

    decision = ep.classify_google_error(
        400,
        {"error": {"code": "FAILED_PRECONDITION", "message": "User location is not supported for the API use."}},
        model="gemini-4-neon",
    )
    assert decision.kind == "unsupported_location"
    assert decision.failover_reason == "region_blocked"
    assert decision.retryable is False
    assert decision.should_fallback is False

    err = ep.error_from_decision(decision)
    verdict = ep.classify_profile_api_error(err, model="gemini-4-neon")
    assert verdict is not None
    assert verdict["reason"] == "region_blocked"
    assert verdict["retryable"] is False
    assert verdict["should_fallback"] is False

    # Other 400 client errors (stateless_required, invalid_argument) remain format_error
    d_stateless = ep.classify_google_error(400, {"error": {"message": "previous_interaction_id is not allowed"}})
    assert d_stateless.kind == "stateless_required" and d_stateless.failover_reason == "format_error"
    d_invalid = ep.classify_google_error(400, {"error": {"message": "Invalid temperature"}})
    assert d_invalid.kind == "invalid_argument" and d_invalid.failover_reason == "format_error"


def test_parse_retry_after_rejects_bool_and_non_finite_values():
    from types import SimpleNamespace

    ep = load_plugin_module("error_policy")

    for bad in (True, False, float("inf"), float("-inf"), float("nan"), "inf", "nan", -5):
        assert ep._parse_retry_after(bad) is None
    assert ep._parse_retry_after(0) == 0.0
    assert ep._parse_retry_after(60) == 60.0
    assert ep._parse_retry_after("300") == 300.0

    # QuotaCooldownTracker also rejects bool and non-finite reset durations.
    tracker = ep.QuotaCooldownTracker(clock=lambda: 100.0)
    for bad in (True, False, float("inf"), float("-inf"), float("nan"), 120.0):
        pool, recorded = tracker.record_allowance_limit("gemini-4-neon", bad, account_scope="acct-bad")
        assert pool == ep.SHARED_ALLOWANCE_POOL and recorded is None
    assert tracker.active_decision("gemini-4-neon", account_scope="acct-bad") is None

    # _header_retry_after preserves numeric 0 and matches non-canonical header casing on plain dicts.
    assert ep._header_retry_after(SimpleNamespace(headers={"retry-after": 0})) == 0
    assert ep._header_retry_after(SimpleNamespace(headers={"RETRY-AFTER": "3600"})) == "3600"
    assert ep._header_retry_after(SimpleNamespace(headers={"Retry-after": "900"})) == "900"

    # Raw exception path falls back to message/error_code on whitespace strings and non-"error" dicts.
    raw_err = SimpleNamespace(status_code=429, response=SimpleNamespace(headers={"RETRY-AFTER": "3600"}))
    for degenerate_body in ("   ", {"detail": "wrapper without error key"}):
        verdict = ep.classify_profile_api_error(
            raw_err,
            status_code=429,
            error_code="quota_limit_exceeded",
            message="You've reached your monthly Google AI Ultra allowance.",
            body=degenerate_body,
            model="gemini-4-neon",
        )
        assert verdict is not None
        assert verdict["reason"] == "rate_limit"
        assert verdict["retryable"] is False
        assert verdict["should_fallback"] is False
        assert verdict["error_context"]["google_error_kind"] == "allowance_limit"
        assert verdict["error_context"]["quota_exhausted"] is True
        assert verdict["error_context"]["reset_at"] is not None
