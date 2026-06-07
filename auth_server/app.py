"""
app.py — Authorization Server Flask Application
=====================================================================
Zero-Trust API Gateway — Auth Server

Endpoints:
  GET  /jwks                  — JWK Set
  POST /token/demo            — Demo token issuance
  POST /token/validate        — Validation probe
  GET  /authorize             — PKCE Authorization
  POST /token                 — Token exchange (multi-grant + DPoP)
  POST /device/authorize      — Device Authorization initiation
  POST /device/verify         — Simulated user approval/denial

DPoP Binding:
  When a DPoP header is present on POST /token, the engine:
    1. Validates the DPoP proof signature against its OWN embedded JWK
       (The Edge defence — prevents JWK injection).
    2. Computes the RFC 7638 thumbprint of the embedded JWK.
    3. Injects {"cnf": {"jkt": "<thumbprint>"}} into the Access Token payload.

  DPoP is OPTIONAL at /token (tokens without cnf.jkt are plain bearer tokens).
  will enforce DPoP as MANDATORY at the Resource Server.
"""

from __future__ import annotations

import secrets
import urllib.parse
from flask import Flask, jsonify, redirect, request

from auth_server.crypto_engine import (
    get_server_key_pair,
    issue_access_token,
    validate_access_token,
    TokenValidationError,
    ISSUER,
)
from auth_server.pkce_store import get_auth_code_store
from auth_server.pkce_engine import (
    verify_pkce_challenge,
    PKCEVerificationError,
    SUPPORTED_METHOD,
)
from auth_server.device_store import (
    get_device_store,
    DeviceStore,
    DeviceStatus,
    DEVICE_TTL_SECS,
    POLL_INTERVAL_SECS,
)
from auth_server.dpop_engine import (
    verify_dpop_proof,
    DPoPError,
)
from auth_server.refresh_store import (
    get_refresh_store,
    RefreshTokenError,
    RefreshTokenNotFound,
    RefreshTokenConsumed,
    RefreshTokenRevoked,
    REFRESH_TOKEN_TTL,
)

app = Flask(__name__)

REGISTERED_CLIENTS: dict[str, dict] = {
    "bank-spa-client": {
        "allowed_redirect_uris": [
            "https://app.bank.example/callback",
            "bankapp://callback",
        ],
        "type": "public",
    },
    "bank-pos-client": {
        "allowed_redirect_uris": ["https://pos.bank.example/callback"],
        "type": "confidential",
    },
}

RESOURCE_AUDIENCE    = "https://api.bank.example"
VERIFICATION_URI     = "https://auth.bank.example/activate"
TOKEN_ENDPOINT_URI   = "https://auth.bank.example/token"   # canonical htu for DPoP
AUTH_ENDPOINT_URI    = "https://auth.bank.example/authorize"
JWKS_URI             = "https://auth.bank.example/jwks"
OIDC_DISCOVERY_URI   = "https://auth.bank.example/.well-known/openid-configuration"

# Supported Authentication Method References (AMR) — Task 7
AMR_PASSWORD = "pwd"
AMR_OTP      = "otp"
AMR_MFA      = "mfa"
AMR_HWK      = "hwk"    # hardware key (FIDO2/WebAuthn)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _auth_error(error: str, description: str, status: int = 400):
    return jsonify({"error": error, "error_description": description}), status

def _token_error(error: str, description: str, status: int = 400):
    return jsonify({"error": error, "error_description": description}), status

def _scope_to_permissions(scope: str) -> list[str]:
    mapping = {
        "profile":  ["read:profile"],
        "accounts": ["read:accounts"],
        "transfer": ["transfer:funds"],
    }
    perms = []
    for s in scope.split():
        perms.extend(mapping.get(s, [f"scope:{s}"]))
    return perms or ["read:accounts"]


# ──────────────────────────────────────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────────────────────────────────────

@app.get("/jwks")
def jwks():
    key_pair = get_server_key_pair()
    resp     = jsonify({"keys": [key_pair.public_jwk()]})
    resp.headers["Cache-Control"] = "public, max-age=300"
    return resp


@app.post("/token/demo")
def token_demo():
    body        = request.get_json(force=True, silent=True) or {}
    sub         = body.get("sub", "demo-user")
    aud         = body.get("aud", RESOURCE_AUDIENCE)
    permissions = body.get("permissions", ["read:accounts"])
    key_pair    = get_server_key_pair()
    token       = issue_access_token(key_pair, sub, aud, permissions)
    return jsonify({"access_token": token, "token_type": "Bearer"})


@app.post("/token/validate")
def token_validate():
    body     = request.get_json(force=True, silent=True) or {}
    token    = body.get("token", "")
    audience = body.get("aud", RESOURCE_AUDIENCE)
    key_pair = get_server_key_pair()
    try:
        claims = validate_access_token(token, key_pair.public_key, audience)
        return jsonify({"valid": True, "claims": claims})
    except TokenValidationError as exc:
        return jsonify({"valid": False, "error": str(exc)}), 401


# ──────────────────────────────────────────────────────────────────────────────
# — OIDC Discovery Endpoint
# ──────────────────────────────────────────────────────────────────────────────

@app.get("/.well-known/openid-configuration")
def oidc_discovery():
    """
    RFC 8414 / OpenID Connect Discovery 1.0 — Authorization Server Metadata.

    Exposes the canonical URIs of all Auth Server endpoints so that:
      - Clients can auto-configure without hard-coding endpoint URLs.
      - Resource Servers can fetch the jwks_uri to validate tokens (C2).
      - Step-up flows can discover the authorization_endpoint to initiate
        a fresh authentication challenge.

    This document is public and unauthenticated — it contains no secrets.
    The acr_values_supported and amr_values_supported arrays advertise which
    authentication methods can be requested by clients, enabling clients to
    dynamically request step-up without hard-coding AMR strings.
    """
    doc = {
        # Core OIDC Discovery fields (OpenID Connect Discovery 1.0 §3)
        "issuer":                                ISSUER,
        "authorization_endpoint":                AUTH_ENDPOINT_URI,
        "token_endpoint":                        TOKEN_ENDPOINT_URI,
        "jwks_uri":                              JWKS_URI,
        "userinfo_endpoint":                     f"{ISSUER}/userinfo",
        "end_session_endpoint":                  f"{ISSUER}/logout",

        # Supported grant types (RFC 8414 §2)
        "grant_types_supported": [
            "authorization_code",
            "refresh_token",
            "urn:ietf:params:oauth:grant-type:device_code",
        ],

        # PKCE (OAuth 2.1 mandates S256)
        "code_challenge_methods_supported": ["S256"],

        # Algorithms
        "id_token_signing_alg_values_supported":     ["ES256"],
        "token_endpoint_auth_signing_alg_values":    ["ES256"],
        "dpop_signing_alg_values_supported":         ["ES256"],

        # Response types
        "response_types_supported": ["code"],

        # Scopes
        "scopes_supported": ["openid", "profile", "accounts", "transfer"],

        # Task 7: Authentication Method References supported by this AS
        # Clients MUST request step-up if the resource requires amr values
        # beyond what the current token carries.
        "amr_values_supported": [
            AMR_PASSWORD,    # "pwd"   — password authentication
            AMR_OTP,         # "otp"   — one-time password (TOTP/HOTP)
            AMR_MFA,         # "mfa"   — generic multi-factor
            AMR_HWK,         # "hwk"   — hardware key (FIDO2/WebAuthn)
        ],

        # Subject types
        "subject_types_supported": ["public"],

        # DPoP support (RFC 9449)
        "dpop_bound_access_tokens_supported": True,
    }
    resp = jsonify(doc)
    resp.headers["Cache-Control"] = "public, max-age=3600"
    return resp


# ──────────────────────────────────────────────────────────────────────────────
# — /authorize
# ──────────────────────────────────────────────────────────────────────────────

@app.get("/authorize")
def authorize():
    p = request.args

    response_type         = p.get("response_type", "")
    client_id             = p.get("client_id", "")
    redirect_uri          = p.get("redirect_uri", "")
    state                 = p.get("state", "")
    code_challenge        = p.get("code_challenge", "")
    code_challenge_method = p.get("code_challenge_method", "")

    if response_type != "code":
        return _auth_error("unsupported_response_type", "response_type must be 'code'")
    if not all([client_id, redirect_uri, state]):
        return _auth_error("invalid_request", "client_id, redirect_uri, and state required")

    client = REGISTERED_CLIENTS.get(client_id)
    if client is None:
        return _auth_error("unauthorized_client", "Unknown client_id")
    if redirect_uri not in client["allowed_redirect_uris"]:
        return _auth_error("invalid_request", "redirect_uri not registered for this client")
    if not code_challenge:
        return _auth_error("invalid_request", "code_challenge required (OAuth 2.1)")
    if not code_challenge_method:
        return _auth_error("invalid_request", "code_challenge_method required")
    if not secrets.compare_digest(code_challenge_method.encode(), SUPPORTED_METHOD.encode()):
        return _auth_error("invalid_request", "code_challenge_method must be S256")

    store = get_auth_code_store()
    code  = store.create_code(
        client_id      = client_id,
        redirect_uri   = redirect_uri,
        code_challenge = code_challenge,
        subject        = f"user@{client_id}",
        scope          = p.get("scope", "openid profile"),
    )

    params   = urllib.parse.urlencode({"code": code, "state": state})
    return redirect(f"{redirect_uri}?{params}", code=302)


# ──────────────────────────────────────────────────────────────────────────────
# — /device/authorize + /device/verify
# ──────────────────────────────────────────────────────────────────────────────

@app.post("/device/authorize")
def device_authorize():
    body      = request.get_json(force=True, silent=True) or {}
    client_id = body.get("client_id", "")
    if not client_id or client_id not in REGISTERED_CLIENTS:
        return _auth_error("unauthorized_client", "Unknown or missing client_id")

    store = get_device_store()
    device_code, user_code = store.create_device_session(
        client_id = client_id,
        scope     = body.get("scope", "openid profile"),
    )
    return jsonify({
        "device_code":      device_code,
        "user_code":        user_code,
        "verification_uri": VERIFICATION_URI,
        "expires_in":       DEVICE_TTL_SECS,
        "interval":         POLL_INTERVAL_SECS,
    }), 200


@app.post("/device/verify")
def device_verify():
    body      = request.get_json(force=True, silent=True) or {}
    user_code = body.get("user_code", "").upper()
    action    = body.get("action", "").lower()
    subject   = body.get("subject", "pos-operator-001")

    if not user_code or action not in ("approve", "deny"):
        return _auth_error("invalid_request",
                           "user_code and action ('approve'|'deny') are required")

    new_status = DeviceStatus.APPROVED if action == "approve" else DeviceStatus.DENIED
    store      = get_device_store()
    updated    = store.set_status(user_code, new_status, subject)

    if not updated:
        return _auth_error("invalid_grant",
                           "user_code not found, expired, or already consumed", 404)

    return jsonify({"status": new_status.value, "user_code": user_code}), 200


# ──────────────────────────────────────────────────────────────────────────────
# Unified /token (dispatches by grant_type, applies DPoP)
# ──────────────────────────────────────────────────────────────────────────────

DEVICE_GRANT_TYPE = "urn:ietf:params:oauth:grant-type:device_code"


@app.post("/token")
def token():
    """
    OAuth 2.1 / RFC 8628 / RFC 9449 Unified Token Endpoint.

    DPoP binding :
      If the request contains a DPoP header, this endpoint:
        1. Validates the DPoP proof (signature, typ, alg, htm, htu, iat).
        2. The Edge: rejects if proof signature doesn't match embedded JWK.
        3. Computes RFC 7638 thumbprint of the embedded JWK.
        4. Injects cnf.jkt into the issued Access Token.

      If no DPoP header is present, issues a plain bearer token (no cnf.jkt).
      will reject plain bearer tokens at the Resource Server.
    """
    if request.content_type and "json" in request.content_type:
        f = request.get_json(force=True, silent=True) or {}
    else:
        f = request.form

    grant_type = f.get("grant_type", "")

    # ── DPoP pre-processing  ─────────────────────────────────────────
    # Runs BEFORE grant-specific logic — DPoP is transport-layer security that
    # applies regardless of which grant type is being used.
    dpop_header = request.headers.get("DPoP", "").strip()
    dpop_result = None

    if dpop_header:
        try:
            dpop_result = verify_dpop_proof(
                dpop_header_value = dpop_header,
                expected_htm      = "POST",
                expected_htu      = TOKEN_ENDPOINT_URI,
            )
        except DPoPError as exc:
            return _token_error("invalid_dpop_proof", str(exc))

    # ── Grant dispatch ────────────────────────────────────────────────────────
    if grant_type == "authorization_code":
        return _handle_authorization_code(f, dpop_result)
    elif grant_type == DEVICE_GRANT_TYPE:
        return _handle_device_code(f, dpop_result)
    elif grant_type == "refresh_token":
        return _handle_refresh_token(f, dpop_result)
    else:
        return _token_error("unsupported_grant_type",
                            f"grant_type '{grant_type}' is not supported")


def _build_dpop_extra_claims(dpop_result: dict | None) -> dict:
    """
    Construct the cnf claim dict if DPoP is present.

    RFC 9449 §6.1:
      cnf.jkt = RFC 7638 thumbprint of the DPoP public key
    """
    if dpop_result is None:
        return {}
    return {"cnf": {"jkt": dpop_result["thumbprint"]}}


def _handle_authorization_code(f, dpop_result: dict | None):
    """+ + + Task 7: PKCE code exchange with amr embedding."""
    code          = f.get("code", "")
    redirect_uri  = f.get("redirect_uri", "")
    client_id     = f.get("client_id", "")
    code_verifier = f.get("code_verifier", "")

    if not all([code, redirect_uri, client_id, code_verifier]):
        return _token_error("invalid_request",
                            "code, redirect_uri, client_id, code_verifier required")

    store  = get_auth_code_store()
    record = store.consume_code(code)
    if record is None:
        return _token_error("invalid_grant",
                            "Authorization code invalid, expired, or already used")

    if not secrets.compare_digest(record.client_id.encode(), client_id.encode()):
        return _token_error("invalid_grant", "client_id mismatch")
    if not secrets.compare_digest(record.redirect_uri.encode(), redirect_uri.encode()):
        return _token_error("invalid_grant", "redirect_uri mismatch")

    try:
        verify_pkce_challenge(code_verifier, record.code_challenge, SUPPORTED_METHOD)
    except PKCEVerificationError:
        return _token_error("invalid_grant", "PKCE verification failed")

    # Task 7: Parse amr (Authentication Method Reference) claim.
    # In a real AS this comes from the authentication session (how the user
    # proved their identity). Here we accept it as a mock parameter so tests
    # can simulate password-only vs MFA logins.
    # Format: comma-separated string e.g. "pwd" or "pwd,otp"
    login_methods_raw = f.get("login_methods", AMR_PASSWORD)
    amr = [m.strip() for m in login_methods_raw.split(",") if m.strip()]
    if not amr:
        amr = [AMR_PASSWORD]

    key_pair     = get_server_key_pair()
    extra_claims = _build_dpop_extra_claims(dpop_result)
    extra_claims["amr"] = amr    # embed Authentication Method References

    access_token = issue_access_token(
        key_pair     = key_pair,
        subject      = record.subject,
        audience     = RESOURCE_AUDIENCE,
        permissions  = _scope_to_permissions(record.scope),
        extra_claims = extra_claims,
    )

    # Task 6: Issue Refresh Token — births the Token Family
    rt_store      = get_refresh_store()
    refresh_token = rt_store.issue(
        client_id = client_id,
        subject   = record.subject,
        scope     = record.scope,
    )

    return jsonify({
        "access_token":  access_token,
        "token_type":    "DPoP" if dpop_result else "Bearer",
        "expires_in":    3600,
        "scope":         record.scope,
        "refresh_token": refresh_token,
    })


def _handle_device_code(f, dpop_result: dict | None):
    """+ Task 3: Device code polling, optionally DPoP-bound."""
    device_code = f.get("device_code", "")
    client_id   = f.get("client_id", "")

    if not device_code or not client_id:
        return _token_error("invalid_request",
                            "device_code and client_id are required")

    store  = get_device_store()
    result, record = store.poll(device_code, client_id)

    PollResult = DeviceStore.PollResult

    if result == PollResult.SLOW_DOWN:
        new_interval = store.get_current_interval(device_code)
        return jsonify({
            "error":             "slow_down",
            "error_description": "Polling too fast. Back off and retry.",
            "interval":          new_interval,
        }), 400

    if result == PollResult.AUTHORIZATION_PENDING:
        return _token_error("authorization_pending", "User has not yet authorized")

    if result == PollResult.ACCESS_DENIED:
        return _token_error("access_denied", "User denied the authorization request")

    if result in (PollResult.NOT_FOUND, PollResult.EXPIRED):
        return _token_error("expired_token", "device_code not found or expired")

    assert result == PollResult.APPROVED and record is not None

    key_pair     = get_server_key_pair()
    extra_claims = _build_dpop_extra_claims(dpop_result)
    subject      = record.subject or f"device@{record.client_id}"

    access_token = issue_access_token(
        key_pair     = key_pair,
        subject      = subject,
        audience     = RESOURCE_AUDIENCE,
        permissions  = _scope_to_permissions(record.scope),
        extra_claims = extra_claims,
    )

    # Task 6: Issue Refresh Token — births the Token Family
    rt_store      = get_refresh_store()
    refresh_token = rt_store.issue(
        client_id = record.client_id,
        subject   = subject,
        scope     = record.scope,
    )

    return jsonify({
        "access_token":  access_token,
        "token_type":    "DPoP" if dpop_result else "Bearer",
        "expires_in":    3600,
        "scope":         record.scope,
        "refresh_token": refresh_token,
    })



def _handle_refresh_token(f, dpop_result: dict | None):
    """
    Task 6: Refresh Token grant — single-use rotation with family revocation.

    Security properties:
      1. The old refresh token is atomically CONSUMED and a new one issued
         in the same lock acquisition — no race condition possible.
      2. If the presented token was already CONSUMED (replay / theft detected),
         the ENTIRE family is revoked immediately (nuclear option).
      3. If the family was already revoked, the request is rejected silently.
      4. The new Access Token honours the DPoP header if present — binding
         the refreshed session to the client's current keypair.

    Inputs:
      grant_type     "refresh_token"
      refresh_token  The opaque single-use token from the previous response
      client_id      Must match the client that was issued the token

    Returns:
      access_token, token_type, expires_in, scope, refresh_token (new)
    """
    refresh_token = f.get("refresh_token", "")
    client_id     = f.get("client_id", "")

    if not refresh_token or not client_id:
        return _token_error("invalid_request",
                            "refresh_token and client_id are required")

    rt_store = get_refresh_store()

    try:
        new_rt_record = rt_store.rotate(refresh_token)
    except RefreshTokenConsumed as exc:
        # THREAT DETECTED: already-rotated token re-used → family revoked
        # Return a generic invalid_grant — do not leak security alert details
        # to the (potentially malicious) caller.
        return _token_error(
            "invalid_grant",
            "Refresh token has already been used. Session revoked for security."
        )
    except RefreshTokenRevoked:
        return _token_error(
            "invalid_grant",
            "Refresh token has been revoked. Please re-authenticate."
        )
    except RefreshTokenNotFound:
        return _token_error(
            "invalid_grant",
            "Refresh token not found or has expired."
        )
    except RefreshTokenError as exc:
        return _token_error("invalid_grant", str(exc))

    # constant-time client_id check
    if not secrets.compare_digest(
        new_rt_record.client_id.encode(),
        client_id.encode(),
    ):
        return _token_error("invalid_grant", "client_id mismatch")

    key_pair     = get_server_key_pair()
    extra_claims = _build_dpop_extra_claims(dpop_result)

    access_token = issue_access_token(
        key_pair     = key_pair,
        subject      = new_rt_record.subject,
        audience     = RESOURCE_AUDIENCE,
        permissions  = _scope_to_permissions(new_rt_record.scope),
        extra_claims = extra_claims,
    )

    return jsonify({
        "access_token":  access_token,
        "token_type":    "DPoP" if dpop_result else "Bearer",
        "expires_in":    3600,
        "scope":         new_rt_record.scope,
        "refresh_token": new_rt_record.token,
    })


if __name__ == "__main__":
    app.run(debug=False, port=8000)
