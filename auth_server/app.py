from __future__ import annotations
import secrets
import urllib.parse
from flask import Flask, jsonify, redirect, request
from auth_server.crypto_engine import get_server_key_pair, issue_access_token, validate_access_token, TokenValidationError, ISSUER
from auth_server.pkce_store import get_auth_code_store
from auth_server.pkce_engine import verify_pkce_challenge, PKCEVerificationError, SUPPORTED_METHOD

app = Flask(__name__)
RESOURCE_AUDIENCE = "https://api.bank.example"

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

@app.post("/token")
def token():
    if request.content_type and "json" in request.content_type:
        f = request.get_json(force=True, silent=True) or {}
    else:
        f = request.form
    grant_type = f.get("grant_type", "")
    if grant_type == "authorization_code":
        return _handle_authorization_code(f)
    else:
        return _token_error("unsupported_grant_type", f"grant_type '{grant_type}' is not supported")

def _handle_authorization_code(f):
    code          = f.get("code", "")
    redirect_uri  = f.get("redirect_uri", "")
    client_id     = f.get("client_id", "")
    code_verifier = f.get("code_verifier", "")

    if not all([code, redirect_uri, client_id, code_verifier]):
        return _token_error("invalid_request", "code, redirect_uri, client_id, code_verifier required")

    store  = get_auth_code_store()
    record = store.consume_code(code)
    if record is None:
        return _token_error("invalid_grant", "Authorization code invalid, expired, or already used")

    if not secrets.compare_digest(record.client_id.encode(), client_id.encode()):
        return _token_error("invalid_grant", "client_id mismatch")
    if not secrets.compare_digest(record.redirect_uri.encode(), redirect_uri.encode()):
        return _token_error("invalid_grant", "redirect_uri mismatch")

    try:
        verify_pkce_challenge(code_verifier, record.code_challenge, SUPPORTED_METHOD)
    except PKCEVerificationError:
        return _token_error("invalid_grant", "PKCE verification failed")

    login_methods_raw = f.get("login_methods", "pwd")
    amr = [m.strip() for m in login_methods_raw.split(",") if m.strip()]
    if not amr:
        amr = ["pwd"]
    key_pair     = get_server_key_pair()
    access_token = issue_access_token(
        key_pair     = key_pair,
        subject      = record.subject,
        audience     = RESOURCE_AUDIENCE,
        permissions  = _scope_to_permissions(record.scope),
        extra_claims = {"amr": amr},
    )
    return jsonify({
        "access_token":  access_token,
        "token_type":    "Bearer",
        "expires_in":    3600,
        "scope":         record.scope,
    })

if __name__ == "__main__":
    app.run(debug=False, port=8000)
