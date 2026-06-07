from __future__ import annotations
import secrets
import urllib.parse
from flask import Flask, jsonify, redirect, request
from auth_server.crypto_engine import get_server_key_pair, issue_access_token, validate_access_token, TokenValidationError, ISSUER

app = Flask(__name__)
RESOURCE_AUDIENCE = "https://api.bank.example"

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

if __name__ == "__main__":
    app.run(debug=False, port=8000)
