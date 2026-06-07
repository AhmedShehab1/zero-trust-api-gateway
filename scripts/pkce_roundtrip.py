#!/usr/bin/env python3
"""PKCE round-trip script

Generates a code_verifier and code_challenge, hits /authorize (no redirect follow),
extracts the code from the Location header, and immediately exchanges it at /token.

Usage: python scripts/pkce_roundtrip.py

Requires the auth server to be running at http://127.0.0.1:8000
"""

import http.client
import urllib.parse
import secrets
import base64
import hashlib
import json
import sys

HOST = "127.0.0.1"
PORT = 8000


def b64url_no_pad(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def gen_pkce():
    verifier = b64url_no_pad(secrets.token_bytes(32))
    challenge = b64url_no_pad(hashlib.sha256(verifier.encode()).digest())
    return verifier, challenge


def get_authorize_code(challenge: str) -> str:
    params = {
        "response_type": "code",
        "client_id": "bank-spa-client",
        "redirect_uri": "bankapp://callback",
        "state": "state123",
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }
    path = "/authorize?" + urllib.parse.urlencode(params)
    conn = http.client.HTTPConnection(HOST, PORT, timeout=10)
    conn.request("GET", path)
    resp = conn.getresponse()
    body = resp.read()
    if resp.status not in (301, 302):
        print(f"Unexpected /authorize status: {resp.status}")
        print(body.decode(errors="replace"))
        sys.exit(2)
    loc = resp.getheader("Location")
    if not loc:
        print("No Location header returned")
        sys.exit(2)
    parsed = urllib.parse.urlparse(loc)
    qs = urllib.parse.parse_qs(parsed.query)
    code = qs.get("code", [None])[0]
    if not code:
        print("No code in Location header")
        sys.exit(2)
    return code


def exchange_code(code: str, verifier: str) -> dict:
    conn = http.client.HTTPConnection(HOST, PORT, timeout=10)
    payload = json.dumps({
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": "bankapp://callback",
        "client_id": "bank-spa-client",
        "code_verifier": verifier,
    })
    headers = {"Content-Type": "application/json"}
    conn.request("POST", "/token", body=payload, headers=headers)
    resp = conn.getresponse()
    data = resp.read()
    try:
        return json.loads(data)
    except Exception:
        print("Failed to parse JSON response:")
        print(data.decode(errors="replace"))
        raise


def main():
    verifier, challenge = gen_pkce()
    print("code_verifier:", verifier)
    print("code_challenge:", challenge)

    code = get_authorize_code(challenge)
    print("authorization_code:", code)

    token_resp = exchange_code(code, verifier)
    print(json.dumps(token_resp, indent=2))


if __name__ == "__main__":
    main()
