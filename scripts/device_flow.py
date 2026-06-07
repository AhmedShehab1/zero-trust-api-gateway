#!/usr/bin/env python3
"""Device flow demo script

Requests a device session, simulates user approval, then polls /token until
an access_token is returned or a terminal error occurs.

Usage: python scripts/device_flow.py

Requires the auth server to be running at http://127.0.0.1:8000
"""

import http.client
import json
import time

HOST = "127.0.0.1"
PORT = 8000


def post_json(path: str, obj: dict) -> dict:
    conn = http.client.HTTPConnection(HOST, PORT, timeout=10)
    payload = json.dumps(obj)
    headers = {"Content-Type": "application/json"}
    conn.request("POST", path, body=payload, headers=headers)
    resp = conn.getresponse()
    data = resp.read()
    try:
        return json.loads(data)
    except Exception:
        print("Non-JSON response for", path)
        print(data.decode(errors="replace"))
        raise


def main():
    # 1) Request device session
    resp = post_json("/device/authorize", {"client_id": "bank-spa-client", "scope": "openid profile accounts"})
    print("device/authorize ->", json.dumps(resp, indent=2))

    device_code = resp.get("device_code")
    user_code = resp.get("user_code")
    interval = resp.get("interval", 5)
    if not device_code or not user_code:
        print("Failed to obtain device_code/user_code")
        return

    # 2) Simulate user approval
    verify_resp = post_json("/device/verify", {"user_code": user_code, "action": "approve", "subject": "operator-001"})
    print("device/verify ->", json.dumps(verify_resp, indent=2))

    # 3) Poll until token
    while True:
        poll = post_json("/token", {"grant_type": "urn:ietf:params:oauth:grant-type:device_code", "device_code": device_code, "client_id": "bank-spa-client"})
        print("poll ->", json.dumps(poll, indent=2))
        if "access_token" in poll:
            print("Access token received.")
            break
        # authorization_pending or slow_down -> wait
        if poll.get("error") == "authorization_pending":
            time.sleep(interval)
            continue
        if poll.get("error") == "slow_down":
            interval = poll.get("interval", interval + 1)
            time.sleep(interval)
            continue
        # terminal error
        print("Terminal/token error:", poll)
        break

if __name__ == "__main__":
    main()
