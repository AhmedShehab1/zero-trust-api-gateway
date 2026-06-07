# Zero-Trust OAuth 2.1 API Gateway & Authorization Server

An enterprise-grade, security-first implementation of a Zero-Trust API Gateway and Authorization Server. This project is built using Python, Flask, and Cryptography primitives to showcase robust token-binding mechanisms, secure authorization grants, and dynamic policy-driven access controls.

---

## 🔒 Key Security Features

### 1. Sender-Constrained Tokens (RFC 9449 DPoP)
* Binds issued access and refresh tokens to a client-generated cryptographic keypair.
* Mitigates token theft by requiring a valid DPoP proof (transient signed JWT) for both token exchanges and resource requests.
* Implements strict **JWK Injection defense**: verify signatures against the embedded public key *before* parsing claims or generating key thumbprints.
* Enforces canonical **RFC 7638 JWK Thumbprints** using sorted lexicographical parameters and zero whitespace to ensure consistent signature binding.

### 2. Proof Key for Code Exchange (RFC 7636 PKCE)
* Secures the Authorization Code Flow against interception attacks.
* Mandates `S256` code challenge derivation and verification.
* Uses an in-memory thread-safe state store with automatic TTL sweeps to prevent memory bloating from stale codes.

### 3. Device Authorization Grant (RFC 8628)
* Supports input-constrained devices using a user-code and device-code verification flow.
* Implements a secure polling state machine featuring rate-limiting (`slow_down`) back-off controls to manage client requests.

### 4. Refresh Token Rotation (RTR)
* Refresh tokens are strictly single-use.
* Rotating a refresh token issues a brand-new token family descendant.
* If a previously used refresh token is presented again (indicating token replay or theft), the **entire token family is immediately revoked** to block further access.

### 5. Hybrid RBAC & ABAC Policy Engine
* **Role-Based Access Control (RBAC)** checks permissions scopes (e.g. `read:accounts`) at the gate.
* **Attribute-Based Access Control (ABAC)** asserts resource ownership (e.g., matching the token's subject `sub` against the database owner field) to prevent **BOLA / IDOR** vulnerabilities.
* Enforces constant-time assertions (`secrets.compare_digest`) on all sensitive string comparisons to mitigate timing side-channel attacks.

### 6. OIDC Discovery & Step-Up MFA Workflows
* Public OpenID Discovery configuration metadata endpoint (`/.well-known/openid-configuration`) complying with RFC 8414.
* Dynamic **Step-Up Authentication** challenges enforced at the Resource Server. Endpoints can mandate elevated Authentication Method References (AMR) such as OTP, MFA, or hardware keys.

---

## 🏗️ Architecture Layout

```
├── auth_server/
│   ├── app.py             # Authorization Server (OIDC/OAuth 2.1 endpoints)
│   ├── crypto_engine.py   # JWT signing, validation, and ES256 key management
│   ├── device_store.py    # Device flow state store with rate-limiting
│   ├── dpop_engine.py     # DPoP proof signature and thumbprint validation
│   ├── pkce_engine.py     # PKCE verifier and challenge derivation
│   ├── pkce_store.py      # Transient authorization code store
│   ├── refresh_store.py   # Refresh token lifecycle & family revocation
│   ├── replay_cache.py    # In-memory transient cache to prevent DPoP replay
│   └── resource_server.py # Standalone Protected API with RBAC/ABAC middleware
├── scripts/
│   ├── device_flow.py     # CLI client simulating the Device flow polling
│   └── pkce_roundtrip.py  # CLI client simulating the PKCE auth code exchange
├── tests/
│   ├── test_crypto_engine.py
│   ├── test_pkce.py
│   ├── test_device_flow.py
│   ├── test_dpop.py
│   ├── test_resource_server.py
│   ├── test_rbac_abac.py
│   ├── test_refresh_rotation.py
│   └── test_oidc_stepup.py
├── pyproject.toml         # Python packaging and dependencies
└── uv.lock                # Deterministic lockfile
```

---

## 🚀 Getting Started

### Prerequisites
* Python 3.13 or newer
* [uv](https://github.com/astral-sh/uv) (recommended Python package manager)

### Installation
Clone the repository and synchronize the environment:
```bash
# Installs dependencies and configures a local virtualenv
uv sync
```

### Running the Test Suite
A comprehensive security test suite containing 150+ assertions is included to validate the gateway against positive integration flows and negative attack simulations:
```bash
uv run pytest
```

### Simulating Flows
You can run the simulated command-line clients to see token exchanges in action:
```bash
# Simulate PKCE flow
uv run python scripts/pkce_roundtrip.py

# Simulate Device flow polling
uv run python scripts/device_flow.py
```
