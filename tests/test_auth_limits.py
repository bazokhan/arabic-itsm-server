"""Smoke checks for auth, tokens, rate limits, admin guard and idle unload.
Run: pytest -q tests  (no torch/models needed — a fake model is injected)."""
import os
import tempfile
import time

os.environ["DB_PATH"] = os.path.join(tempfile.mkdtemp(), "t.db")
os.environ["COOKIE_SECURE"] = "0"
os.environ["HF_MODEL_REPOS"] = ""
os.environ["MODEL_DIRS"] = tempfile.mkdtemp()
os.environ["ADMIN_EMAIL"] = "admin@example.com"
os.environ["TURNSTILE_SECRET"] = ""

from fastapi.testclient import TestClient  # noqa: E402

import app.main as m  # noqa: E402
from app import limits  # noqa: E402


class FakeModel:
    tasks = ["l1"]

    def predict(self, title, desc):
        return {"latency_ms": 1.0, "l1": {"label": "Network", "confidence": 0.9, "top3": []}}


def _client():
    c = TestClient(m.app)
    c.__enter__()
    m._profiles["fake"] = {"id": "fake", "name": "fake", "path": "x", "hf_repo": None}
    m._models["fake"] = FakeModel()
    m._last_used["fake"] = time.time()
    limits.reset_all()
    return c


TICKET = {"title_ar": "مشكلة في الشبكة"}


def test_anonymous_rate_limit():
    c = _client()
    for _ in range(3):
        assert c.post("/api/classify?model_id=fake", json=TICKET).status_code == 200
    r = c.post("/api/classify?model_id=fake", json=TICKET)
    assert r.status_code == 429 and "retry-after" in r.headers


def test_honeypot_and_input_limits():
    c = _client()
    assert c.post("/api/classify?model_id=fake", json={**TICKET, "website": "x"}).status_code == 400
    assert c.post("/api/classify?model_id=fake", json={"title_ar": "a" * 301}).status_code == 422


def test_register_login_token_flow(monkeypatch):
    c = _client()
    r = c.post("/api/auth/register", json={"email": "u@example.com", "password": "password1"})
    assert r.status_code == 200, r.text
    assert c.get("/api/config").json()["user"]["email"] == "u@example.com"
    # non-admin cannot reach admin APIs
    assert c.get("/api/export/sql").status_code == 403
    assert c.post("/api/models/fake/unload").status_code == 403

    tok = c.post("/api/tokens", json={"name": "ci"}).json()["token"]
    anon = TestClient(m.app)
    for _ in range(5):  # beyond anonymous per-minute limit
        assert anon.post("/api/classify?model_id=fake", json=TICKET,
                         headers={"Authorization": f"Bearer {tok}"}).status_code == 200
    assert anon.post("/api/classify", json=TICKET,
                     headers={"Authorization": "Bearer itsm_bad"}).status_code == 401

    # expire the token → 401
    conn = m.auth.get_connection()
    conn.execute("UPDATE api_tokens SET expires_at=0")
    conn.commit()
    conn.close()
    assert anon.post("/api/classify?model_id=fake", json=TICKET,
                     headers={"Authorization": f"Bearer {tok}"}).status_code == 401

    # logout → anonymous again
    c.post("/api/auth/logout")
    assert c.get("/api/config").json()["user"] is None


def test_forgot_and_reset_once(monkeypatch):
    c = _client()
    sent = {}
    monkeypatch.setattr(m, "send_password_reset", lambda to, link: sent.update(to=to, link=link))
    c.post("/api/auth/register", json={"email": "r@example.com", "password": "password1"})
    assert c.post("/api/auth/forgot", json={"email": "nobody@example.com"}).status_code == 200
    assert "link" not in sent
    c.post("/api/auth/forgot", json={"email": "r@example.com"})
    token = sent["link"].split("token=")[1]
    assert c.post("/api/auth/reset", json={"token": token, "password": "newpassword"}).status_code == 200
    assert c.post("/api/auth/reset", json={"token": token, "password": "again12345"}).status_code == 400
    assert c.post("/api/auth/login", json={"email": "r@example.com", "password": "newpassword"}).status_code == 200


def test_admin_seeded_and_can_unload():
    c = _client()
    admin = m.auth.get_user_by_email("admin@example.com")
    assert admin is not None
    m.auth.set_password(admin["id"], "adminpass1")
    assert c.post("/api/auth/login", json={"email": "admin@example.com", "password": "adminpass1"}).status_code == 200
    assert c.get("/api/stats").status_code == 200
    assert c.post("/api/models/fake/unload").json()["message"] == "Model unloaded"


def test_idle_reaper_and_cold_model_503(monkeypatch):
    c = _client()
    m._last_used["fake"] = time.time() - 10_000
    m._reap_idle_models()
    assert "fake" not in m._models
    monkeypatch.setattr(m, "_start_load", lambda mid: None)  # don't actually load
    r = c.post("/api/classify?model_id=fake", json=TICKET)
    assert r.status_code == 503 and r.headers["retry-after"] == "5"
