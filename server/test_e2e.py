"""End-to-end checks over the HTTP API with a stubbed translator.

Run: python -m server.test_e2e

Real audio and a real Claude key are not available here, so the translator is replaced by a stub
and the pipeline is fed a recorded wav. What this proves is the wiring: capture control, the
store, the WebSocket fan-out, and that a `line` event followed by an `update` event rewrites the
subtitle in place rather than appending a duplicate.

The checks themselves live in the `test_e2e_*` modules and the fixtures in `e2e_support`; this
file is the runner. Every check runs against one temp directory and one store, in one alphabetical
order across all modules — the same order they ran in when they shared a namespace, because
several of them read what an earlier one wrote.
"""

from __future__ import annotations

import contextlib
import logging
import sys
import tempfile
from pathlib import Path
from typing import Callable

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from . import access, jobs, main
from . import test_e2e_api, test_e2e_ask, test_e2e_asr, test_e2e_pipeline, test_e2e_refine
from . import test_e2e_retry, test_e2e_sessions
from .e2e_support import isolate, wait_for

MODULES = (test_e2e_api, test_e2e_ask, test_e2e_asr, test_e2e_pipeline, test_e2e_refine,
           test_e2e_retry, test_e2e_sessions)


def client_at(address: str, server: str = "127.0.0.1") -> TestClient:
    """A client connecting from `address`; this TestClient has no parameter for it, and it opens
    every websocket as "testserver" whatever base_url says."""
    async def app(scope, receive, send):
        if scope["type"] != "lifespan":
            headers = [(k, server.encode() if v == b"testserver" else v) for k, v in scope["headers"]]
            scope = {**scope, "client": (address, 50000), "headers": headers}
        await main.app(scope, receive, send)
    return TestClient(app, base_url=f"http://{server}:8010", follow_redirects=False)


def lan_client() -> TestClient:
    return client_at("192.168.1.50", "192.168.1.10")


def test_access_lan_needs_the_token(client: TestClient) -> None:
    lan = lan_client()
    assert lan.get("/api/sessions").status_code == 401
    assert lan.post("/api/recording/stop").status_code == 401
    page = lan.get("/")
    assert page.status_code == 401 and 'name="token"' in page.text
    assert access.WRONG not in page.text
    wrong = lan.get("/?token=wrong")
    assert wrong.status_code == 401 and access.WRONG in wrong.text
    assert lan.get("/", params={"token": "錯"}).status_code == 401
    with contextlib.suppress(WebSocketDisconnect):
        with lan.websocket_connect("/ws/live"):
            raise AssertionError("a websocket opened without the token")

    r = lan.get("/live", params={"token": access.token(), "a": "1"})
    assert r.status_code == 303 and r.headers["location"] == "/live?a=1", r.headers
    assert "httponly" in r.headers["set-cookie"].lower()
    assert lan.get("/api/sessions").status_code == 200
    again = lan.get("/", params={"token": access.token()})
    assert again.status_code == 303, "the token stayed in a signed-in device's address bar"
    cookie = {"cookie": f"{access.COOKIE}={access.token()}"}
    with lan.websocket_connect("/ws/live", headers=cookie) as ws:
        assert ws.receive_json()["type"] == "config"

    for path in ("//evil.example/", "/%5Cevil.example"):
        target = lan_client().get(
            f"http://192.168.1.10:8010{path}", params={"token": access.token()}).headers["location"]
        assert not target.startswith(("//", "/\\")), target


def test_access_other_websites_are_not_the_local_machine(client: TestClient) -> None:
    assert client.get("/api/sessions").status_code == 200
    assert client.get("/api/sessions", headers={"Origin": "http://localhost:2886"}).status_code == 200
    for headers in ({"Origin": "https://evil.example"}, {"Origin": "null"}, {"Host": "evil.example"}):
        assert client.get("/api/sessions", headers=headers).status_code == 401, headers


def test_access_spa_stays_inside_dist(tmp: Path) -> None:
    # Mostly the function rather than the route: the route exists only once the dashboard is built,
    # which CI's server job never does.
    routed = main.DIST.is_dir()
    secret, dist, real = tmp / "secret.txt", tmp / "site" / "dist", main.DIST
    dist.mkdir(parents=True)
    for f in (secret, dist / "index.html", dist / "icon.txt"):
        f.write_text("x")
    main.DIST = dist
    try:
        for path in ("", "live", "../../secret.txt", "a/../../../secret.txt", secret.as_posix()):
            assert main._page_file(path).name == "index.html", path
        assert main._page_file("icon.txt").name == "icon.txt"
        if routed:
            secret.write_text("SECRET")
            assert client_at("127.0.0.1").get("/..%2f..%2fsecret.txt").text == "x"
    finally:
        main.DIST = real


def test_access_token_stays_out_of_the_log(client: TestClient) -> None:
    record = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '%s - "%s %s HTTP/%s" %d',
                               ("1.2.3.4:5", "GET", "/live?a=1&token=abc-_9&b=2", "1.1", 303), None)
    assert main._hide_token in logging.getLogger("uvicorn.access").filters
    main._hide_token(record)
    assert record.getMessage() == '1.2.3.4:5 - "GET /live?a=1&token=***&b=2 HTTP/1.1" 303'


def test_access_import_reads_only_media(tmp: Path) -> None:
    client = client_at("127.0.0.1")
    plain, disguised = tmp / "keys.json", tmp / "keys.mp4"
    for f in (plain, disguised):
        f.write_text("SECRET")
    r = client.post("/api/sessions/import-url", json={"url": str(plain)})
    assert r.status_code == 400, r.text
    r = client.post("/api/sessions/import-url", json={"url": str(disguised)})
    session_id = r.json()["id"]
    assert wait_for(lambda: (jobs.state(session_id) or {}).get("state") == "failed")
    assert client.get(f"/api/sessions/{session_id}/video").status_code == 404
    # Later checks look at the newest session and at the recordings folder.
    assert client.delete(f"/api/sessions/{session_id}").status_code == 200


def collect() -> list[tuple[str, Callable]]:
    """Every check in every module, in one global alphabetical order.

    Sorted across modules rather than within them: that is the order these ran in as one file, and
    the checks are not independent — they share a store, so one that seeds a session is relied on
    by a later one that reads it.
    """
    found: dict[str, Callable] = {}
    for module in (*MODULES, sys.modules[__name__]):
        for name, fn in vars(module).items():
            if not name.startswith("test_") or not callable(fn):
                continue
            if name in found:
                raise AssertionError(f"two checks named {name}; one would shadow the other")
            found[name] = fn
    return sorted(found.items())


def main_() -> None:
    checks = collect()
    # ignore_cleanup_errors: SQLite on Windows keeps a handle briefly after close, and a failed
    # rmtree must not mask a passing run.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        tmp = Path(tmpdir)
        isolate(tmp)
        access.TOKEN_PATH = tmp / "access_token.txt"

        with client_at("127.0.0.1") as client:
            for name, fn in checks:
                fn(tmp) if "tmp" in fn.__code__.co_varnames[: fn.__code__.co_argcount] else fn(client)
                print(f"ok  {name}")

        main.store.close()
    # Counted, not just "all passed": a check that stops being collected — a module dropped from
    # MODULES, a rename that loses the test_ prefix — is otherwise a silently shorter green run.
    print(f"\nall {len(checks)} e2e checks passed")


if __name__ == "__main__":
    main_()
