"""Who may talk to this server: the machine itself freely, anyone else with the access token.

The token arrives once as ?token= and is swapped for a cookie, because the pages reach the server
through things that cannot carry a header: <video src>, export links, the subtitle websocket.
"""

from __future__ import annotations

import functools
import hmac
import ipaddress
import secrets
import socket
from urllib.parse import parse_qsl, quote, urlencode, urlsplit

from starlette.requests import HTTPConnection
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse

from . import config

TOKEN_PATH = config.ROOT / "access_token.txt"
COOKIE = "polyminutes_token"
COOKIE_SECONDS = 365 * 24 * 3600

LOGIN = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>PolyMinutes</title><body style="font:18px system-ui;max-width:26rem;margin:20vh auto;padding:0 1rem">
<h1>PolyMinutes</h1><form><label for="token">存取權杖 / Access token / Mã truy cập</label>
<input id="token" name="token" type="password" required autofocus style="width:100%;font:inherit;margin:.5rem 0">
<button style="font:inherit">OK</button></form>"""
WRONG = '<p role="alert" style="color:#b00020">權杖不正確 / Wrong token / Mã không đúng</p>'


@functools.cache
def token() -> str:
    """Kept across restarts so a phone stays signed in; delete the file and restart to revoke."""
    saved = TOKEN_PATH.read_text(encoding="utf-8").strip() if TOKEN_PATH.is_file() else ""
    if not saved:
        saved = secrets.token_urlsafe(24)
        TOKEN_PATH.write_text(saved, encoding="utf-8")
    return saved


def _is_loopback(host: str | None) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host or "").is_loopback
    except ValueError:
        return False


def _hostname(url: str) -> str | None:
    try:
        return urlsplit(url).hostname
    except ValueError:
        return None


def _is_local(conn: HTTPConnection) -> bool:
    """The address alone is not enough: any website open in this machine's browser also connects
    from 127.0.0.1. Its Origin, or the Host it was rebound through, is what gives it away."""
    origin = conn.headers.get("origin")
    return (_is_loopback(conn.client.host if conn.client else None)
            and _is_loopback(_hostname("//" + conn.headers.get("host", "")))
            and (origin is None or _is_loopback(_hostname(origin))))


def _matches(given: str | None) -> bool:
    return hmac.compare_digest((given or "").encode(), token().encode())


class Gate:
    """Plain ASGI rather than BaseHTTPMiddleware, which never sees websockets."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        conn = HTTPConnection(scope)
        # A signed-in device opening the shared link again still goes through the redirect below.
        signed_in = (_matches(conn.cookies.get(COOKIE))
                     and not _matches(conn.query_params.get("token")))
        if _is_local(conn) or signed_in:
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            await receive()
            return await send({"type": "websocket.close", "code": 1008})
        await self._sign_in(conn)(scope, receive, send)

    @staticmethod
    def _sign_in(conn: HTTPConnection):
        path = conn.scope["path"]
        if conn.scope["method"] == "GET" and _matches(conn.query_params.get("token")):
            # Redirected so the token does not stay in the address bar or the history. One leading
            # slash and quoted: "//host" and "/\\host" both send a browser to another site.
            rest = urlencode([(k, v) for k, v in parse_qsl(conn.scope["query_string"].decode("latin-1"))
                              if k != "token"])
            response = RedirectResponse("/" + quote(path.lstrip("/")) + (f"?{rest}" if rest else ""), 303)
            response.set_cookie(COOKIE, token(), max_age=COOKIE_SECONDS, httponly=True, samesite="lax")
            return response
        if path.startswith("/api/"):
            return JSONResponse({"detail": "access token required"}, 401)
        return HTMLResponse(LOGIN + (WRONG if "token" in conn.query_params else ""), 401)


def lan_url(port: int) -> str:
    """The address to hand to other people, token included."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))  # sends nothing; asks the OS which address it would use
            host = s.getsockname()[0]
        except OSError:
            host = "127.0.0.1"
    return f"http://{host}:{port}/?token={token()}"
