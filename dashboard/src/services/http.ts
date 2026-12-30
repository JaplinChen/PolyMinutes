// API Service Layer for PolyMinutes Dashboard
// No auth header: this machine needs none, and other devices carry the access token as a cookie
// (server/access.py).

import { warnIfInsecureHttpUrl } from '../utils/urlSecurity.ts';

// Same-origin '/api' by default. Set VITE_API_URL to an API ORIGIN (e.g. http://localhost:8010)
// when the dashboard dev server and the Python service run on different ports.
//
// `env?.` because Vite defines `import.meta.env` and plain Node does not: this module runs under
// `node --test` too, where the bare property read threw at import time and took down any test that
// touched the service layer, whatever it was actually asserting.
const API_ORIGIN = (import.meta.env?.VITE_API_URL ?? '').replace(/\/+$/, '');
export const API_BASE_URL = `${API_ORIGIN}/api`;

/** The detail the server's SPA guard puts on a 404 for an /api path it has no route for. Lets a
 *  caller tell "this build does not have that endpoint" from "that endpoint says no" — the same
 *  status code, opposite problems. Must match server/main.py's NO_SUCH_ENDPOINT. */
export const NO_SUCH_ENDPOINT = 'no such endpoint in this build';
if (API_ORIGIN) warnIfInsecureHttpUrl(API_ORIGIN, 'VITE_API_URL');

export async function request<T>(endpoint: string, options: RequestInit = {}): Promise<T> {
  const isFormData = options.body instanceof FormData;
  const headers: HeadersInit = {
    ...(isFormData ? {} : { 'Content-Type': 'application/json' }),
    ...options.headers,
  };

  const response = await fetch(`${API_BASE_URL}${endpoint}`, { ...options, headers });

  if (!response.ok) {
    // The token was revoked under an open page; the server answers a reload with its sign-in form.
    // Not in dev, where Vite would answer with this same page and loop.
    if (response.status === 401 && import.meta.env?.PROD) window.location.reload();
    // On a non-JSON body fall through to `HTTP <status>` rather than statusText: the status code is
    // what the toast connection-lost de-dup matches on, and statusText is empty over HTTP/2 anyway.
    const error = await response.json().catch(() => ({}));
    // FastAPI puts the message on `detail` (HTTPException); `message` is only for anything that isn't
    // FastAPI. Reading `detail` first is what lets a toast show the real reason instead of "HTTP 400".
    // A 422 validation error carries `detail` as a list of {loc, msg, ...}; stringified it read
    // "[object Object]".
    const detail = Array.isArray(error.detail)
      ? error.detail.map((item: { msg?: string }) => item?.msg).filter(Boolean).join('; ')
      : error.detail;
    const err = new Error(detail || error.message || `HTTP ${response.status}`) as Error & { status?: number };
    err.status = response.status;
    throw err;
  }

  if (response.status === 204) {
    return undefined as T;
  }

  return response.json();
}
