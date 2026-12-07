"""HTTP client for the Pi edge service (src/edge/app.py) - standard library only."""

import json
import urllib.error
import urllib.request


class PiUnavailable(Exception):
    """The Pi did not answer (off, other network, wrong address)."""


class PiClient:
    def __init__(self, url, timeout=4.0):
        self.url = url.rstrip("/")
        self.timeout = float(timeout)

    @property
    def stream_url(self):
        return f"{self.url}/stream.mjpg"

    def _call(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"} if data else {})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:  # 4xx / 5xx with a JSON message
            try:
                return e.code, json.loads(e.read() or b"{}")
            except ValueError:
                return e.code, {"message": str(e)}
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise PiUnavailable(f"{self.url}: {getattr(e, 'reason', e)}") from e

    def device_key(self):
        status, body = self._call("GET", "/device-key")
        if status != 200:
            raise PiUnavailable(f"/device-key answered {status}")
        return body

    def start_attempt(self, session_id, nonce, user_id=None):
        """(http status, body): 202 {"attempt_id"} | 404 unknown user | 409 busy | 423 locked | 503."""
        return self._call("POST", "/attempt", {"session_id": session_id, "nonce": nonce, "user_id": user_id})

    def result(self, attempt_id):
        """(http status, body): 200 signed result | 202 still running | 404 unknown."""
        return self._call("GET", f"/result/{attempt_id}")

    def status(self):
        return self._call("GET", "/status")[1]
