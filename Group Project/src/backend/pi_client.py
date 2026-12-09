"""HTTP client for the Pi edge service (src/edge/app.py) - standard library only."""

import json
import urllib.error
import urllib.request


class PiUnavailable(Exception):
    """The Pi did not answer (off, other network, wrong address)."""


class PiClient:
    def __init__(self, url, timeout=4.0, admin_token=None):
        self.url = url.rstrip("/")
        self.timeout = float(timeout)
        self.admin_token = admin_token  # sent to /register and DELETE /users when the Pi has ASL_ADMIN_TOKEN set

    @property
    def stream_url(self):
        return f"{self.url}/stream.mjpg"

    def _call(self, method, path, body=None, admin=False):
        data = None if body is None else json.dumps(body).encode()
        headers = {"Content-Type": "application/json"} if data else {}
        if admin and self.admin_token:
            headers["X-Admin-Token"] = self.admin_token
        req = urllib.request.Request(self.url + path, data=data, method=method, headers=headers)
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

    def start_register(self, session_id, nonce, user_id, display_name=None, mode="new", keep_photo=False):
        """Face registration with liveness on the Pi (the person agreed on the web page).
        (http status, body): 202 {"attempt_id"} | 400 | 401 admin token | 404 | 409 | 503."""
        return self._call("POST", "/register", {"session_id": session_id, "nonce": nonce, "user_id": user_id,
                                                "display_name": display_name, "consent": True, "mode": mode,
                                                "keep_photo": bool(keep_photo)}, admin=True)

    def list_users(self):
        """(http status, body): 200 {"users": [...]} with samples, last login and photo consent per face."""
        return self._call("GET", "/users", admin=True)

    def user_detail(self, user_id):
        """(http status, body): 200 {"user", "samples": [{template_id, created_at, quality, photo}], "events"}."""
        from urllib.parse import quote

        return self._call("GET", f"/users/{quote(user_id, safe='')}", admin=True)

    def delete_sample(self, user_id, template_id):
        from urllib.parse import quote

        return self._call("DELETE", f"/users/{quote(user_id, safe='')}/templates/{quote(template_id, safe='')}",
                          admin=True)

    def set_photo_consent(self, user_id, consent):
        """False withdraws the consent and deletes the person's sample photos on the Pi."""
        from urllib.parse import quote

        return self._call("PATCH", f"/users/{quote(user_id, safe='')}", {"photo_consent": bool(consent)}, admin=True)

    def rename_user(self, user_id, display_name):
        """Set the name the Pi shows for a registered face: (http status, body), 200 or 404."""
        from urllib.parse import quote

        return self._call("PATCH", f"/users/{quote(user_id, safe='')}", {"display_name": display_name}, admin=True)

    def delete_user(self, user_id):
        """Delete a registered face and its consent record on the Pi: (http status, body), 200 or 404."""
        from urllib.parse import quote

        return self._call("DELETE", f"/users/{quote(user_id, safe='')}", admin=True)

    def unlock_user(self, user_id):
        """Clear the device lockout of one face (3 rejected checks in a row): (http status, body),
        200 {"unlocked", "was_locked"} or 404."""
        from urllib.parse import quote

        return self._call("DELETE", f"/users/{quote(user_id, safe='')}/lock", admin=True)

    def result(self, attempt_id):
        """(http status, body): 200 signed result | 202 still running | 404 unknown."""
        return self._call("GET", f"/result/{attempt_id}")

    def status(self):
        return self._call("GET", "/status")[1]
