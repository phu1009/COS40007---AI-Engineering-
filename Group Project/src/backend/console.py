"""Administration on the backend (/admin): accounts, the faces on the Pi and their sample photos in one
place. Only signed-in accounts with the role "admin" can use it - they signed in with password + face like
everyone else; the Pi's admin token stays on the backend and never reaches the browser.

Every change is written to the audit log as admin_* with the administrator's user name.
"""

import time

from . import security as S
from .pi_client import PiUnavailable
from .service import USERNAME

ROLES = ("user", "admin")


class AdminConsole:
    def __init__(self, svc):
        self.svc, self.store, self.pi = svc, svc.store, svc.pi

    # --- who may ---------------------------------------------------------------------------------
    def admin(self, token):
        """(session, None) for an administrator, else (None, (status, body))."""
        s = self.svc.session(token)
        if s is None:
            return None, (401, {"message": "Sign in first."})
        if s.get("role") != "admin":
            return None, (403, {"message": "This page is for administrators."})
        return s, None

    def _faces(self):
        """({face_id: face}, error text or None) from the Pi."""
        try:
            status, body = self.pi.list_users()
        except PiUnavailable as e:
            return {}, f"device not reachable ({e})"
        if status != 200:
            return {}, body.get("message") or f"device answered {status}"
        return {u["user_id"]: u for u in body.get("users", [])}, None

    def _audit(self, s, event, target=None, **detail):
        self.store.audit(event, target, by=s["username"], **detail)

    # --- read --------------------------------------------------------------------------------------
    def overview(self, token):
        s, err = self.admin(token)
        if err:
            return err
        faces, face_err = self._faces()
        last = self.store.last_sign_ins()
        now = time.time()
        accounts, linked = [], set()
        for a in self.store.accounts():
            f = faces.get(a["face_user_id"]) if a["face_user_id"] else None
            if a["face_user_id"]:
                linked.add(a["face_user_id"])
            face_lock = float((f or {}).get("locked_for_s") or 0)
            accounts.append({**a, "last_sign_in": last.get(a["username"]), "locked": a["locked_until"] > now,
                             "face_locked": face_lock > 0, "face_locked_for_s": face_lock,
                             "face": None if f is None else {k: f.get(k) for k in
                                                             ("templates", "photo_consent", "last_login_at",
                                                              "created_at")},
                             "face_missing": bool(a["face_user_id"]) and not face_err and f is None})
        unlinked = [f for fid, f in faces.items() if fid not in linked]
        dev = self.store.device()
        try:
            st = self.pi.status()
            device = {"reachable": True, "model": st.get("model_version"), "config": st.get("config_version"),
                      "challenge": st.get("challenge_enabled"), "camera_on": st.get("camera_on"),
                      "mode": st.get("view_mode"), "fps": st.get("fps"), "throttled": st.get("throttled")}
        except PiUnavailable:
            device = {"reachable": False}
        device.update(device_id=dev["device_id"] if dev else None, key_id=dev["key_id"] if dev else None,
                      url=self.pi.url, faces_error=face_err)
        return 200, {"me": s["username"], "device": device, "accounts": accounts, "unlinked": unlinked,
                     "counts": {"accounts": len(accounts), "admins": sum(a["role"] == "admin" for a in accounts),
                                "faces": len(faces), "unlinked": len(unlinked),
                                "locked": sum(a["locked"] for a in accounts),
                                "face_locked": sum(1 for f in faces.values() if (f.get("locked_for_s") or 0) > 0),
                                "photos": sum(1 for f in faces.values() if f.get("photo_consent"))},
                     "audit": self.store.audit_log(None, 60)}

    def face(self, token, face_id):
        """One face on the Pi with its samples and photos (for an account or an unlinked face)."""
        s, err = self.admin(token)
        if err:
            return err
        try:
            status, body = self.pi.user_detail(face_id)
        except PiUnavailable:
            return 503, {"message": "The device is not reachable."}
        if status == 200:
            self._audit(s, "admin_viewed_face", None, face_user_id=face_id, photos=sum(
                1 for x in body.get("samples", []) if x.get("photo")))
        return status, body

    def account(self, token, username):
        s, err = self.admin(token)
        if err:
            return err
        acc = self.store.account(username)
        if acc is None:
            return 404, {"message": "No such account."}
        acc = {k: v for k, v in acc.items() if k != "password_hash"}
        return 200, {"account": acc, "activity": self.store.audit_log(username, 25)}

    # --- account actions -----------------------------------------------------------------------------
    def unlock(self, token, username):
        s, err = self.admin(token)
        if err:
            return err
        if not self.store.account(username):
            return 404, {"message": "No such account."}
        self.store.update_account(username, failed_passwords=0, locked_until=0)
        self._audit(s, "admin_unlocked", username)
        return 200, {"message": f"{username} unlocked."}

    def unlock_face(self, token, face_id):
        """Clear the Pi's lockout of one face (3 rejected face checks in a row) before the 5 minutes end -
        for a genuine user an administrator has spoken to, never because a login 'should' have passed."""
        s, err = self.admin(token)
        if err:
            return err
        status, body = self._pi(self.pi.unlock_user, face_id)
        if status == 200:
            self._audit(s, "admin_unlocked_face", self._owner(face_id), face_user_id=face_id,
                        was_locked=body.get("was_locked"))
            return 200, {"message": "Face check unlocked on the device." if body.get("was_locked")
                         else "This face was not locked; its failure count was reset."}
        return status, {"message": body.get("message") or f"device answered {status}"}

    def set_role(self, token, username, role):
        s, err = self.admin(token)
        if err:
            return err
        if role not in ROLES:
            return 400, {"message": f"role must be one of {ROLES}"}
        if username == s["username"]:
            return 409, {"message": "You cannot change your own role."}
        if not self.store.account(username):
            return 404, {"message": "No such account."}
        self.store.update_account(username, role=role)
        self._audit(s, "admin_role", username, role=role)
        return 200, {"message": f"{username} is now {role}."}

    def reset_password(self, token, username, new):
        s, err = self.admin(token)
        if err:
            return err
        if not self.store.account(username):
            return 404, {"message": "No such account."}
        if not new or len(new) < 8 or new.lower() == username:
            return 400, {"message": "Temporary password: at least 8 characters, not the user name."}
        self.store.update_account(username, password_hash=S.hash_password(new), failed_passwords=0, locked_until=0)
        self._end_sessions(username)
        self._audit(s, "admin_password_reset", username)
        return 200, {"message": f"New password set for {username}; give it to them in person."}

    def delete_account(self, token, username):
        s, err = self.admin(token)
        if err:
            return err
        if username == s["username"]:
            return 409, {"message": "Delete your own account from your account page."}
        acc = self.store.account(username)
        if acc is None:
            return 404, {"message": "No such account."}
        if acc["face_user_id"] and not self.svc._delete_face(acc["face_user_id"]):
            return 503, {"message": "The face data on the device could not be deleted. Nothing was deleted."}
        self.store.delete_account(username)
        self._end_sessions(username)
        self._audit(s, "admin_deleted_account", username, face_user_id=acc["face_user_id"])
        return 200, {"message": f"{username} and their face data were deleted."}

    def _end_sessions(self, username):
        with self.svc.lock:
            for k in [k for k, v in self.svc.sessions.items() if v["username"] == username]:
                del self.svc.sessions[k]

    # --- face actions ------------------------------------------------------------------------------
    def _pi(self, call, *args):
        try:
            return call(*args)
        except PiUnavailable:
            return 503, {"message": "The device is not reachable."}

    def delete_sample(self, token, face_id, template_id):
        s, err = self.admin(token)
        if err:
            return err
        status, body = self._pi(self.pi.delete_sample, face_id, template_id)
        if status == 200:
            self._audit(s, "admin_deleted_sample", self._owner(face_id), face_user_id=face_id, template_id=template_id)
            return 200, {"message": "Sample deleted."}
        return status, {"message": body.get("message") or f"device answered {status}"}

    def delete_photos(self, token, face_id):
        s, err = self.admin(token)
        if err:
            return err
        status, body = self._pi(self.pi.set_photo_consent, face_id, False)
        if status == 200:
            self._audit(s, "admin_deleted_photos", self._owner(face_id), face_user_id=face_id)
            return 200, {"message": "Photos deleted; the face templates stay."}
        return status, {"message": body.get("message") or f"device answered {status}"}

    def delete_face(self, token, face_id):
        """Only faces without an account (accounts are deleted with their face)."""
        s, err = self.admin(token)
        if err:
            return err
        if self._owner(face_id):
            return 409, {"message": "This face belongs to an account: delete the account instead."}
        status, body = self._pi(self.pi.delete_user, face_id)
        if status in (200, 404):
            self._audit(s, "admin_deleted_face", None, face_user_id=face_id)
            return 200, {"message": f"Face {face_id} deleted from the device."}
        return status, {"message": body.get("message") or f"device answered {status}"}

    def link_face(self, token, face_id, username, password, display_name=None):
        """Create an account for a face that was registered on the Pi without one."""
        s, err = self.admin(token)
        if err:
            return err
        username = (username or "").strip().lower()
        if not USERNAME.match(username):
            return 400, {"message": "User name: 3-32 characters, lowercase letters, digits, '.', '_' or '-'."}
        if self.store.account(username):
            return 409, {"message": "This user name is taken."}
        if not password or len(password) < 8 or password.lower() == username:
            return 400, {"message": "Temporary password: at least 8 characters, not the user name."}
        if self._owner(face_id):
            return 409, {"message": "This face already belongs to an account."}
        faces, face_err = self._faces()
        if face_err:
            return 503, {"message": f"Cannot check the face: {face_err}"}
        if face_id not in faces:
            return 404, {"message": "No such face on the device."}
        name = (display_name or "").strip()[:64] or faces[face_id].get("display_name") or username
        self.store.add_account(username, S.hash_password(password), face_id, name)
        self._pi(self.pi.rename_user, face_id, name)
        self._audit(s, "admin_linked_face", username, face_user_id=face_id)
        return 200, {"message": f"Account {username} created for face {face_id}. Give them the password in person."}

    def attach_face(self, token, face_id, username):
        """Give an existing account a face that was registered on the Pi without an account - for an account
        made without a face (e.g. the first administrator) or whose face is gone from the device."""
        s, err = self.admin(token)
        if err:
            return err
        acc = self.store.account((username or "").strip().lower())
        if acc is None:
            return 404, {"message": "No such account."}
        if self._owner(face_id):
            return 409, {"message": "This face already belongs to an account."}
        faces, face_err = self._faces()
        if face_err:
            return 503, {"message": f"Cannot check the face: {face_err}"}
        if face_id not in faces:
            return 404, {"message": "No such face on the device."}
        if acc["face_user_id"] and acc["face_user_id"] in faces:
            return 409, {"message": f"{acc['username']} already has a face on the device."}
        self.store.update_account(acc["username"], face_user_id=face_id)
        self._pi(self.pi.rename_user, face_id, acc["display_name"] or acc["username"])
        self._audit(s, "admin_attached_face", acc["username"], face_user_id=face_id, replaced=acc["face_user_id"])
        return 200, {"message": f"Face {face_id} now signs in {acc['username']}."}

    def _owner(self, face_id):
        for a in self.store.accounts():
            if a["face_user_id"] == face_id:
                return a["username"]
        return None
