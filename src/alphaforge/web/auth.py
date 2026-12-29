"""Lightweight SQLite user authentication, signed HttpOnly sessions & per-user DeepSeek/LLM quota control.

Designed for family/small-group shared deployments where the admin funds a single server-side API key
(e.g., DeepSeek) and issues simple username/password accounts with strict daily & cooldown rate limits.
Zero external dependencies beyond the Python standard library.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SESSION_COOKIE_NAME = "af_session"
PBKDF2_ITERS = 200_000
CN_TZ = timezone(timedelta(hours=8))


class QuotaExceededError(ValueError):
    """Raised when a user or global daily AI call quota (or cooldown) is exceeded."""

    def __init__(self, message: str, *, retry_after: int = 0) -> None:
        super().__init__(message)
        self.retry_after = int(retry_after)


class LoginLockedError(ValueError):
    """Raised when repeated failed login attempts trigger a temporary lockout."""

    def __init__(self, message: str, *, retry_after: int = 900) -> None:
        super().__init__(message)
        self.retry_after = int(retry_after)


def today_cn() -> str:
    return datetime.now(CN_TZ).strftime("%Y-%m-%d")


def hash_password(password: str, *, salt_hex: Optional[str] = None) -> str:
    if len(password or "") < 4:
        raise ValueError("密码长度至少需要 4 位。")
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERS)
    return f"pbkdf2_sha256${PBKDF2_ITERS}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        algo, iters_s, salt_hex, expected_hex = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        iters = int(iters_s)
        dk = hashlib.pbkdf2_hmac("sha256", (password or "").encode("utf-8"), bytes.fromhex(salt_hex), iters)
        return hmac.compare_digest(dk.hex(), expected_hex)
    except Exception:
        return False


def sign_session(
    username: str,
    role: str,
    secret: str,
    *,
    session_version: int = 1,
    max_age_sec: int = 30 * 86400,
) -> str:
    payload = {
        "u": username,
        "r": role,
        "v": int(session_version),
        "exp": int(time.time()) + int(max_age_sec),
    }
    raw = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")).decode("ascii")
    sig = hmac.new(secret.encode("utf-8"), raw.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{raw}.{sig}"


def verify_session(token: str, secret: str) -> Optional[Dict[str, Any]]:
    if not token or "." not in token or not secret:
        return None
    raw, sig = token.rsplit(".", 1)
    expected = hmac.new(secret.encode("utf-8"), raw.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return None
    try:
        padded = raw + "=" * (-len(raw) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return {
            "username": str(payload["u"]),
            "role": str(payload.get("r", "member")),
            "session_version": int(payload.get("v", 1)),
        }
    except Exception:
        return None


def resolve_session_secret(data_dir: Path, explicit: Optional[str] = None) -> str:
    """Resolve session signing secret from explicit arg, env var, or persistent local key file."""
    env_sec = (explicit if explicit is not None else os.getenv("ALPHAFORGE_SESSION_SECRET", "")).strip()
    if env_sec:
        return env_sec
    key_file = data_dir / ".session_secret"
    if key_file.exists():
        saved = key_file.read_text(encoding="utf-8").strip()
        if len(saved) >= 24:
            return saved
    generated = secrets.token_urlsafe(36)
    try:
        key_file.write_text(generated, encoding="utf-8")
        try:
            os.chmod(key_file, 0o600)
        except OSError:
            pass
    except OSError:
        pass
    return generated


class AuthStore:
    """SQLite WAL-backed user directory and atomic per-user / global AI usage quota limiter."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        username TEXT PRIMARY KEY,
                        display_name TEXT NOT NULL,
                        password_hash TEXT NOT NULL,
                        role TEXT NOT NULL DEFAULT 'member',
                        daily_ai_limit INTEGER NOT NULL DEFAULT 20,
                        enabled INTEGER NOT NULL DEFAULT 1,
                        session_version INTEGER NOT NULL DEFAULT 1,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(users)").fetchall()}
                if "session_version" not in cols:
                    conn.execute("ALTER TABLE users ADD COLUMN session_version INTEGER NOT NULL DEFAULT 1")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS login_lockouts (
                        lock_key TEXT PRIMARY KEY,
                        fail_count INTEGER NOT NULL DEFAULT 0,
                        locked_until REAL NOT NULL DEFAULT 0,
                        updated_ts REAL NOT NULL DEFAULT 0
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS ai_usage (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        username TEXT NOT NULL,
                        usage_date TEXT NOT NULL,
                        created_ts REAL NOT NULL,
                        ts_code TEXT,
                        question_preview TEXT
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_ai_usage_user_date ON ai_usage (username, usage_date)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_ai_usage_date ON ai_usage (usage_date)"
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def has_any_users(self) -> bool:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()
        return bool(row and int(row["c"]) > 0)

    def create_or_update_user(
        self,
        username: str,
        *,
        display_name: str = "",
        password: Optional[str] = None,
        password_hash: Optional[str] = None,
        role: str = "member",
        daily_ai_limit: int = 20,
        enabled: bool = True,
    ) -> Dict[str, Any]:
        uname = (username or "").strip().lower()
        if not uname or len(uname) > 32 or not all(ch.isalnum() or ch in "_-" for ch in uname):
            raise ValueError("用户名仅支持 1-32 位字母、数字、下划线或短横线。")
        clean_role = role if role in ("admin", "member") else "member"
        clean_name = (display_name or "").strip() or uname
        limit = max(0, min(500, int(daily_ai_limit)))
        now = datetime.now(timezone.utc).isoformat()
        clean_hash = (password_hash or "").strip()
        if clean_hash and not clean_hash.startswith("pbkdf2_sha256$"):
            raise ValueError("无效的密码哈希格式。")

        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute("SELECT * FROM users WHERE username = ?", (uname,)).fetchone()
                if existing is None:
                    if clean_hash:
                        pw_hash = clean_hash
                    elif password:
                        pw_hash = hash_password(password)
                    else:
                        raise ValueError("新建账号必须设置密码（至少 4 位）。")
                    conn.execute(
                        """
                        INSERT INTO users
                        (username, display_name, password_hash, role, daily_ai_limit, enabled, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (uname, clean_name, pw_hash, clean_role, limit, 1 if enabled else 0, now, now),
                    )
                else:
                    pw_changed = False
                    if clean_hash:
                        pw_hash = clean_hash
                        pw_changed = clean_hash != str(existing["password_hash"])
                    elif password:
                        pw_hash = hash_password(password)
                        pw_changed = True
                    else:
                        pw_hash = str(existing["password_hash"])
                    en_int = 1 if enabled else 0
                    en_changed = en_int != int(existing["enabled"])
                    cur_ver = int(existing["session_version"]) if "session_version" in existing.keys() else 1
                    new_ver = cur_ver + 1 if (pw_changed or en_changed) else cur_ver
                    conn.execute(
                        """
                        UPDATE users
                        SET display_name = ?, password_hash = ?, role = ?, daily_ai_limit = ?, enabled = ?,
                            session_version = ?, updated_at = ?
                        WHERE username = ?
                        """,
                        (clean_name, pw_hash, clean_role, limit, en_int, new_ver, now, uname),
                    )
                    if pw_changed or en_changed:
                        conn.execute(
                            "DELETE FROM login_lockouts WHERE lock_key = ? OR lock_key LIKE ?",
                            (f"u:{uname}", f"ip:%:{uname}"),
                        )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return self.get_user_public(uname)  # type: ignore[return-value]

    def export_bootstrap_users(self) -> List[Dict[str, Any]]:
        """Export users with PBKDF2 hashes (never plaintext passwords) for ALPHAFORGE_BOOTSTRAP_USERS."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT username, display_name, password_hash, role, daily_ai_limit, enabled "
                "FROM users ORDER BY role ASC, created_at ASC"
            ).fetchall()
        return [
            {
                "username": str(r["username"]),
                "name": str(r["display_name"]),
                "password_hash": str(r["password_hash"]),
                "role": str(r["role"]),
                "daily_limit": int(r["daily_ai_limit"]),
                "enabled": bool(int(r["enabled"])),
            }
            for r in rows
        ]

    def bootstrap_from_env(self, raw_json: Optional[str] = None) -> int:
        """Idempotently seed accounts from `ALPHAFORGE_BOOTSTRAP_USERS` JSON list on startup.

        Accepts either `password` (plaintext) or pre-hashed `password_hash` (`pbkdf2_sha256$...`).
        Existing users are preserved unless `force_update: true` is explicitly set.
        """
        text = (raw_json if raw_json is not None else os.getenv("ALPHAFORGE_BOOTSTRAP_USERS", "")).strip()
        if not text:
            return 0
        items = json.loads(text)
        if not isinstance(items, list):
            raise ValueError("ALPHAFORGE_BOOTSTRAP_USERS 必须是 JSON 数组。")
        seeded = 0
        for item in items:
            if not isinstance(item, dict) or not item.get("username"):
                continue
            uname = str(item["username"]).strip().lower()
            exists = self.get_user_public(uname) is not None
            if exists and not item.get("force_update"):
                continue
            self.create_or_update_user(
                uname,
                display_name=str(item.get("name") or item.get("display_name") or uname),
                password=str(item.get("password") or "") or None,
                password_hash=str(item.get("password_hash") or "") or None,
                role=str(item.get("role") or "member"),
                daily_ai_limit=int(item.get("daily_limit", item.get("daily_ai_limit", 20))),
                enabled=bool(item.get("enabled", True)),
            )
            seeded += 1
        return seeded

    def authenticate(self, username: str, password: str) -> Optional[Dict[str, Any]]:
        uname = (username or "").strip().lower()
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (uname,)).fetchone()
        if row is None or int(row["enabled"]) != 1:
            return None
        if not verify_password(password, str(row["password_hash"])):
            return None
        return self._public_row(row)

    def get_user_public(self, username: str, *, date_str: Optional[str] = None) -> Optional[Dict[str, Any]]:
        uname = (username or "").strip().lower()
        day = date_str or today_cn()
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (uname,)).fetchone()
            if row is None:
                return None
            used_row = conn.execute(
                "SELECT COUNT(*) AS c FROM ai_usage WHERE username = ? AND usage_date = ?",
                (uname, day),
            ).fetchone()
        info = self._public_row(row)
        used = int(used_row["c"]) if used_row else 0
        info["ai_used_today"] = used
        info["ai_remaining_today"] = max(0, int(info["daily_ai_limit"]) - used)
        return info

    def list_users_with_usage(self, *, date_str: Optional[str] = None) -> Tuple[List[Dict[str, Any]], int]:
        day = date_str or today_cn()
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM users ORDER BY role ASC, created_at ASC").fetchall()
            counts = {
                str(r["username"]): int(r["c"])
                for r in conn.execute(
                    "SELECT username, COUNT(*) AS c FROM ai_usage WHERE usage_date = ? GROUP BY username",
                    (day,),
                ).fetchall()
            }
            tot_row = conn.execute(
                "SELECT COUNT(*) AS c FROM ai_usage WHERE usage_date = ?",
                (day,),
            ).fetchone()
        out: List[Dict[str, Any]] = []
        for r in rows:
            info = self._public_row(r)
            used = counts.get(info["username"], 0)
            info["ai_used_today"] = used
            info["ai_remaining_today"] = max(0, int(info["daily_ai_limit"]) - used)
            out.append(info)
        return out, int(tot_row["c"]) if tot_row else 0

    def set_enabled(self, username: str, enabled: bool) -> Dict[str, Any]:
        uname = (username or "").strip().lower()
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute("SELECT username, session_version FROM users WHERE username = ?", (uname,)).fetchone()
                if cur is None:
                    raise KeyError(f"未找到账号：{uname}")
                new_ver = int(cur["session_version"] or 1) + 1
                conn.execute(
                    "UPDATE users SET enabled = ?, session_version = ?, updated_at = ? WHERE username = ?",
                    (1 if enabled else 0, new_ver, now, uname),
                )
                conn.execute(
                    "DELETE FROM login_lockouts WHERE lock_key = ? OR lock_key LIKE ?",
                    (f"u:{uname}", f"ip:%:{uname}"),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return self.get_user_public(uname)  # type: ignore[return-value]

    def check_login_locked(self, username: str, client_ip: str = "") -> None:
        """Raise LoginLockedError if username or (ip, username) is currently locked."""
        uname = (username or "").strip().lower()
        ip = (client_ip or "").strip()[:64]
        keys = [f"u:{uname}"] + ([f"ip:{ip}:{uname}"] if ip else [])
        now_ts = time.time()
        with closing(self._connect()) as conn:
            for k in keys:
                row = conn.execute("SELECT locked_until FROM login_lockouts WHERE lock_key = ?", (k,)).fetchone()
                if row and float(row["locked_until"]) > now_ts:
                    rem = max(1, int(float(row["locked_until"]) - now_ts + 0.99))
                    mins = max(1, (rem + 59) // 60)
                    raise LoginLockedError(
                        f"连续密码错误次数过多，账号已临时锁定约 {mins} 分钟，请稍后再试或联系管理员重置。",
                        retry_after=rem,
                    )

    def record_login_failure(
        self,
        username: str,
        client_ip: str = "",
        *,
        max_attempts: int = 5,
        lock_seconds: int = 900,
    ) -> Tuple[int, int]:
        """Increment consecutive failure counter; locks for `lock_seconds` on reaching `max_attempts`.

        Returns `(fail_count, remaining_attempts)`.
        """
        uname = (username or "").strip().lower()
        ip = (client_ip or "").strip()[:64]
        keys = [f"u:{uname}"] + ([f"ip:{ip}:{uname}"] if ip else [])
        now_ts = time.time()
        worst_cnt = 0
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for k in keys:
                    row = conn.execute(
                        "SELECT fail_count, locked_until, updated_ts FROM login_lockouts WHERE lock_key = ?",
                        (k,),
                    ).fetchone()
                    if row is None or (now_ts - float(row["updated_ts"])) > lock_seconds:
                        cnt = 1
                    else:
                        cnt = int(row["fail_count"]) + 1
                    locked_until = (now_ts + lock_seconds) if cnt >= max_attempts else 0.0
                    conn.execute(
                        """
                        INSERT INTO login_lockouts (lock_key, fail_count, locked_until, updated_ts)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(lock_key) DO UPDATE SET
                            fail_count = excluded.fail_count,
                            locked_until = excluded.locked_until,
                            updated_ts = excluded.updated_ts
                        """,
                        (k, cnt, locked_until, now_ts),
                    )
                    worst_cnt = max(worst_cnt, cnt)
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return worst_cnt, max(0, max_attempts - worst_cnt)

    def clear_login_failures(self, username: str, client_ip: str = "") -> None:
        uname = (username or "").strip().lower()
        ip = (client_ip or "").strip()[:64]
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute("DELETE FROM login_lockouts WHERE lock_key = ?", (f"u:{uname}",))
                if ip:
                    conn.execute("DELETE FROM login_lockouts WHERE lock_key = ?", (f"ip:{ip}:{uname}",))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")

    def consume_ai_quota(
        self,
        username: str,
        *,
        global_daily_limit: int = 100,
        cooldown_seconds: float = 8.0,
        ts_code: str = "",
        question_preview: str = "",
        date_str: Optional[str] = None,
    ) -> Tuple[int, int, int]:
        """Atomically check enabled status, cooldown, user daily cap & global daily cap, then reserve 1 slot.

        Returns `(usage_id, used_today, daily_limit)`. Call `refund_ai_quota(usage_id)` if the LLM call fails.
        """
        uname = (username or "").strip().lower()
        day = date_str or today_cn()
        now_ts = time.time()

        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute("SELECT * FROM users WHERE username = ?", (uname,)).fetchone()
                if row is None or int(row["enabled"]) != 1:
                    raise PermissionError("账号不存在或已被管理员停用。")

                user_limit = int(row["daily_ai_limit"])
                if cooldown_seconds > 0:
                    last_row = conn.execute(
                        "SELECT MAX(created_ts) AS last_ts FROM ai_usage WHERE username = ?",
                        (uname,),
                    ).fetchone()
                    if last_row and last_row["last_ts"] is not None:
                        elapsed = now_ts - float(last_row["last_ts"])
                        if elapsed < cooldown_seconds:
                            wait_s = max(1, int(cooldown_seconds - elapsed + 0.99))
                            raise QuotaExceededError(
                                f"提问太快啦，请稍等 {wait_s} 秒后再问（避免重复点击扣次）。",
                                retry_after=wait_s,
                            )

                u_row = conn.execute(
                    "SELECT COUNT(*) AS c FROM ai_usage WHERE username = ? AND usage_date = ?",
                    (uname, day),
                ).fetchone()
                used_user = int(u_row["c"]) if u_row else 0
                if used_user >= user_limit:
                    raise QuotaExceededError(
                        f"今天的 AI 提问次数已用完（{used_user}/{user_limit} 次），明天会自动恢复；基础体检与行情可继续免费查看。"
                    )

                if global_daily_limit > 0:
                    g_row = conn.execute(
                        "SELECT COUNT(*) AS c FROM ai_usage WHERE usage_date = ?",
                        (day,),
                    ).fetchone()
                    used_global = int(g_row["c"]) if g_row else 0
                    if used_global >= global_daily_limit:
                        raise QuotaExceededError(
                            "今日全站 AI 总额度已用完，明天会自动恢复；基础体检与行情可继续免费查看。"
                        )

                cur = conn.execute(
                    "INSERT INTO ai_usage (username, usage_date, created_ts, ts_code, question_preview) VALUES (?, ?, ?, ?, ?)",
                    (uname, day, now_ts, ts_code[:24], question_preview[:120]),
                )
                usage_id = int(cur.lastrowid or 0)
                conn.execute("COMMIT")
                return usage_id, used_user + 1, user_limit
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def refund_ai_quota(self, usage_id: int) -> None:
        if usage_id <= 0:
            return
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute("DELETE FROM ai_usage WHERE id = ?", (int(usage_id),))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")

    @staticmethod
    def _public_row(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "username": str(row["username"]),
            "display_name": str(row["display_name"]),
            "role": str(row["role"]),
            "daily_ai_limit": int(row["daily_ai_limit"]),
            "enabled": bool(int(row["enabled"]) == 1),
            "session_version": int(row["session_version"]) if "session_version" in row.keys() else 1,
            "created_at": str(row["created_at"]),
        }
