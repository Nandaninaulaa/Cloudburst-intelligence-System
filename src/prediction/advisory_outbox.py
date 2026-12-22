"""Manually approved SQLite advisory outbox with idempotent delivery tracking.

This module complements :mod:`src.prediction.advisory_cooldown` (issue #16) by
recording every manually approved advisory send in a durable SQLite outbox
before any transport call is attempted.

Key guarantees:
* Explicit human approval is cryptographically bound (SHA-256) to the exact
  message (subject + body + severity + location) and exact recipients. Editing
  either creates a new digest and invalidates prior approval.
* Local SQLite state machine tracks ``draft``, ``approved``, ``sending``,
  ``sent``, ``failed``, and ``uncertain`` outcomes across app restarts.
* Concurrent duplicate dispatch and double-clicks are prevented atomically at
  the SQLite layer via ``BEGIN IMMEDIATE`` status transitions.
* ``uncertain`` deliveries (e.g. transport timeouts or crashes mid-send) are
  never retried automatically.
* Recipient email addresses and phone numbers are redacted before any log or
  status record is persisted.
"""

from __future__ import annotations

import hashlib
import logging
import re
import smtplib
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

from src.prediction.advisory_cooldown import (
    AdvisoryCooldownService,
    Clock,
    SendOutcome,
    normalize_location,
    severity_rank,
    utc_now,
)

logger = logging.getLogger(__name__)

OUTBOX_STATES: Tuple[str, ...] = (
    "draft",
    "approved",
    "sending",
    "sent",
    "failed",
    "uncertain",
)
_EMAIL_IN_TEXT_RE = re.compile(r"\b([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_PHONE_IN_TEXT_RE = re.compile(r"(?<!\w)(\+?\d[\d\s\-().]{5,}\d)(?!\w)")


class UncertainDeliveryError(RuntimeError):
    """Raised when transport cannot confirm whether a message was delivered."""


def redact_email(email: str) -> str:
    """Masks the local-part of an email address while keeping domain context."""
    cleaned = email.strip()
    if "@" not in cleaned:
        return "***"
    local, domain = cleaned.split("@", 1)
    prefix = local[:2] if len(local) > 2 else local[:1]
    return f"{prefix}***@{domain}"


def redact_phone(phone: str) -> str:
    """Masks all but the last four digits of a phone number."""
    digits = re.sub(r"\D", "", phone)
    if len(digits) <= 4:
        return "***"
    return f"***{digits[-4:]}"


def redact_recipients(channel: str, recipients: Sequence[str]) -> str:
    """Returns a redacted, log-safe representation of recipients."""
    redactor = redact_email if channel == "email" else redact_phone
    return ", ".join(redactor(r) for r in recipients)


def redact_log_text(text: str, recipients: Sequence[str] = ()) -> str:
    """Scrubs explicit recipients plus email/phone patterns from log details."""
    scrubbed = str(text)
    for recipient in recipients:
        token = recipient.strip()
        if not token:
            continue
        replacement = redact_email(token) if "@" in token else redact_phone(token)
        scrubbed = scrubbed.replace(token, replacement)
    scrubbed = _EMAIL_IN_TEXT_RE.sub(lambda m: f"{m.group(1)}***@{m.group(2)}", scrubbed)
    scrubbed = _PHONE_IN_TEXT_RE.sub(lambda m: redact_phone(m.group(1)), scrubbed)
    return scrubbed


def _normalize_recipients(channel: str, recipients: Sequence[str]) -> Tuple[str, ...]:
    if channel not in ("email", "sms"):
        raise ValueError(f"Unknown channel {channel!r}; expected 'email' or 'sms'.")
    cleaned = tuple(sorted({r.strip() for r in recipients if isinstance(r, str) and r.strip()}))
    if not cleaned:
        raise ValueError("At least one recipient is required.")
    return cleaned


def compute_payload_hash(
    location: str,
    channel: str,
    severity: str,
    subject: str,
    body: str,
    recipients: Sequence[str],
) -> str:
    """Computes a canonical SHA-256 digest of message + recipients."""
    loc_key = normalize_location(location)
    severity_rank(severity)
    norm_recipients = _normalize_recipients(channel, recipients)
    if not isinstance(body, str) or not body.strip():
        raise ValueError("Advisory body must be a non-empty string.")
    canonical = "\n".join(
        [
            f"location={loc_key}",
            f"channel={channel}",
            f"severity={severity}",
            f"subject={subject.strip()}",
            f"body={body.strip()}",
            f"recipients={'|'.join(norm_recipients)}",
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_idempotency_key(
    location: str,
    channel: str,
    severity: str,
    subject: str,
    body: str,
    recipients: Sequence[str],
    scope: str = "",
) -> str:
    """Builds a deterministic idempotency key bound to payload + optional scope."""
    digest = compute_payload_hash(location, channel, severity, subject, body, recipients)
    raw = f"{digest}:{scope.strip()}" if scope else digest
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _is_uncertain_exception(exc: BaseException) -> bool:
    return isinstance(
        exc,
        (
            UncertainDeliveryError,
            TimeoutError,
            smtplib.SMTPServerDisconnected,
        ),
    )


@dataclass(frozen=True)
class OutboxEntry:
    id: str
    idempotency_key: str
    payload_hash: str
    location_key: str
    channel: str
    severity: str
    subject: str
    body: str
    recipients_redacted: str
    recipient_count: int
    status: str
    approved_by: Optional[str]
    approved_at: Optional[datetime]
    attempts: int
    last_message: str
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class DeliveryAttempt:
    id: int
    outbox_id: str
    attempt_number: int
    channel: str
    outcome: str
    detail: str
    created_at: datetime


@dataclass(frozen=True)
class OutboxDispatchResult:
    entry: OutboxEntry
    dispatched: bool
    blocked_reason: Optional[str]
    outcome: Optional[SendOutcome]
    message: str


def _parse_dt(value: Optional[str]) -> Optional[datetime]:
    return datetime.fromisoformat(value) if value else None


def _row_to_entry(row: sqlite3.Row) -> OutboxEntry:
    return OutboxEntry(
        id=row["id"],
        idempotency_key=row["idempotency_key"],
        payload_hash=row["payload_hash"],
        location_key=row["location_key"],
        channel=row["channel"],
        severity=row["severity"],
        subject=row["subject"],
        body=row["body"],
        recipients_redacted=row["recipients_redacted"],
        recipient_count=row["recipient_count"],
        status=row["status"],
        approved_by=row["approved_by"],
        approved_at=_parse_dt(row["approved_at"]),
        attempts=row["attempts"],
        last_message=row["last_message"],
        created_at=datetime.fromisoformat(row["created_at"]),
        updated_at=datetime.fromisoformat(row["updated_at"]),
    )


def _row_to_attempt(row: sqlite3.Row) -> DeliveryAttempt:
    return DeliveryAttempt(
        id=row["id"],
        outbox_id=row["outbox_id"],
        attempt_number=row["attempt_number"],
        channel=row["channel"],
        outcome=row["outcome"],
        detail=row["detail"],
        created_at=datetime.fromisoformat(row["created_at"]),
    )


class SQLiteOutboxStore:
    """Thread-safe, restart-durable SQLite storage for the advisory outbox."""

    def __init__(self, path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS advisory_outbox (
                    id                  TEXT PRIMARY KEY,
                    idempotency_key     TEXT NOT NULL UNIQUE,
                    payload_hash        TEXT NOT NULL,
                    location_key        TEXT NOT NULL,
                    channel             TEXT NOT NULL,
                    severity            TEXT NOT NULL,
                    subject             TEXT NOT NULL,
                    body                TEXT NOT NULL,
                    recipients_redacted TEXT NOT NULL,
                    recipient_count     INTEGER NOT NULL,
                    status              TEXT NOT NULL,
                    approved_by         TEXT,
                    approved_at         TEXT,
                    attempts            INTEGER NOT NULL DEFAULT 0,
                    last_message        TEXT NOT NULL DEFAULT '',
                    created_at          TEXT NOT NULL,
                    updated_at          TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS advisory_outbox_attempts (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    outbox_id       TEXT NOT NULL,
                    attempt_number  INTEGER NOT NULL,
                    channel         TEXT NOT NULL,
                    outcome         TEXT NOT NULL,
                    detail          TEXT NOT NULL,
                    created_at      TEXT NOT NULL,
                    FOREIGN KEY (outbox_id) REFERENCES advisory_outbox(id)
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def get(self, outbox_id: str) -> Optional[OutboxEntry]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM advisory_outbox WHERE id = ?", (outbox_id,)
            ).fetchone()
        return _row_to_entry(row) if row is not None else None

    def get_by_idempotency_key(self, idempotency_key: str) -> Optional[OutboxEntry]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM advisory_outbox WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
        return _row_to_entry(row) if row is not None else None

    def list_entries(self, limit: int = 50) -> Tuple[OutboxEntry, ...]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM advisory_outbox ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return tuple(_row_to_entry(r) for r in rows)

    def list_attempts(self, outbox_id: str) -> Tuple[DeliveryAttempt, ...]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM advisory_outbox_attempts
                WHERE outbox_id = ?
                ORDER BY attempt_number ASC, id ASC
                """,
                (outbox_id,),
            ).fetchall()
        return tuple(_row_to_attempt(r) for r in rows)

    def create_or_get_draft(
        self,
        *,
        idempotency_key: str,
        payload_hash: str,
        location_key: str,
        channel: str,
        severity: str,
        subject: str,
        body: str,
        recipients_redacted: str,
        recipient_count: int,
        now: datetime,
    ) -> OutboxEntry:
        ts = now.isoformat()
        new_id = uuid.uuid4().hex[:16]
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute(
                    "SELECT * FROM advisory_outbox WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
                if existing is not None:
                    entry = _row_to_entry(existing)
                    if entry.payload_hash != payload_hash:
                        raise ValueError(
                            "Idempotency key already exists with a different message or recipients."
                        )
                    conn.execute("COMMIT")
                    return entry

                conn.execute(
                    """
                    INSERT INTO advisory_outbox (
                        id, idempotency_key, payload_hash, location_key, channel,
                        severity, subject, body, recipients_redacted, recipient_count,
                        status, approved_by, approved_at, attempts, last_message,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'draft', NULL, NULL, 0, '', ?, ?)
                    """,
                    (
                        new_id,
                        idempotency_key,
                        payload_hash,
                        location_key,
                        channel,
                        severity,
                        subject,
                        body,
                        recipients_redacted,
                        recipient_count,
                        ts,
                        ts,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM advisory_outbox WHERE id = ?", (new_id,)
                ).fetchone()
                conn.execute("COMMIT")
                return _row_to_entry(row)
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def approve_entry(
        self,
        outbox_id: str,
        *,
        payload_hash: str,
        approved_by: str,
        now: datetime,
    ) -> OutboxEntry:
        if not isinstance(approved_by, str) or not approved_by.strip():
            raise ValueError("Explicit approver identity is required.")
        ts = now.isoformat()
        approver = approved_by.strip()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM advisory_outbox WHERE id = ?", (outbox_id,)
                ).fetchone()
                if row is None:
                    raise KeyError(f"Outbox entry {outbox_id!r} not found.")
                entry = _row_to_entry(row)
                if entry.payload_hash != payload_hash:
                    raise ValueError(
                        "Message or recipients changed since draft creation; explicit re-approval required."
                    )
                if entry.status == "approved":
                    conn.execute("COMMIT")
                    return entry
                if entry.status != "draft":
                    raise ValueError(
                        f"Cannot approve entry in state {entry.status!r}."
                    )
                conn.execute(
                    """
                    UPDATE advisory_outbox
                    SET status = 'approved', approved_by = ?, approved_at = ?, updated_at = ?
                    WHERE id = ? AND status = 'draft'
                    """,
                    (approver, ts, ts, outbox_id),
                )
                updated = conn.execute(
                    "SELECT * FROM advisory_outbox WHERE id = ?", (outbox_id,)
                ).fetchone()
                conn.execute("COMMIT")
                return _row_to_entry(updated)
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def try_claim_for_sending(
        self,
        outbox_id: str,
        *,
        payload_hash: str,
        now: datetime,
    ) -> Tuple[bool, Optional[str], OutboxEntry]:
        """Atomically claims an ``approved`` or ``failed`` entry for sending."""
        ts = now.isoformat()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM advisory_outbox WHERE id = ?", (outbox_id,)
                ).fetchone()
                if row is None:
                    raise KeyError(f"Outbox entry {outbox_id!r} not found.")
                entry = _row_to_entry(row)
                if entry.payload_hash != payload_hash:
                    raise ValueError(
                        "Payload hash mismatch; exact approved message and recipients required."
                    )
                if entry.status == "draft":
                    conn.execute("COMMIT")
                    return False, "approval_required", entry
                if entry.status == "sending":
                    conn.execute("COMMIT")
                    return False, "already_sending", entry
                if entry.status == "sent":
                    conn.execute("COMMIT")
                    return False, "already_sent", entry
                if entry.status == "uncertain":
                    conn.execute("COMMIT")
                    return False, "uncertain_delivery", entry
                if not entry.approved_by or entry.approved_at is None:
                    conn.execute("COMMIT")
                    return False, "approval_required", entry

                cur = conn.execute(
                    """
                    UPDATE advisory_outbox
                    SET status = 'sending', attempts = attempts + 1, updated_at = ?
                    WHERE id = ? AND status IN ('approved', 'failed')
                    """,
                    (ts, outbox_id),
                )
                if cur.rowcount != 1:
                    latest = _row_to_entry(
                        conn.execute(
                            "SELECT * FROM advisory_outbox WHERE id = ?", (outbox_id,)
                        ).fetchone()
                    )
                    conn.execute("COMMIT")
                    return False, "concurrent_conflict", latest

                updated = _row_to_entry(
                    conn.execute(
                        "SELECT * FROM advisory_outbox WHERE id = ?", (outbox_id,)
                    ).fetchone()
                )
                conn.execute("COMMIT")
                return True, entry.status, updated
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def release_after_suppression(
        self,
        outbox_id: str,
        *,
        restore_status: str,
        detail: str,
        now: datetime,
    ) -> OutboxEntry:
        """Restores prior status when cooldown suppresses dispatch before send."""
        ts = now.isoformat()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    UPDATE advisory_outbox
                    SET status = ?, attempts = CASE WHEN attempts > 0 THEN attempts - 1 ELSE 0 END,
                        last_message = ?, updated_at = ?
                    WHERE id = ? AND status = 'sending'
                    """,
                    (restore_status, detail, ts, outbox_id),
                )
                updated = _row_to_entry(
                    conn.execute(
                        "SELECT * FROM advisory_outbox WHERE id = ?", (outbox_id,)
                    ).fetchone()
                )
                conn.execute("COMMIT")
                return updated
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def finalize_attempt(
        self,
        outbox_id: str,
        *,
        status: str,
        detail: str,
        now: datetime,
    ) -> OutboxEntry:
        """Persists terminal attempt outcome (``sent``, ``failed``, ``uncertain``)."""
        if status not in ("sent", "failed", "uncertain"):
            raise ValueError(f"Invalid terminal attempt status {status!r}.")
        ts = now.isoformat()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM advisory_outbox WHERE id = ?", (outbox_id,)
                ).fetchone()
                if row is None:
                    raise KeyError(f"Outbox entry {outbox_id!r} not found.")
                entry = _row_to_entry(row)
                conn.execute(
                    """
                    UPDATE advisory_outbox
                    SET status = ?, last_message = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (status, detail, ts, outbox_id),
                )
                conn.execute(
                    """
                    INSERT INTO advisory_outbox_attempts (
                        outbox_id, attempt_number, channel, outcome, detail, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (outbox_id, max(1, entry.attempts), entry.channel, status, detail, ts),
                )
                updated = _row_to_entry(
                    conn.execute(
                        "SELECT * FROM advisory_outbox WHERE id = ?", (outbox_id,)
                    ).fetchone()
                )
                conn.execute("COMMIT")
                return updated
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def recover_stale_sending(self, now: datetime) -> Tuple[OutboxEntry, ...]:
        """Moves interrupted ``sending`` entries to ``uncertain`` on restart."""
        ts = now.isoformat()
        reason = (
            "Interrupted while sending (process restart); outcome uncertain — "
            "automatic retry disabled."
        )
        recovered = []
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                stale_rows = conn.execute(
                    "SELECT * FROM advisory_outbox WHERE status = 'sending'"
                ).fetchall()
                for row in stale_rows:
                    entry = _row_to_entry(row)
                    conn.execute(
                        """
                        UPDATE advisory_outbox
                        SET status = 'uncertain', last_message = ?, updated_at = ?
                        WHERE id = ? AND status = 'sending'
                        """,
                        (reason, ts, entry.id),
                    )
                    conn.execute(
                        """
                        INSERT INTO advisory_outbox_attempts (
                            outbox_id, attempt_number, channel, outcome, detail, created_at
                        ) VALUES (?, ?, ?, 'uncertain', ?, ?)
                        """,
                        (entry.id, max(1, entry.attempts), entry.channel, reason, ts),
                    )
                    updated = _row_to_entry(
                        conn.execute(
                            "SELECT * FROM advisory_outbox WHERE id = ?", (entry.id,)
                        ).fetchone()
                    )
                    recovered.append(updated)
                conn.execute("COMMIT")
                return tuple(recovered)
            except Exception:
                conn.execute("ROLLBACK")
                raise


class AdvisoryOutboxService:
    """Coordinates explicit approval, SQLite outbox state, and cooldown #16."""

    def __init__(
        self,
        store: SQLiteOutboxStore,
        cooldown_service: Optional[AdvisoryCooldownService] = None,
        clock: Clock = utc_now,
    ) -> None:
        self.store = store
        self.cooldown_service = cooldown_service
        self.clock = clock
        # Reconcile any interrupted in-flight dispatches left by an unclean exit.
        recovered = self.store.recover_stale_sending(self.clock())
        for entry in recovered:
            logger.warning(
                "Outbox recovery moved entry=%s channel=%s recipients=%s to uncertain",
                entry.id,
                entry.channel,
                entry.recipients_redacted,
            )

    def create_draft(
        self,
        *,
        location: str,
        channel: str,
        severity: str,
        subject: str,
        body: str,
        recipients: Sequence[str],
        idempotency_key: Optional[str] = None,
        scope: str = "",
    ) -> OutboxEntry:
        norm_recipients = _normalize_recipients(channel, recipients)
        payload_hash = compute_payload_hash(
            location, channel, severity, subject, body, norm_recipients
        )
        key = idempotency_key or build_idempotency_key(
            location, channel, severity, subject, body, norm_recipients, scope=scope
        )
        redacted = redact_recipients(channel, norm_recipients)
        entry = self.store.create_or_get_draft(
            idempotency_key=key,
            payload_hash=payload_hash,
            location_key=normalize_location(location),
            channel=channel,
            severity=severity,
            subject=subject.strip(),
            body=body.strip(),
            recipients_redacted=redacted,
            recipient_count=len(norm_recipients),
            now=self.clock(),
        )
        logger.info(
            "Outbox draft ready id=%s channel=%s status=%s recipients=%s",
            entry.id,
            channel,
            entry.status,
            redacted,
        )
        return entry

    def approve(
        self,
        outbox_id: str,
        *,
        approved_by: str,
        location: str,
        channel: str,
        severity: str,
        subject: str,
        body: str,
        recipients: Sequence[str],
    ) -> OutboxEntry:
        norm_recipients = _normalize_recipients(channel, recipients)
        payload_hash = compute_payload_hash(
            location, channel, severity, subject, body, norm_recipients
        )
        entry = self.store.approve_entry(
            outbox_id,
            payload_hash=payload_hash,
            approved_by=approved_by,
            now=self.clock(),
        )
        logger.info(
            "Outbox approved id=%s channel=%s approver=%s recipients=%s",
            entry.id,
            entry.channel,
            approved_by.strip(),
            entry.recipients_redacted,
        )
        return entry

    def dispatch(
        self,
        outbox_id: str,
        *,
        location: str,
        channel: str,
        severity: str,
        subject: str,
        body: str,
        recipients: Sequence[str],
        send_fn: Callable[[], Tuple[bool, str]],
        override_cooldown: bool = False,
    ) -> OutboxDispatchResult:
        """Executes at most one send attempt for an explicitly approved entry."""
        norm_recipients = _normalize_recipients(channel, recipients)
        payload_hash = compute_payload_hash(
            location, channel, severity, subject, body, norm_recipients
        )
        claimed, prior_or_reason, entry = self.store.try_claim_for_sending(
            outbox_id,
            payload_hash=payload_hash,
            now=self.clock(),
        )
        if not claimed:
            msg_map = {
                "approval_required": "Explicit human approval of message and recipients is required before sending.",
                "already_sending": "Send already in progress; concurrent duplicate blocked.",
                "already_sent": "Already sent for this outbox entry; duplicate prevented.",
                "uncertain_delivery": "Previous delivery outcome is uncertain; automatic retry is disabled to prevent duplicate alerts.",
                "concurrent_conflict": "Outbox entry was claimed concurrently; duplicate prevented.",
            }
            message = msg_map.get(prior_or_reason or "", "Send blocked by outbox state.")
            logger.info(
                "Outbox blocked id=%s reason=%s status=%s recipients=%s",
                entry.id,
                prior_or_reason,
                entry.status,
                entry.recipients_redacted,
            )
            return OutboxDispatchResult(
                entry=entry,
                dispatched=False,
                blocked_reason=prior_or_reason,
                outcome=None,
                message=message,
            )

        captured = {"uncertain": False, "exc_msg": ""}

        def _guarded_send() -> Tuple[bool, str]:
            try:
                return send_fn()
            except BaseException as exc:
                if _is_uncertain_exception(exc):
                    captured["uncertain"] = True
                    captured["exc_msg"] = redact_log_text(str(exc) or type(exc).__name__, norm_recipients)
                    return False, captured["exc_msg"]
                captured["exc_msg"] = redact_log_text(str(exc) or type(exc).__name__, norm_recipients)
                return False, captured["exc_msg"]

        outcome: Optional[SendOutcome] = None
        if self.cooldown_service is not None:
            outcome = self.cooldown_service.send(
                location,
                channel,
                severity,
                _guarded_send,
                override=override_cooldown,
            )
            if outcome.suppressed:
                scrubbed = redact_log_text(outcome.message, norm_recipients)
                restored = self.store.release_after_suppression(
                    entry.id,
                    restore_status=prior_or_reason or "approved",
                    detail=scrubbed,
                    now=self.clock(),
                )
                return OutboxDispatchResult(
                    entry=restored,
                    dispatched=False,
                    blocked_reason="cooldown_active",
                    outcome=outcome,
                    message=scrubbed,
                )
            ok = outcome.sent
            raw_msg = outcome.message
        else:
            ok, raw_msg = _guarded_send()

        scrubbed_msg = redact_log_text(raw_msg, norm_recipients)
        if captured["uncertain"]:
            final_status = "uncertain"
        elif ok:
            final_status = "sent"
        else:
            final_status = "failed"

        updated = self.store.finalize_attempt(
            entry.id,
            status=final_status,
            detail=scrubbed_msg,
            now=self.clock(),
        )
        log_fn = logger.warning if final_status in ("failed", "uncertain") else logger.info
        log_fn(
            "Outbox finalized id=%s channel=%s outcome=%s recipients=%s detail=%s",
            updated.id,
            updated.channel,
            final_status,
            updated.recipients_redacted,
            scrubbed_msg,
        )
        return OutboxDispatchResult(
            entry=updated,
            dispatched=(final_status == "sent"),
            blocked_reason=None,
            outcome=outcome,
            message=scrubbed_msg,
        )
