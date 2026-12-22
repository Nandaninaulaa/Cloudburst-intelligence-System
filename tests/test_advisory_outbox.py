"""Tests for the manually approved advisory outbox (issue #68).

All tests run with local SQLite files and fake SMTP/SMS senders; no real
credentials or network requests are used.
"""

from __future__ import annotations

import logging
import smtplib
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from src.prediction.advisory_cooldown import (
    AdvisoryCooldownService,
    InMemoryCooldownStore,
)
from src.prediction.advisory_outbox import (
    AdvisoryOutboxService,
    SQLiteOutboxStore,
    UncertainDeliveryError,
    build_idempotency_key,
    redact_email,
    redact_log_text,
    redact_phone,
)

START = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
ADVISORY_BODY = (
    "MODEL-GENERATED ADVISORY ONLY — NOT AN OFFICIAL WARNING.\n"
    "Location: Dehradun, India\n"
    "Check official IMD / SDMA updates; do not use for evacuation."
)


class FakeClock:
    def __init__(self, now=START):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, **kwargs):
        self.now += timedelta(**kwargs)


class FakeTransport:
    """Thread-safe fake SMTP/SMS sender for testing."""

    def __init__(self, outcomes=None):
        self._outcomes = list(outcomes) if outcomes is not None else [(True, "Sent")]
        self._lock = threading.Lock()
        self.calls = 0

    def __call__(self):
        with self._lock:
            self.calls += 1
            idx = min(self.calls - 1, len(self._outcomes) - 1)
            item = self._outcomes[idx]
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            return item()
        return item


@pytest.fixture
def outbox_env(tmp_path):
    clock = FakeClock()
    db_path = tmp_path / "outbox.sqlite3"
    store = SQLiteOutboxStore(db_path)
    cooldown = AdvisoryCooldownService(
        InMemoryCooldownStore(), timedelta(minutes=30), clock=clock
    )
    service = AdvisoryOutboxService(store, cooldown_service=cooldown, clock=clock)
    return store, cooldown, service, clock, db_path


def _create_and_approve(
    service: AdvisoryOutboxService,
    *,
    channel: str = "email",
    severity: str = "HIGH",
    subject: str = "CloudBurst advisory (not official) — Dehradun, India",
    body: str = ADVISORY_BODY,
    recipients=("alice@example.com",),
    scope: str = "",
):
    entry = service.create_draft(
        location="Dehradun, India",
        channel=channel,
        severity=severity,
        subject=subject,
        body=body,
        recipients=recipients,
        scope=scope,
    )
    return service.approve(
        entry.id,
        approved_by="operator-utkarsh",
        location="Dehradun, India",
        channel=channel,
        severity=severity,
        subject=subject,
        body=body,
        recipients=recipients,
    )


def test_draft_cannot_send_without_explicit_human_approval(outbox_env):
    _, _, service, _, _ = outbox_env
    draft = service.create_draft(
        location="Dehradun, India",
        channel="email",
        severity="HIGH",
        subject="CloudBurst advisory (not official)",
        body=ADVISORY_BODY,
        recipients=["alice@example.com"],
    )
    assert draft.status == "draft"

    sender = FakeTransport()
    res = service.dispatch(
        draft.id,
        location="Dehradun, India",
        channel="email",
        severity="HIGH",
        subject="CloudBurst advisory (not official)",
        body=ADVISORY_BODY,
        recipients=["alice@example.com"],
        send_fn=sender,
    )
    assert res.dispatched is False
    assert res.blocked_reason == "approval_required"
    assert sender.calls == 0


def test_changing_message_or_recipients_rejects_prior_approval(outbox_env):
    _, _, service, _, _ = outbox_env
    entry = _create_and_approve(service)
    assert entry.status == "approved"

    sender = FakeTransport()
    with pytest.raises(ValueError, match="Payload hash mismatch"):
        service.dispatch(
            entry.id,
            location="Dehradun, India",
            channel="email",
            severity="HIGH",
            subject="CloudBurst advisory (not official) — Dehradun, India",
            body=ADVISORY_BODY + "\nTAMPERED",
            recipients=["alice@example.com"],
            send_fn=sender,
        )
    with pytest.raises(ValueError, match="Payload hash mismatch"):
        service.dispatch(
            entry.id,
            location="Dehradun, India",
            channel="email",
            severity="HIGH",
            subject="CloudBurst advisory (not official) — Dehradun, India",
            body=ADVISORY_BODY,
            recipients=["alice@example.com", "bob@example.com"],
            send_fn=sender,
        )
    assert sender.calls == 0


def test_double_click_is_idempotent_and_blocks_second_send(outbox_env):
    store, _, service, _, _ = outbox_env
    entry = _create_and_approve(service, recipients=["alice@example.com"])
    sender = FakeTransport([(True, "Sent to 1 recipient(s)")])

    first = service.dispatch(
        entry.id,
        location="Dehradun, India",
        channel="email",
        severity="HIGH",
        subject=entry.subject,
        body=ADVISORY_BODY,
        recipients=["alice@example.com"],
        send_fn=sender,
    )
    second = service.dispatch(
        entry.id,
        location="Dehradun, India",
        channel="email",
        severity="HIGH",
        subject=entry.subject,
        body=ADVISORY_BODY,
        recipients=["alice@example.com"],
        send_fn=sender,
    )

    assert first.dispatched is True
    assert first.entry.status == "sent"
    assert second.dispatched is False
    assert second.blocked_reason == "already_sent"
    assert sender.calls == 1
    assert len(store.list_attempts(entry.id)) == 1


def test_concurrent_dispatch_allows_only_one_worker_to_send(outbox_env):
    _, _, service, _, _ = outbox_env
    entry = _create_and_approve(service, recipients=["alice@example.com"])

    entered = threading.Event()
    release = threading.Event()
    call_count = 0
    count_lock = threading.Lock()

    def slow_send():
        nonlocal call_count
        with count_lock:
            call_count += 1
        entered.set()
        release.wait(timeout=3)
        return True, "Sent to 1 recipient(s)"

    barrier = threading.Barrier(2)
    results = []

    def worker():
        barrier.wait(timeout=3)
        res = service.dispatch(
            entry.id,
            location="Dehradun, India",
            channel="email",
            severity="HIGH",
            subject=entry.subject,
            body=ADVISORY_BODY,
            recipients=["alice@example.com"],
            send_fn=slow_send,
        )
        results.append(res)

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    entered.wait(timeout=3)
    release.set()
    t1.join(timeout=3)
    t2.join(timeout=3)

    assert call_count == 1
    dispatched = [r for r in results if r.dispatched]
    blocked = [r for r in results if not r.dispatched]
    assert len(dispatched) == 1
    assert len(blocked) == 1
    assert blocked[0].blocked_reason in ("already_sending", "already_sent", "concurrent_conflict")


def test_partial_failure_records_per_channel_and_allows_failed_channel_retry(outbox_env):
    _, cooldown, service, _, _ = outbox_env
    email_entry = _create_and_approve(service, channel="email", recipients=["alice@example.com"])
    sms_entry = _create_and_approve(service, channel="sms", recipients=["+919876543210"])

    email_sender = FakeTransport([(True, "Sent to 1 recipient(s)")])
    sms_sender = FakeTransport([(False, "Twilio 503"), (True, "SMS Sent")])

    email_res = service.dispatch(
        email_entry.id,
        location="Dehradun, India",
        channel="email",
        severity="HIGH",
        subject=email_entry.subject,
        body=ADVISORY_BODY,
        recipients=["alice@example.com"],
        send_fn=email_sender,
    )
    sms_res_1 = service.dispatch(
        sms_entry.id,
        location="Dehradun, India",
        channel="sms",
        severity="HIGH",
        subject=sms_entry.subject,
        body=ADVISORY_BODY,
        recipients=["+919876543210"],
        send_fn=sms_sender,
    )

    assert email_res.dispatched is True and email_res.entry.status == "sent"
    assert sms_res_1.dispatched is False and sms_res_1.entry.status == "failed"
    assert cooldown.check("Dehradun, India", "email", "HIGH").allowed is False
    assert cooldown.check("Dehradun, India", "sms", "HIGH").allowed is True

    # Retry: email must remain idempotently blocked; failed SMS retries and succeeds.
    email_res_retry = service.dispatch(
        email_entry.id,
        location="Dehradun, India",
        channel="email",
        severity="HIGH",
        subject=email_entry.subject,
        body=ADVISORY_BODY,
        recipients=["alice@example.com"],
        send_fn=email_sender,
    )
    sms_res_2 = service.dispatch(
        sms_entry.id,
        location="Dehradun, India",
        channel="sms",
        severity="HIGH",
        subject=sms_entry.subject,
        body=ADVISORY_BODY,
        recipients=["+919876543210"],
        send_fn=sms_sender,
    )
    assert email_res_retry.blocked_reason == "already_sent"
    assert email_sender.calls == 1
    assert sms_res_2.dispatched is True and sms_res_2.entry.status == "sent"
    assert sms_sender.calls == 2


def test_uncertain_delivery_is_never_automatically_retried(outbox_env):
    store, cooldown, service, _, _ = outbox_env
    entry = _create_and_approve(service, channel="email", recipients=["alice@example.com"])
    sender = FakeTransport(
        [smtplib.SMTPServerDisconnected("Connection dropped mid-DATA"), (True, "Sent")]
    )

    first = service.dispatch(
        entry.id,
        location="Dehradun, India",
        channel="email",
        severity="HIGH",
        subject=entry.subject,
        body=ADVISORY_BODY,
        recipients=["alice@example.com"],
        send_fn=sender,
    )
    second = service.dispatch(
        entry.id,
        location="Dehradun, India",
        channel="email",
        severity="HIGH",
        subject=entry.subject,
        body=ADVISORY_BODY,
        recipients=["alice@example.com"],
        send_fn=sender,
        override_cooldown=True,
    )

    assert first.dispatched is False
    assert first.entry.status == "uncertain"
    assert second.dispatched is False
    assert second.blocked_reason == "uncertain_delivery"
    assert sender.calls == 1
    # Uncertain delivery did not lock cooldown, yet cannot auto-retry.
    assert cooldown.check("Dehradun, India", "email", "HIGH").allowed is True
    attempts = store.list_attempts(entry.id)
    assert len(attempts) == 1 and attempts[0].outcome == "uncertain"


def test_restart_recovery_reconciles_inflight_sending_to_uncertain(outbox_env):
    store, cooldown, service, clock, db_path = outbox_env
    entry = _create_and_approve(service, channel="email", recipients=["alice@example.com"])
    sent_entry = _create_and_approve(
        service, channel="sms", recipients=["+919876543210"]
    )
    service.dispatch(
        sent_entry.id,
        location="Dehradun, India",
        channel="sms",
        severity="HIGH",
        subject=sent_entry.subject,
        body=ADVISORY_BODY,
        recipients=["+919876543210"],
        send_fn=FakeTransport([(True, "SMS Sent")]),
    )

    # Simulate an unclean process crash while email entry was mid-flight in 'sending'.
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE advisory_outbox SET status = 'sending', attempts = 1 WHERE id = ?",
            (entry.id,),
        )

    restarted_store = SQLiteOutboxStore(db_path)
    restarted_service = AdvisoryOutboxService(
        restarted_store, cooldown_service=cooldown, clock=clock
    )

    recovered = restarted_store.get(entry.id)
    persisted_sent = restarted_store.get(sent_entry.id)
    assert recovered is not None and recovered.status == "uncertain"
    assert persisted_sent is not None and persisted_sent.status == "sent"

    sender = FakeTransport()
    retry_after_restart = restarted_service.dispatch(
        entry.id,
        location="Dehradun, India",
        channel="email",
        severity="HIGH",
        subject=entry.subject,
        body=ADVISORY_BODY,
        recipients=["alice@example.com"],
        send_fn=sender,
    )
    assert retry_after_restart.dispatched is False
    assert retry_after_restart.blocked_reason == "uncertain_delivery"
    assert sender.calls == 0


def test_recipient_details_are_redacted_in_store_and_logs(outbox_env, caplog):
    store, _, service, _, _ = outbox_env
    raw_email = "secret.operator@example.org"
    raw_phone = "+919876543210"

    with caplog.at_level(logging.INFO, logger="src.prediction.advisory_outbox"):
        email_entry = _create_and_approve(
            service, channel="email", recipients=[raw_email]
        )
        service.dispatch(
            email_entry.id,
            location="Dehradun, India",
            channel="email",
            severity="HIGH",
            subject=email_entry.subject,
            body=ADVISORY_BODY,
            recipients=[raw_email],
            send_fn=FakeTransport([(False, f"SMTP rejected {raw_email}")]),
        )
        sms_entry = _create_and_approve(service, channel="sms", recipients=[raw_phone])
        service.dispatch(
            sms_entry.id,
            location="Dehradun, India",
            channel="sms",
            severity="HIGH",
            subject=sms_entry.subject,
            body=ADVISORY_BODY,
            recipients=[raw_phone],
            send_fn=FakeTransport([(True, f"Delivered to {raw_phone}")]),
        )

    assert raw_email not in caplog.text
    assert raw_phone not in caplog.text
    loaded_email = store.get(email_entry.id)
    loaded_sms = store.get(sms_entry.id)
    assert raw_email not in loaded_email.recipients_redacted
    assert raw_email not in loaded_email.last_message
    assert raw_phone not in loaded_sms.recipients_redacted
    assert raw_phone not in loaded_sms.last_message
    assert redact_email(raw_email) == "se***@example.org"
    assert redact_phone(raw_phone) == "***3210"
    assert "se***@example.org" in redact_log_text(f"Sent to {raw_email}", [raw_email])


def test_app_render_manual_advisory_send_requires_explicit_approval_and_prevents_double_click(tmp_path):
    from tests import test_app_core as app_core_test
    from src.prediction.advisory_cooldown import AdvisoryCooldownService

    app = app_core_test.app
    clock = FakeClock()
    cooldown = AdvisoryCooldownService(
        InMemoryCooldownStore(), timedelta(minutes=30), clock=clock
    )
    outbox = AdvisoryOutboxService(
        SQLiteOutboxStore(tmp_path / "ui_outbox.sqlite3"),
        cooldown_service=cooldown,
        clock=clock,
    )

    warnings = []
    successes = []
    with patch.object(app, "get_advisory_cooldown_service", return_value=cooldown), \
         patch.object(app, "get_advisory_outbox_service", return_value=outbox), \
         patch.object(app.st, "button", return_value=True), \
         patch.object(app.st, "checkbox", return_value=False), \
         patch.object(app.st, "warning", side_effect=warnings.append), \
         patch.object(app.smtplib, "SMTP") as smtp:
        app.render_manual_advisory_send(
            entry_key="dashboard_advisory",
            button_label="Send",
            subject="CloudBurst advisory (not official) — Dehradun",
            body=ADVISORY_BODY,
            location="Dehradun",
            severity="HIGH",
            email_recipients=["alice@example.com"],
            sms_to=None,
        )
    smtp.assert_not_called()
    assert any("Approve exact advisory message and recipients" in w for w in warnings)

    warnings.clear()
    with patch.object(app, "get_advisory_cooldown_service", return_value=cooldown), \
         patch.object(app, "get_advisory_outbox_service", return_value=outbox), \
         patch.object(app.st, "button", return_value=True), \
         patch.object(app.st, "checkbox", side_effect=lambda label, **kw: "Approve exact" in label), \
         patch.object(app.st, "success", side_effect=successes.append), \
         patch.object(app.st, "warning", side_effect=warnings.append), \
         patch.object(app.smtplib, "SMTP") as smtp:
        app.render_manual_advisory_send(
            entry_key="dashboard_advisory",
            button_label="Send",
            subject="CloudBurst advisory (not official) — Dehradun",
            body=ADVISORY_BODY,
            location="Dehradun",
            severity="HIGH",
            email_recipients=["alice@example.com"],
            sms_to=None,
        )
        # Simulated double-click on the same approved payload must not resend SMTP.
        app.render_manual_advisory_send(
            entry_key="dashboard_advisory",
            button_label="Send",
            subject="CloudBurst advisory (not official) — Dehradun",
            body=ADVISORY_BODY,
            location="Dehradun",
            severity="HIGH",
            email_recipients=["alice@example.com"],
            sms_to=None,
        )
    assert smtp.call_count == 1
    assert len(successes) == 1
    assert any("Already sent" in w for w in warnings)


def test_deterministic_idempotency_key_and_payload_isolation():
    k1 = build_idempotency_key(
        "Dehradun,  India", "email", "HIGH", "Sub", ADVISORY_BODY, ["a@b.com", "c@d.com"]
    )
    k2 = build_idempotency_key(
        "dehradun,india", "email", "HIGH", "Sub", ADVISORY_BODY, ["c@d.com", "a@b.com"]
    )
    k3 = build_idempotency_key(
        "dehradun,india", "email", "HIGH", "Sub", ADVISORY_BODY, ["a@b.com"]
    )
    assert k1 == k2
    assert k1 != k3
