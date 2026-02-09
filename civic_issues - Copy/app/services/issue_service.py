from __future__ import annotations

import os
import re
from typing import Iterable, Optional
from uuid import UUID

from flask import current_app
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from ..extensions import db
from ..ml.classifier import predict_department
from ..ml.extractor import extract_metadata
from ..ml.sensitivity import detect_sensitivity
from ..models import (
    Department,
    Issue,
    IssueHistory,
    ISSUE_STATUS_CLOSED,
    ISSUE_STATUS_IN_PROGRESS,
    ISSUE_STATUS_NEW,
    ISSUE_STATUS_ON_HOLD,
    ISSUE_STATUS_QUEUE,
    ISSUE_STATUS_RESOLVED,
    ROLE_ADMIN,
    ROLE_STAFF,
    SENSITIVITY_NORMAL,
    SENSITIVITY_RESTRICTED,
    User,
)
VALID_STATUSES = {
    ISSUE_STATUS_NEW,
    ISSUE_STATUS_QUEUE,
    ISSUE_STATUS_IN_PROGRESS,
    ISSUE_STATUS_ON_HOLD,
    ISSUE_STATUS_RESOLVED,
    ISSUE_STATUS_CLOSED,
}

from ..security.encryption import get_encryption_manager
from .audit_service import record_action
from .notification_service import send_issue_created_notification, send_status_update_notification


def create_issue(
    form_payload: dict,
    attachments: Iterable[FileStorage] | None = None,
    submitted_by: Optional["User"] = None,
) -> Issue:
    encryption = get_encryption_manager()

    title = form_payload.get("title", "").strip()
    description = form_payload.get("description", "").strip()
    location = form_payload.get("location", "").strip()
    reporter_contact = form_payload.get("reporter_contact")
    reporter_name = form_payload.get("reporter_name")
    notification_email = form_payload.get("notification_email", "").strip()
    notify_on_status_change = form_payload.get("notify_on_status_change", False)

    if not title or not description or not location:
        raise ValueError("title, description, and location are required")

    prediction = predict_department(title, description, location)
    metadata = extract_metadata(title, description, location)
    sensitivity = detect_sensitivity(title, description)

    department = _get_or_create_department(prediction.department_name)

    saved_attachments = _save_attachments(attachments or [])

    severity_level = _severity_bucket(metadata.severity_score, metadata.high_priority_reasons)
    sensitivity_level = SENSITIVITY_RESTRICTED if sensitivity.is_sensitive else SENSITIVITY_NORMAL

    issue = Issue(
        title=title,
        description_ciphertext=encryption.encrypt(description),
        location=location,
        reporter_name_ciphertext=encryption.encrypt(reporter_name),
        reporter_contact_ciphertext=encryption.encrypt(reporter_contact),
        notification_email_ciphertext=encryption.encrypt(notification_email) if notification_email else None,
        notify_on_status_change=bool(notify_on_status_change and notification_email),
        attachments=saved_attachments,
        severity_score=metadata.severity_score,
        priority_score=_calculate_priority(metadata.priority_score, sensitivity.is_sensitive),
        severity_level=severity_level,
        sensitivity_flag=sensitivity.is_sensitive,
        sensitivity_reason=sensitivity.reason,
        sensitivity_level=sensitivity_level,
        assigned_department_confidence=prediction.confidence,
        department=department,
        submitted_by=submitted_by,
    )

    db.session.add(issue)
    db.session.flush()

    history = IssueHistory(
        issue=issue,
        changed_by_user_id=getattr(submitted_by, "id", None),
        from_status=None,
        to_status=issue.status,
        note="Issue submitted",
    )
    db.session.add(history)
    db.session.commit()

    record_action(
        issue,
        actor="system",
        action="issue_created",
        department=department.name,
        confidence=prediction.confidence,
        keywords=prediction.matched_keywords,
    )

    if sensitivity.is_sensitive:
        record_action(issue, actor="classifier", action="sensitivity_flagged", reason=sensitivity.reason)

    if metadata.high_priority_reasons:
        record_action(
            issue,
            actor="classifier",
            action="priority_assessed",
            reasons=metadata.high_priority_reasons,
        )

    # Send confirmation email if notifications are enabled
    if issue.notify_on_status_change:
        send_issue_created_notification(issue)

    return issue


def _get_or_create_department(name: str) -> Department:
    department = Department.query.filter_by(name=name).one_or_none()
    if department:
        return department

    department = Department(name=name, slug=_slugify(name))
    db.session.add(department)
    db.session.commit()
    return department


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "general"


def _calculate_priority(base_priority: float, is_sensitive: bool) -> float:
    bump = 0.15 if is_sensitive else 0.0
    return min(1.0, round(base_priority + bump, 2))


def _save_attachments(files: Iterable[FileStorage]) -> list[dict]:
    allowed_extensions = current_app.config.get("ALLOWED_EXTENSIONS", set())
    upload_folder = current_app.config["UPLOAD_FOLDER"]
    saved: list[dict] = []

    for file_storage in files:
        if not file_storage or not file_storage.filename:
            continue
        filename = secure_filename(file_storage.filename)
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        if allowed_extensions and ext not in allowed_extensions:
            continue
        filepath = os.path.join(upload_folder, filename)
        file_storage.save(filepath)
        saved.append({"filename": filename, "path": filepath})

    return saved


def list_public_issues(page: int = 1) -> list[dict]:
    page_size = current_app.config.get("PUBLIC_TRACKER_PAGE_SIZE", 25)
    query = (
        Issue.query.filter_by(sensitivity_flag=False)
        .order_by(Issue.priority_score.desc(), Issue.created_at.desc())
        .limit(page_size)
        .offset((page - 1) * page_size)
    )
    return [issue.to_public_dict() for issue in query]


def list_public_issues_paginated(page: int = 1) -> tuple[list[dict], "Pagination"]:
    """Return paginated list of public (non-sensitive) issues with pagination object."""
    page_size = current_app.config.get("PUBLIC_TRACKER_PAGE_SIZE", 25)
    pagination = (
        Issue.query.filter_by(sensitivity_flag=False)
        .order_by(Issue.priority_score.desc(), Issue.created_at.desc())
        .paginate(page=page, per_page=page_size, error_out=False)
    )
    return [issue.to_public_dict() for issue in pagination.items], pagination


def list_department_issues(slug: str) -> tuple[Department, list[Issue]]:
    department = Department.query.filter_by(slug=slug).one_or_none()
    if not department:
        raise LookupError(f"Unknown department slug: {slug}")

    issues = department.issues.order_by(
        Issue.sensitivity_flag.desc(), Issue.priority_score.desc(), Issue.created_at.asc()
    ).all()
    return department, issues


def get_issue(issue_id: str | UUID | None) -> Issue | None:
    if not issue_id:
        return None
    try:
        normalized = issue_id if isinstance(issue_id, UUID) else UUID(str(issue_id))
    except ValueError:
        return None
    return db.session.get(Issue, normalized)


def get_issue_by_tracking_code(tracking_code: str | None) -> Issue | None:
    """Find issue by its 12-character tracking code."""
    if not tracking_code:
        return None
    return Issue.query.filter_by(tracking_code=tracking_code.strip()).first()


def list_staff_queue(user: "User") -> list[Issue]:
    if user.role not in {ROLE_STAFF, ROLE_ADMIN}:
        return []
    query = Issue.query
    if user.role != ROLE_ADMIN:
        query = query.filter(Issue.department_id == user.department_id)
    return (
        query.order_by(
            Issue.status.asc(),
            Issue.priority_score.desc(),
            Issue.severity_score.desc(),
            Issue.created_at.asc(),
        )
        .limit(200)
        .all()
    )


def verify_tracking(issue: Issue, contact_value: str | None) -> bool:
    if not contact_value:
        return False
    encryption = get_encryption_manager()
    stored = encryption.decrypt(issue.reporter_contact_ciphertext)
    return stored and stored.strip().lower() == contact_value.strip().lower()


def transition_issue(
    issue: Issue,
    new_status: str,
    actor: User | str | None = None,
    note: str | None = None,
) -> Issue:
    if new_status not in VALID_STATUSES:
        raise ValueError(f"Unsupported status '{new_status}'")

    previous = issue.status
    issue.status = new_status
    db.session.add(issue)

    history = IssueHistory(
        issue=issue,
        changed_by_user_id=actor.id if isinstance(actor, User) else None,
        from_status=previous,
        to_status=new_status,
        note=note,
    )
    db.session.add(history)
    record_action(
        issue,
        actor=actor.email if isinstance(actor, User) else actor or "system",
        action="status_changed",
        previous_status=previous,
        new_status=new_status,
        note=note,
    )
    db.session.commit()

    # Send email notification for status change
    send_status_update_notification(issue, previous, new_status, note)

    return issue


def assign_issue(issue: Issue, assignee_id: str, actor: User | None = None) -> Issue:
    try:
        assignee_pk = int(assignee_id)
    except (TypeError, ValueError):
        raise ValueError("Invalid assignee id")

    assignee = db.session.get(User, assignee_pk)
    if not assignee:
        raise LookupError("User not found")

    issue.assigned_to = assignee
    db.session.add(issue)

    history = IssueHistory(
        issue=issue,
        changed_by_user_id=getattr(actor, "id", None),
        from_status=issue.status,
        to_status=issue.status,
        note=f"Assigned to {assignee.full_name}",
    )
    db.session.add(history)
    record_action(
        issue,
        actor=getattr(actor, "email", actor) if actor else "system",
        action="issue_assigned",
        assignee=assignee.email,
    )
    db.session.commit()
    return issue


def _severity_bucket(score: float, reasons: list[str]) -> str:
    if score >= 0.75 or any("critical" in reason for reason in reasons):
        return "critical"
    if score >= 0.5:
        return "high"
    if score >= 0.35:
        return "medium"
    return "low"


def update_issue_status(
    issue: Issue,
    new_status: str,
    actor: User | str | None = None,
    note: str | None = None,
) -> Issue:
    """Backwards-compatible wrapper used by the legacy REST API."""

    return transition_issue(issue, new_status, actor=actor, note=note)
