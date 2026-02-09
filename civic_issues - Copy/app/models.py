from __future__ import annotations

import uuid
from datetime import datetime

from flask_login import UserMixin
from werkzeug.security import check_password_hash, generate_password_hash

from sqlalchemy.dialects.postgresql import UUID

from .extensions import db


ROLE_CITIZEN = "citizen"
ROLE_STAFF = "staff"
ROLE_ADMIN = "admin"

ISSUE_STATUS_NEW = "pending_ml"
ISSUE_STATUS_QUEUE = "queued"
ISSUE_STATUS_IN_PROGRESS = "in_progress"
ISSUE_STATUS_ON_HOLD = "on_hold"
ISSUE_STATUS_RESOLVED = "resolved"
ISSUE_STATUS_CLOSED = "closed"

SENSITIVITY_NORMAL = "normal"
SENSITIVITY_RESTRICTED = "restricted"


class TimestampMixin:
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    updated_at = db.Column(
        db.DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False,
    )


class User(UserMixin, TimestampMixin, db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(255), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    full_name = db.Column(db.String(180), nullable=False)
    role = db.Column(db.String(32), nullable=False, default=ROLE_CITIZEN)
    department_id = db.Column(db.Integer, db.ForeignKey("departments.id"))
    is_active = db.Column(db.Boolean, default=True, nullable=False)
    last_login_at = db.Column(db.DateTime)

    department = db.relationship("Department", back_populates="staff", lazy="joined")

    def set_password(self, password: str) -> None:
        self.password_hash = generate_password_hash(password)

    def check_password(self, password: str) -> bool:
        return check_password_hash(self.password_hash, password)


class Department(db.Model):
    __tablename__ = "departments"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), unique=True, nullable=False)
    slug = db.Column(db.String(120), unique=True, nullable=False)
    description = db.Column(db.String(255))
    contact_email = db.Column(db.String(120))
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    issues = db.relationship("Issue", back_populates="department", lazy="dynamic")
    staff = db.relationship("User", back_populates="department", lazy="dynamic")

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"<Department {self.name}>"


class Issue(TimestampMixin, db.Model):
    __tablename__ = "issues"

    id = db.Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    title = db.Column(db.String(180), nullable=False)
    description_ciphertext = db.Column(db.LargeBinary, nullable=False)
    location = db.Column(db.String(255), nullable=False)
    reporter_name_ciphertext = db.Column(db.LargeBinary)
    reporter_contact_ciphertext = db.Column(db.LargeBinary)
    notification_email_ciphertext = db.Column(db.LargeBinary)  # Encrypted email for status notifications
    notify_on_status_change = db.Column(db.Boolean, default=False, nullable=False)
    attachments = db.Column(db.JSON, default=list)
    severity_score = db.Column(db.Float, default=0.0)
    priority_score = db.Column(db.Float, default=0.0)
    status = db.Column(db.String(40), default=ISSUE_STATUS_NEW, nullable=False)
    sensitivity_flag = db.Column(db.Boolean, default=False, nullable=False)
    sensitivity_reason = db.Column(db.String(255))
    sensitivity_level = db.Column(db.String(32), default=SENSITIVITY_NORMAL, nullable=False)
    assigned_department_confidence = db.Column(db.Float, default=0.0)
    severity_level = db.Column(db.String(32), default="medium", nullable=False)
    tracking_code = db.Column(db.String(12), unique=True, nullable=False, default=lambda: uuid.uuid4().hex[:12])

    department_id = db.Column(db.Integer, db.ForeignKey("departments.id"))
    department = db.relationship("Department", back_populates="issues")

    submitted_by_user_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    assigned_to_user_id = db.Column(db.Integer, db.ForeignKey("users.id"))

    submitted_by = db.relationship("User", foreign_keys=[submitted_by_user_id], backref="submitted_issues")
    assigned_to = db.relationship("User", foreign_keys=[assigned_to_user_id], backref="assigned_issues")
    history = db.relationship(
        "IssueHistory",
        back_populates="issue",
        cascade="all, delete-orphan",
        order_by="IssueHistory.created_at",
    )

    def to_public_dict(self) -> dict:
        return {
            "id": str(self.id),
            "title": self.title,
            "location": self.location,
            "status": self.status,
            "department": self.department.name if self.department else None,
            "severity_score": self.severity_score,
            "priority_score": self.priority_score,
            "created_at": self.created_at.isoformat(),
            "severity_level": self.severity_level,
        }

    def to_admin_dict(self) -> dict:
        data = self.to_public_dict()
        data.update(
            {
                "sensitivity_flag": self.sensitivity_flag,
                "sensitivity_reason": self.sensitivity_reason,
                "sensitivity_level": self.sensitivity_level,
                "attachments": self.attachments,
                "assigned_department_confidence": self.assigned_department_confidence,
                "updated_at": self.updated_at.isoformat(),
                "tracking_code": self.tracking_code,
            }
        )
        return data


class IssueHistory(db.Model):
    __tablename__ = "issue_history"

    id = db.Column(db.Integer, primary_key=True)
    issue_id = db.Column(UUID(as_uuid=True), db.ForeignKey("issues.id"), nullable=False)
    changed_by_user_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    from_status = db.Column(db.String(40))
    to_status = db.Column(db.String(40))
    note = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    issue = db.relationship("Issue", back_populates="history")
    actor = db.relationship("User")


class AuditLog(db.Model):
    __tablename__ = "audit_logs"

    id = db.Column(db.Integer, primary_key=True)
    issue_id = db.Column(UUID(as_uuid=True), db.ForeignKey("issues.id"), nullable=False)
    actor = db.Column(db.String(120), nullable=False)
    action = db.Column(db.String(120), nullable=False)
    details = db.Column(db.JSON, default=dict)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    issue = db.relationship("Issue", backref="audit_entries")

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"<AuditLog {self.action} on {self.issue_id}>"
