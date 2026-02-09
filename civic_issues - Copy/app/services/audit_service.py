from __future__ import annotations

from ..extensions import db
from ..models import AuditLog, Issue


def record_action(issue: Issue, actor: str, action: str, **details) -> None:
    entry = AuditLog(issue_id=issue.id, actor=actor, action=action, details=details)
    db.session.add(entry)
    db.session.commit()
