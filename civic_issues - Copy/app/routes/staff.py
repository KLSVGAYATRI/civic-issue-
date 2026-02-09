from __future__ import annotations

from flask import Blueprint, abort, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from ..models import (
    ISSUE_STATUS_IN_PROGRESS,
    ISSUE_STATUS_ON_HOLD,
    ISSUE_STATUS_RESOLVED,
    ROLE_ADMIN,
    ROLE_STAFF,
    User,
)
from ..security.encryption import get_encryption_manager
from ..services import issue_service


def _require_staff():
    if current_user.is_anonymous or current_user.role not in {ROLE_STAFF, ROLE_ADMIN}:
        abort(403)


staff_bp = Blueprint("staff", __name__, template_folder="../templates")


@staff_bp.before_request
def ensure_staff_login():
    if request.endpoint and request.endpoint.startswith("staff."):
        if not current_user.is_authenticated:
            return redirect(url_for("auth.login", next=request.path))
        _require_staff()
    return None


@staff_bp.route("/dashboard")
@login_required
def dashboard():
    _require_staff()
    assignments = issue_service.list_staff_queue(current_user)
    counts = {
        "total": len(assignments),
        "in_progress": sum(1 for item in assignments if item.status == ISSUE_STATUS_IN_PROGRESS),
        "on_hold": sum(1 for item in assignments if item.status == ISSUE_STATUS_ON_HOLD),
        "resolved": sum(1 for item in assignments if item.status == ISSUE_STATUS_RESOLVED),
    }
    return render_template("staff/dashboard.html", issues=assignments, counts=counts)


@staff_bp.route("/issues/<uuid:issue_id>")
@login_required
def issue_detail(issue_id):
    _require_staff()
    issue = issue_service.get_issue(issue_id)
    if not issue:
        abort(404)
    if current_user.role != ROLE_ADMIN and issue.department_id != current_user.department_id:
        abort(403)

    encryption = get_encryption_manager()
    context = issue.to_admin_dict()
    context["description"] = encryption.decrypt(issue.description_ciphertext)
    context["reporter_contact"] = encryption.decrypt(issue.reporter_contact_ciphertext)
    context["reporter_name"] = encryption.decrypt(issue.reporter_name_ciphertext)

    teammates = []
    if current_user.department:
        teammates = (
            User.query.filter(
                User.department_id == current_user.department_id,
                User.is_active.is_(True),
            )
            .order_by(User.full_name.asc())
            .all()
        )

    return render_template("staff/issue_detail.html", issue=issue, view=context, teammates=teammates)


@staff_bp.post("/issues/<uuid:issue_id>/status")
@login_required
def update_status(issue_id):
    _require_staff()
    issue = issue_service.get_issue(issue_id)
    if not issue:
        abort(404)
    if current_user.role != ROLE_ADMIN and issue.department_id != current_user.department_id:
        abort(403)

    new_status = request.form.get("status")
    note = request.form.get("note")
    if not new_status:
        flash("Status is required", "error")
        return redirect(url_for("staff.issue_detail", issue_id=issue_id))

    issue_service.transition_issue(issue, new_status, actor=current_user, note=note)
    flash("Status updated", "success")
    return redirect(url_for("staff.issue_detail", issue_id=issue_id))


@staff_bp.post("/issues/<uuid:issue_id>/assign")
@login_required
def assign_issue(issue_id):
    _require_staff()
    issue = issue_service.get_issue(issue_id)
    if not issue:
        abort(404)
    if current_user.role != ROLE_ADMIN and issue.department_id != current_user.department_id:
        abort(403)

    assignee_id = request.form.get("assignee_id")
    if not assignee_id:
        flash("Select an assignee", "error")
        return redirect(url_for("staff.issue_detail", issue_id=issue_id))

    issue_service.assign_issue(issue, assignee_id, actor=current_user)
    flash("Issue reassigned", "success")
    return redirect(url_for("staff.issue_detail", issue_id=issue_id))
