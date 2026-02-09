from __future__ import annotations

from flask import Blueprint, Response, flash, redirect, render_template, request, url_for
from flask_login import current_user

from ..models import Department, Issue, ROLE_ADMIN, ROLE_STAFF, ISSUE_STATUS_RESOLVED, ISSUE_STATUS_CLOSED, ISSUE_STATUS_IN_PROGRESS
from ..security.encryption import get_encryption_manager
from ..services.issue_service import (
    create_issue,
    get_issue,
    get_issue_by_tracking_code,
    list_public_issues,
    list_public_issues_paginated,
    verify_tracking,
)
from sqlalchemy import func
from ..extensions import db

web_bp = Blueprint("web", __name__)


def get_analytics_data() -> dict:
    """Gather statistics for the home page analytics section."""
    total_issues = Issue.query.count()
    resolved_issues = Issue.query.filter(Issue.status.in_([ISSUE_STATUS_RESOLVED, ISSUE_STATUS_CLOSED])).count()
    in_progress_issues = Issue.query.filter(Issue.status == ISSUE_STATUS_IN_PROGRESS).count()
    pending_issues = total_issues - resolved_issues - in_progress_issues

    # Department-wise breakdown
    dept_stats = (
        db.session.query(
            Department.name,
            func.count(Issue.id).label("total"),
            func.sum(func.cast(Issue.status.in_([ISSUE_STATUS_RESOLVED, ISSUE_STATUS_CLOSED]), db.Integer)).label("resolved"),
            func.sum(func.cast(Issue.status == ISSUE_STATUS_IN_PROGRESS, db.Integer)).label("in_progress"),
        )
        .outerjoin(Issue, Issue.department_id == Department.id)
        .group_by(Department.id, Department.name)
        .all()
    )

    departments = []
    for name, total, resolved, in_prog in dept_stats:
        departments.append({
            "name": name,
            "total": total or 0,
            "resolved": resolved or 0,
            "in_progress": in_prog or 0,
            "pending": (total or 0) - (resolved or 0) - (in_prog or 0),
        })

    return {
        "total": total_issues,
        "resolved": resolved_issues,
        "in_progress": in_progress_issues,
        "pending": pending_issues,
        "departments": departments,
    }


@web_bp.route("/")
def home() -> str:
    issues = list_public_issues(page=1)
    analytics = get_analytics_data()
    return render_template("home.html", issues=issues, analytics=analytics)


@web_bp.route("/report", methods=["GET", "POST"])
def report_issue() -> str | Response:
    if request.method == "POST":
        try:
            user = current_user if current_user.is_authenticated else None
            issue = create_issue(request.form, request.files.getlist("attachments"), submitted_by=user)
        except ValueError as exc:
            flash(str(exc), "error")
            return render_template("report.html", departments=_department_options())

        flash("Issue submitted successfully", "success")
        return redirect(url_for("web.thank_you", issue_id=issue.id))

    return render_template("report.html", departments=_department_options())


@web_bp.route("/thank-you/<issue_id>")
def thank_you(issue_id: str) -> str:
    issue = get_issue(issue_id)
    return render_template(
        "thank_you.html",
        issue_id=issue_id,
        tracking_code=issue.tracking_code if issue else None,
        notifications_enabled=issue.notify_on_status_change if issue else False,
    )


@web_bp.route("/issues/<issue_id>")
def issue_detail(issue_id: str) -> str:
    issue = get_issue(issue_id)
    if not issue:
        flash("Issue not found", "error")
        return redirect(url_for("web.home"))

    if issue.sensitivity_flag and (not current_user.is_authenticated or current_user.role not in {ROLE_STAFF, ROLE_ADMIN}):
        flash("This issue is restricted", "error")
        return redirect(url_for("web.home"))

    encryption = get_encryption_manager()
    context = issue.to_public_dict()
    context["description"] = encryption.decrypt(issue.description_ciphertext) if not issue.sensitivity_flag else "Restricted"
    context["reporter_contact"] = None
    context["severity_level"] = issue.severity_level

    return render_template("issue_detail.html", issue=context)


@web_bp.route("/track", methods=["GET", "POST"])
def track_issue() -> str:
    issue = None
    if request.method == "POST":
        tracking_code = request.form.get("issue_id")
        contact = request.form.get("contact")
        # Try tracking code first, then UUID
        issue = get_issue_by_tracking_code(tracking_code) or get_issue(tracking_code)
        if not issue or not verify_tracking(issue, contact):
            flash("We could not find an issue matching those details.", "error")
            issue = None
        elif issue.sensitivity_flag:
            flash("This issue is being handled privately by city staff.", "info")
        else:
            encryption = get_encryption_manager()
            issue_data = issue.to_public_dict()
            issue_data["description"] = encryption.decrypt(issue.description_ciphertext)
            issue = issue_data
    return render_template("track.html", issue=issue)


@web_bp.route("/public-issues")
def public_tracker_page() -> str:
    page = request.args.get("page", default=1, type=int)
    issues, pagination = list_public_issues_paginated(page=page)
    return render_template("public_tracker.html", issues=issues, pagination=pagination)


def _department_options() -> list[Department]:
    departments = Department.query.order_by(Department.name.asc()).all()
    if departments:
        return departments
    return []
