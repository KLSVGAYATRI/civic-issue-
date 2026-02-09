from __future__ import annotations

from flask import Blueprint, abort, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from ..extensions import db
from ..models import AuditLog, Department, ROLE_ADMIN, ROLE_STAFF, User

admin_bp = Blueprint("admin", __name__)


def _require_admin():
    if current_user.is_anonymous or current_user.role != ROLE_ADMIN:
        abort(403)


@admin_bp.before_request
def ensure_admin():
    if request.endpoint and request.endpoint.startswith("admin."):
        if not current_user.is_authenticated:
            return redirect(url_for("auth.login", next=request.path))
        _require_admin()
    return None


@admin_bp.route("/")
@login_required
def dashboard():
    _require_admin()
    stats = {
        "departments": Department.query.count(),
        "staff": User.query.filter(User.role == ROLE_STAFF).count(),
        "admins": User.query.filter(User.role == ROLE_ADMIN).count(),
    }
    return render_template("admin/dashboard.html", stats=stats)


@admin_bp.route("/departments", methods=["GET", "POST"])
@login_required
def manage_departments():
    _require_admin()
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        slug = request.form.get("slug", "").strip().lower()
        description = request.form.get("description")
        contact_email = request.form.get("contact_email")
        if not name or not slug:
            flash("Name and slug are required", "error")
        else:
            department = Department(name=name, slug=slug, description=description, contact_email=contact_email)
            db.session.add(department)
            db.session.commit()
            flash("Department created", "success")
            return redirect(url_for("admin.manage_departments"))
    departments = Department.query.order_by(Department.name.asc()).all()
    return render_template("admin/departments.html", departments=departments)


@admin_bp.post("/departments/<int:department_id>/toggle")
@login_required
def toggle_department(department_id: int):
    _require_admin()
    department = db.session.get(Department, department_id)
    if not department:
        abort(404)
    department.is_active = not department.is_active
    db.session.commit()
    flash("Department updated", "success")
    return redirect(url_for("admin.manage_departments"))


@admin_bp.route("/staff", methods=["GET", "POST"])
@login_required
def manage_staff():
    _require_admin()
    departments = Department.query.order_by(Department.name.asc()).all()
    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        department_id = request.form.get("department_id")
        role = request.form.get("role", ROLE_STAFF)

        if not full_name or not email or not password:
            flash("Full name, email, and password are required", "error")
        else:
            user = User(full_name=full_name, email=email, role=role)
            user.set_password(password)
            if department_id:
                try:
                    user.department_id = int(department_id)
                except ValueError:
                    flash("Invalid department", "error")
                    return redirect(url_for("admin.manage_staff"))
            db.session.add(user)
            db.session.commit()
            flash("User account created", "success")
            return redirect(url_for("admin.manage_staff"))

    staff_members = User.query.order_by(User.full_name.asc()).all()
    return render_template("admin/staff.html", staff=staff_members, departments=departments)


@admin_bp.route("/audit-logs")
@login_required
def audit_logs():
    _require_admin()
    page = request.args.get("page", default=1, type=int)
    per_page = 50
    pagination = AuditLog.query.order_by(AuditLog.created_at.desc()).paginate(page=page, per_page=per_page, error_out=False)
    return render_template("admin/audit_logs.html", logs=pagination.items, pagination=pagination)
