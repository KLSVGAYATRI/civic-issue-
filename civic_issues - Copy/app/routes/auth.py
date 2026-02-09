from __future__ import annotations

from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import login_required, login_user, logout_user

from ..extensions import db, login_manager
from ..models import ROLE_ADMIN, User

auth_bp = Blueprint("auth", __name__)


@login_manager.user_loader
def load_user(user_id: str) -> User | None:  # pragma: no cover - flask-login integration
    if not user_id:
        return None
    return db.session.get(User, int(user_id))


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = User.query.filter_by(email=email).one_or_none()
        if user and user.check_password(password):
            if not user.is_active:
                flash("Account is disabled", "error")
                return render_template("auth/login.html")
            login_user(user)
            user.last_login_at = db.func.now()
            db.session.commit()
            next_url = request.args.get("next") or _post_login_redirect(user)
            flash(f"Welcome back, {user.full_name.split()[0]}", "success")
            return redirect(next_url)
        flash("Invalid credentials", "error")
    return render_template("auth/login.html")


@auth_bp.route("/logout")
@login_required
def logout():
    logout_user()
    flash("You have been logged out", "success")
    return redirect(url_for("web.home"))


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    """Simple citizen self-registration."""
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        full_name = request.form.get("full_name", "").strip()
        if not email or not password or not full_name:
            flash("All fields are required", "error")
            return render_template("auth/register.html")
        if User.query.filter_by(email=email).first():
            flash("An account with this email already exists", "error")
            return render_template("auth/register.html")
        user = User(email=email, full_name=full_name, role="citizen")
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        login_user(user)
        flash(f"Welcome, {full_name.split()[0]}!", "success")
        return redirect(url_for("web.home"))
    return render_template("auth/register.html")


@auth_bp.app_template_global()
def has_admin() -> bool:
    return db.session.query(User.id).filter(User.role == ROLE_ADMIN).count() > 0


def _post_login_redirect(user: User) -> str:
    if user.role == ROLE_ADMIN:
        return url_for("admin.dashboard")
    if user.role != ROLE_ADMIN and user.department_id:
        return url_for("staff.dashboard")
    return url_for("web.home")
