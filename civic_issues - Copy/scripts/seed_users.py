"""Seed demo users: one admin and one staff member per department."""
from __future__ import annotations

from app import create_app
from app.extensions import db
from app.models import Department, ROLE_ADMIN, ROLE_STAFF, User

app = create_app()


def _create_user(
    email: str,
    full_name: str,
    role: str,
    department: Department | None,
    password: str,
) -> User | None:
    if User.query.filter_by(email=email).first():
        print(f"  -> User {email} already exists, skipping")
        return None
    user = User(
        email=email,
        full_name=full_name,
        role=role,
        department_id=department.id if department else None,
    )
    user.set_password(password)
    db.session.add(user)
    return user


def seed() -> None:
    with app.app_context():
        # Admin user
        admin = _create_user(
            email="admin@civicissues.local",
            full_name="Platform Admin",
            role=ROLE_ADMIN,
            department=None,
            password="admin123",
        )
        if admin:
            print(f"  ✔ Created admin: {admin.email}")

        # One staff member per department
        departments = Department.query.order_by(Department.name.asc()).all()
        for dept in departments:
            staff_email = f"{dept.slug}.staff@civicissues.local"
            staff = _create_user(
                email=staff_email,
                full_name=f"{dept.name} Staff",
                role=ROLE_STAFF,
                department=dept,
                password="staff123",
            )
            if staff:
                print(f"  ✔ Created staff: {staff.email}")

        db.session.commit()
        print("Done seeding users.")


if __name__ == "__main__":
    seed()
