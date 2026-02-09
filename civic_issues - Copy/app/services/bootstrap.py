from __future__ import annotations

from sqlalchemy.exc import IntegrityError

from ..extensions import db
from ..models import Department

DEFAULT_DEPARTMENTS = [
    {
        "name": "Medical",
        "slug": "medical",
        "description": "Hospitals, clinics, public health emergencies, ambulance services",
    },
    {
        "name": "Road",
        "slug": "road",
        "description": "Road repairs, potholes, traffic signals, street lights",
    },
    {
        "name": "Sanitation",
        "slug": "sanitation",
        "description": "Solid waste management, street cleaning, sewer maintenance",
    },
    {
        "name": "Fire",
        "slug": "fire",
        "description": "Fire emergencies, fire safety inspections, hazard reports",
    },
    {
        "name": "Electricity",
        "slug": "electricity",
        "description": "Power outages, electrical hazards, streetlight issues",
    },
]


def ensure_seed_data() -> None:
    if Department.query.count() > 0:
        return

    for payload in DEFAULT_DEPARTMENTS:
        department = Department(**payload)
        db.session.add(department)

    try:
        db.session.commit()
    except IntegrityError:
        db.session.rollback()
