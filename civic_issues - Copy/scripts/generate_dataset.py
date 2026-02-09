"""
Generate comprehensive original dataset for all 5 civic issue departments.

Creates realistic civic issue descriptions for:
- Medical, Road, Sanitation, Fire, Electricity

Includes severity scores and sensitivity labels.
"""

from __future__ import annotations

import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

random.seed(42)
np.random.seed(42)

BASE_DIR = Path(__file__).parent.parent
OUTPUT_DIR = BASE_DIR / "data" / "processed"

# ---------------------------------------------------------------------------
# Templates per department – each entry is (complaint_type, descriptor_template, severity_range, sensitive_probability)
# ---------------------------------------------------------------------------

MEDICAL_TEMPLATES = [
    # Emergency / high severity
    ("Medical Emergency", "Person collapsed on {location}, needs immediate medical attention", (0.8, 1.0), 0.05),
    ("Medical Emergency", "Elderly person found unconscious at {location}", (0.85, 1.0), 0.08),
    ("Medical Emergency", "Child having severe allergic reaction at {location}", (0.85, 1.0), 0.05),
    ("Medical Emergency", "Person experiencing chest pain and shortness of breath at {location}", (0.9, 1.0), 0.05),
    ("Medical Emergency", "Severe bleeding injury reported at {location}", (0.85, 1.0), 0.1),
    ("Medical Emergency", "Person having seizure at {location} needs ambulance", (0.85, 1.0), 0.05),
    ("Medical Emergency", "Suspected stroke victim at {location} unable to speak", (0.9, 1.0), 0.05),
    ("Medical Emergency", "Person found unresponsive in {location_type} at {location}", (0.9, 1.0), 0.1),
    ("Medical Emergency", "Multiple injuries reported from accident at {location}", (0.85, 1.0), 0.05),
    ("Medical Emergency", "Diabetic emergency at {location} person needs insulin urgently", (0.8, 1.0), 0.05),
    # Ambulance requests
    ("Ambulance Request", "Need ambulance at {location} for injured person", (0.7, 0.9), 0.05),
    ("Ambulance Request", "Request emergency ambulance to {location} for fall victim", (0.7, 0.9), 0.05),
    ("Ambulance Request", "Ambulance needed at {location} person cannot walk", (0.65, 0.85), 0.05),
    ("Ambulance Request", "Need EMS at {location} for person with breathing difficulty", (0.75, 0.95), 0.05),
    ("Ambulance Request", "Ambulance required at {location} for pregnant woman in distress", (0.8, 1.0), 0.1),
    # Health hazard
    ("Health Hazard", "Suspected food poisoning outbreak at restaurant on {location}", (0.6, 0.8), 0.05),
    ("Health Hazard", "Contaminated water supply reported at {location}", (0.7, 0.9), 0.05),
    ("Health Hazard", "Mold infestation causing health issues in building at {location}", (0.5, 0.7), 0.05),
    ("Health Hazard", "Rat infestation near food stalls at {location} causing disease concerns", (0.5, 0.7), 0.05),
    ("Health Hazard", "Poor air quality from nearby factory affecting residents at {location}", (0.5, 0.75), 0.05),
    ("Health Hazard", "Stagnant water breeding mosquitoes near hospital at {location}", (0.5, 0.7), 0.05),
    # Hospital / Clinic
    ("Hospital Complaint", "Hospital at {location} refusing emergency treatment to patient", (0.7, 0.9), 0.15),
    ("Hospital Complaint", "Overcrowding at emergency room in {location} hospital", (0.6, 0.8), 0.05),
    ("Hospital Complaint", "Unsanitary conditions at clinic on {location}", (0.5, 0.7), 0.05),
    ("Hospital Complaint", "Shortage of medical supplies at community health center on {location}", (0.5, 0.7), 0.05),
    ("Clinic Issue", "Public health clinic at {location} has long wait times for vaccinations", (0.3, 0.5), 0.02),
    ("Clinic Issue", "Need mobile medical camp in underserved area near {location}", (0.4, 0.6), 0.02),
    # Injury reports
    ("Injury Report", "Person injured by falling debris at construction site on {location}", (0.7, 0.9), 0.05),
    ("Injury Report", "Child injured at playground near {location}", (0.6, 0.85), 0.05),
    ("Injury Report", "Senior citizen fell on broken sidewalk at {location}", (0.6, 0.85), 0.05),
    ("Injury Report", "Worker injured at factory near {location} needs medical help", (0.7, 0.9), 0.05),
    # Sensitive medical
    ("Medical Emergency", "Person attacked and injured at {location} needs emergency medical care", (0.85, 1.0), 0.9),
    ("Medical Emergency", "Victim of domestic violence at {location} needs medical attention", (0.85, 1.0), 0.95),
    ("Medical Emergency", "Person threatened with weapon and injured at {location}", (0.9, 1.0), 0.95),
    ("Hospital Complaint", "Patient being harassed by staff at hospital on {location}", (0.5, 0.7), 0.85),
    ("Medical Emergency", "Assault victim with injuries at {location} needs ambulance", (0.85, 1.0), 0.95),
]

ROAD_TEMPLATES = [
    # Potholes
    ("Pothole", "Large pothole on {location} causing traffic hazard", (0.5, 0.7), 0.0),
    ("Pothole", "Deep pothole near intersection of {location} damaged multiple vehicles", (0.6, 0.8), 0.0),
    ("Pothole", "Cluster of potholes on {location} making road impassable", (0.6, 0.8), 0.0),
    ("Pothole", "Dangerous pothole on {location} near school zone needs urgent repair", (0.65, 0.85), 0.0),
    ("Pothole", "Pothole on {location} filled with water hiding its depth", (0.5, 0.7), 0.0),
    ("Pothole", "Pothole on main road at {location} causing accidents regularly", (0.7, 0.85), 0.0),
    # Street Condition
    ("Street Condition", "Road surface crumbling on {location}", (0.4, 0.6), 0.0),
    ("Street Condition", "Broken road surface near bus stop at {location}", (0.4, 0.6), 0.0),
    ("Street Condition", "Road caved in partially at {location} needs barricade", (0.7, 0.85), 0.0),
    ("Street Condition", "Uneven road surface at {location} dangerous for two wheelers", (0.5, 0.7), 0.0),
    ("Street Condition", "Road under construction at {location} left unfinished for months", (0.4, 0.6), 0.0),
    ("Street Condition", "Loose gravel on road at {location} causing slippery conditions", (0.5, 0.7), 0.0),
    # Traffic Signal
    ("Traffic Signal Condition", "Traffic signal not working at {location} intersection", (0.6, 0.8), 0.0),
    ("Traffic Signal Condition", "Traffic light stuck on red at {location} causing long delays", (0.5, 0.7), 0.0),
    ("Traffic Signal Condition", "Missing traffic signal at busy intersection near {location}", (0.6, 0.8), 0.0),
    ("Traffic Signal Condition", "Broken pedestrian crossing signal at {location}", (0.5, 0.7), 0.0),
    ("Traffic Signal Condition", "Traffic light timing issue at {location} causing congestion", (0.4, 0.6), 0.0),
    # Highway / Bridge
    ("Highway Condition", "Highway guardrail damaged at {location} after accident", (0.6, 0.8), 0.0),
    ("Highway Condition", "Highway median barrier broken at {location}", (0.65, 0.8), 0.0),
    ("Highway Condition", "Highway surface badly deteriorated near exit at {location}", (0.5, 0.7), 0.0),
    ("Bridge Condition", "Bridge railing rusted and unsafe at {location}", (0.6, 0.8), 0.0),
    ("Bridge Condition", "Cracks visible on bridge surface at {location}", (0.7, 0.85), 0.0),
    # Signs / Markings
    ("Road Sign", "Missing stop sign at intersection near {location}", (0.55, 0.75), 0.0),
    ("Road Sign", "Road sign knocked down at {location}", (0.4, 0.6), 0.0),
    ("Road Sign", "Faded road markings at {location} causing confusion", (0.4, 0.55), 0.0),
    ("Road Sign", "Speed limit sign missing on {location}", (0.4, 0.6), 0.0),
    # Traffic congestion
    ("Traffic Congestion", "Severe traffic jam at {location} due to road construction", (0.4, 0.6), 0.0),
    ("Traffic Congestion", "Daily traffic bottleneck at {location} during peak hours", (0.3, 0.5), 0.0),
    ("Traffic Congestion", "Illegal parking blocking traffic flow at {location}", (0.4, 0.55), 0.0),
    # Sidewalk / Pavement
    ("Sidewalk Condition", "Broken sidewalk at {location} tripping hazard for pedestrians", (0.5, 0.7), 0.0),
    ("Sidewalk Condition", "Tree roots lifting pavement on sidewalk at {location}", (0.35, 0.55), 0.0),
    ("Sidewalk Condition", "Missing sidewalk tiles at {location} near senior center", (0.45, 0.65), 0.0),
    # Sensitive road issues
    ("Street Condition", "Road accident scene at {location} victim threatened by aggressive driver", (0.7, 0.9), 0.85),
    ("Traffic Congestion", "Person being stalked and harassed in traffic at {location}", (0.5, 0.7), 0.9),
]

SANITATION_TEMPLATES = [
    # Garbage
    ("Garbage Collection", "Garbage not collected for a week at {location}", (0.4, 0.6), 0.0),
    ("Garbage Collection", "Overflowing garbage bins at {location} attracting pests", (0.5, 0.65), 0.0),
    ("Garbage Collection", "Missed garbage pickup on {location} for three consecutive days", (0.4, 0.55), 0.0),
    ("Garbage Collection", "Garbage truck not servicing area near {location}", (0.35, 0.5), 0.0),
    ("Garbage Collection", "Household garbage piling up on street corner at {location}", (0.4, 0.6), 0.0),
    # Illegal Dumping
    ("Illegal Dumping", "Illegal dumping of construction waste at {location}", (0.5, 0.7), 0.0),
    ("Illegal Dumping", "Someone dumped old furniture and mattress at {location}", (0.35, 0.5), 0.0),
    ("Illegal Dumping", "Illegal trash dump growing at vacant lot on {location}", (0.5, 0.65), 0.0),
    ("Illegal Dumping", "Industrial waste illegally dumped near water body at {location}", (0.65, 0.8), 0.05),
    ("Illegal Dumping", "Illegal dumping of electronic waste at {location}", (0.5, 0.7), 0.0),
    # Dirty Conditions
    ("Dirty Conditions", "Dirty and unsanitary conditions on street at {location}", (0.4, 0.55), 0.0),
    ("Dirty Conditions", "Food waste scattered on sidewalk at {location}", (0.35, 0.5), 0.0),
    ("Dirty Conditions", "Public area at {location} littered with trash and debris", (0.35, 0.5), 0.0),
    ("Dirty Conditions", "Animal waste not cleaned from park at {location}", (0.3, 0.45), 0.0),
    ("Dirty Conditions", "Filthy conditions in public restroom at {location}", (0.4, 0.55), 0.0),
    # Sewer
    ("Sewer Issue", "Sewer overflow on {location} causing foul smell", (0.6, 0.8), 0.0),
    ("Sewer Issue", "Blocked sewer drain at {location} causing street flooding", (0.6, 0.75), 0.0),
    ("Sewer Issue", "Sewer manhole cover missing at {location}", (0.65, 0.8), 0.0),
    ("Sewer Issue", "Raw sewage leaking onto street at {location}", (0.7, 0.85), 0.0),
    ("Sewer Issue", "Storm drain clogged with debris at {location}", (0.5, 0.65), 0.0),
    # Recycling
    ("Recycling Issue", "Recycling bins not provided at {location}", (0.25, 0.4), 0.0),
    ("Recycling Issue", "Recycling not being separated from regular trash at {location}", (0.25, 0.4), 0.0),
    # Dead Animal
    ("Dead Animal", "Dead animal on road at {location} needs removal", (0.4, 0.55), 0.0),
    ("Dead Animal", "Dead animal carcass near playground at {location}", (0.5, 0.65), 0.0),
    # Pest Control
    ("Pest Control", "Rat infestation in residential area at {location}", (0.5, 0.7), 0.0),
    ("Pest Control", "Cockroach infestation in public building at {location}", (0.45, 0.6), 0.0),
    ("Pest Control", "Mosquito breeding in stagnant water at {location}", (0.45, 0.6), 0.0),
    # Public Cleaning
    ("Street Cleaning", "Street sweeping not done on {location} for over two weeks", (0.3, 0.45), 0.0),
    ("Street Cleaning", "Graffiti and litter in public park near {location}", (0.25, 0.4), 0.0),
    ("Street Cleaning", "Fallen leaves blocking drains at {location} need clearing", (0.35, 0.5), 0.0),
    # Sensitive sanitation
    ("Dirty Conditions", "Homeless camp with unsanitary conditions at {location} people in danger", (0.6, 0.75), 0.7),
    ("Illegal Dumping", "Threatening notes left with illegally dumped material at {location}", (0.5, 0.65), 0.85),
    ("Sewer Issue", "Sewage flooding into home at {location} family being abused by landlord who refuses to fix", (0.7, 0.85), 0.9),
]

FIRE_TEMPLATES = [
    # Active Fire
    ("Fire Emergency", "Building on fire at {location} flames visible from street", (0.9, 1.0), 0.0),
    ("Fire Emergency", "House fire reported at {location} people trapped inside", (0.95, 1.0), 0.05),
    ("Fire Emergency", "Vehicle on fire at {location} blocking road", (0.75, 0.9), 0.0),
    ("Fire Emergency", "Fire in commercial building at {location} smoke spreading", (0.85, 1.0), 0.0),
    ("Fire Emergency", "Wildfire approaching residential area near {location}", (0.9, 1.0), 0.0),
    ("Fire Emergency", "Kitchen fire at restaurant on {location} spreading to adjacent shops", (0.8, 0.95), 0.0),
    ("Fire Emergency", "Electrical fire in basement of building at {location}", (0.85, 1.0), 0.0),
    ("Fire Emergency", "Fire at warehouse near {location} with toxic materials stored inside", (0.9, 1.0), 0.05),
    ("Fire Emergency", "Dumpster fire near apartments at {location} threatening building", (0.7, 0.85), 0.0),
    ("Fire Emergency", "Forest fire spotted near community at {location}", (0.8, 0.95), 0.0),
    # Smoke / Burning
    ("Smoke Complaint", "Heavy smoke coming from building at {location}", (0.6, 0.8), 0.0),
    ("Smoke Complaint", "Smoke smell in residential building at {location} source unknown", (0.55, 0.75), 0.0),
    ("Smoke Complaint", "Burning smell near gas station at {location}", (0.7, 0.85), 0.0),
    ("Smoke Complaint", "Illegal burning of trash at {location} causing smoke", (0.4, 0.6), 0.0),
    ("Smoke Complaint", "Smoke from chimney at {location} affecting neighbors", (0.3, 0.5), 0.0),
    # Fire Safety Violation
    ("Fire Safety Violation", "Fire exit blocked in building at {location}", (0.6, 0.8), 0.0),
    ("Fire Safety Violation", "No fire extinguishers in commercial building at {location}", (0.55, 0.7), 0.0),
    ("Fire Safety Violation", "Fire escape damaged and unusable at {location}", (0.65, 0.8), 0.0),
    ("Fire Safety Violation", "Overcrowded venue at {location} exceeding fire safety capacity", (0.6, 0.75), 0.0),
    ("Fire Safety Violation", "Fire hydrant blocked by parked vehicles at {location}", (0.5, 0.65), 0.0),
    ("Fire Safety Violation", "Expired fire safety certification for building at {location}", (0.4, 0.6), 0.0),
    ("Fire Safety Violation", "No smoke detectors in apartment building at {location}", (0.55, 0.7), 0.0),
    ("Fire Safety Violation", "Flammable materials stored improperly at {location}", (0.6, 0.8), 0.0),
    # Fire Alarm
    ("Fire Alarm", "Fire alarm going off in building at {location} no visible fire", (0.5, 0.65), 0.0),
    ("Fire Alarm", "Broken fire alarm system in school at {location}", (0.6, 0.75), 0.0),
    ("Fire Alarm", "Fire alarm panel malfunctioning in building at {location}", (0.45, 0.6), 0.0),
    # Hazardous Materials
    ("Hazardous Materials", "Gas leak reported at {location} fire hazard", (0.8, 0.95), 0.0),
    ("Hazardous Materials", "Chemical spill at factory near {location} fire risk", (0.8, 0.95), 0.05),
    ("Hazardous Materials", "Leaking fuel tank at gas station on {location}", (0.75, 0.9), 0.0),
    ("Hazardous Materials", "Propane tank unsecured at construction site on {location}", (0.65, 0.8), 0.0),
    # Sensitive fire
    ("Fire Emergency", "Arson suspected at building on {location} threats made to residents", (0.9, 1.0), 0.9),
    ("Fire Emergency", "Fire at {location} started intentionally as act of violence", (0.9, 1.0), 0.95),
    ("Fire Safety Violation", "Landlord threatening tenants who reported fire safety violations at {location}", (0.5, 0.7), 0.9),
]

ELECTRICITY_TEMPLATES = [
    # Power Outage
    ("Power Outage", "Complete power outage in neighborhood around {location}", (0.6, 0.8), 0.0),
    ("Power Outage", "Power outage affecting entire block at {location} for over 6 hours", (0.65, 0.8), 0.0),
    ("Power Outage", "Intermittent power cuts at {location} happening daily", (0.4, 0.6), 0.0),
    ("Power Outage", "Power outage at {location} affecting hospital and medical equipment", (0.85, 1.0), 0.0),
    ("Power Outage", "Rolling blackout at {location} no advance notice given", (0.5, 0.7), 0.0),
    ("Power Outage", "Power failure at {location} traffic signals also down", (0.65, 0.8), 0.0),
    ("Power Outage", "Transformer exploded at {location} causing area wide blackout", (0.75, 0.9), 0.0),
    # Street Light
    ("Street Light Condition", "Street light not working at {location} very dark at night", (0.4, 0.55), 0.0),
    ("Street Light Condition", "Multiple street lights out on {location} unsafe for pedestrians", (0.5, 0.65), 0.0),
    ("Street Light Condition", "Street light flickering at {location} needs repair", (0.3, 0.45), 0.0),
    ("Street Light Condition", "Broken street light pole at {location} leaning dangerously", (0.6, 0.75), 0.0),
    ("Street Light Condition", "Street lights not working in park at {location} creating safety concern", (0.5, 0.65), 0.02),
    ("Street Light Condition", "All street lights on {location} went dark last night", (0.45, 0.6), 0.0),
    # Electrical Hazard
    ("Electrical Hazard", "Downed power line on {location} sparking on the ground", (0.85, 1.0), 0.0),
    ("Electrical Hazard", "Exposed electrical wires hanging low at {location}", (0.75, 0.9), 0.0),
    ("Electrical Hazard", "Sparking electrical box on pole at {location}", (0.7, 0.85), 0.0),
    ("Electrical Hazard", "Electrical cable damaged by storm at {location} touching fence", (0.8, 0.95), 0.0),
    ("Electrical Hazard", "Open electrical junction box on street at {location} children playing nearby", (0.75, 0.9), 0.0),
    ("Electrical Hazard", "Fallen tree on power line at {location} blocking road", (0.75, 0.9), 0.0),
    # Transformer
    ("Transformer Issue", "Transformer humming loudly at {location} smoke visible", (0.7, 0.85), 0.0),
    ("Transformer Issue", "Leaking transformer at {location} oil spilling on ground", (0.65, 0.8), 0.0),
    ("Transformer Issue", "Overloaded transformer at {location} causing voltage fluctuations", (0.5, 0.7), 0.0),
    ("Transformer Issue", "Damaged transformer at {location} after lightning strike", (0.65, 0.8), 0.0),
    # Electrical Infrastructure
    ("Electrical Infrastructure", "Utility pole cracked and leaning at {location}", (0.65, 0.8), 0.0),
    ("Electrical Infrastructure", "Overhead wires sagging too low at {location}", (0.6, 0.75), 0.0),
    ("Electrical Infrastructure", "Electrical meter box damaged at {location}", (0.4, 0.55), 0.0),
    ("Electrical Infrastructure", "Underground cable fault causing outages at {location}", (0.55, 0.7), 0.0),
    # Voltage Issues
    ("Voltage Issue", "Low voltage at {location} appliances not working properly", (0.35, 0.5), 0.0),
    ("Voltage Issue", "Voltage fluctuation damaging electronics at {location}", (0.45, 0.6), 0.0),
    ("Voltage Issue", "High voltage surge at {location} caused fire in electrical panel", (0.75, 0.9), 0.0),
    # Sensitive electricity
    ("Power Outage", "Power cut deliberately to home at {location} as act of harassment by neighbor", (0.5, 0.7), 0.9),
    ("Electrical Hazard", "Someone intentionally cut power lines at {location} threatening violence", (0.8, 0.95), 0.95),
    ("Street Light Condition", "Dark street at {location} where women being stalked and harassed at night", (0.55, 0.7), 0.9),
]

# ---------------------------------------------------------------------------
# Location data
# ---------------------------------------------------------------------------

LOCATIONS = [
    "123 Main Street", "456 Oak Avenue", "789 Elm Boulevard", "321 Pine Road",
    "654 Maple Drive", "987 Cedar Lane", "111 First Avenue", "222 Second Street",
    "333 Third Boulevard", "444 Fourth Road", "555 Fifth Avenue", "666 Sixth Street",
    "777 Seventh Lane", "888 Eighth Drive", "999 Ninth Place", "100 Broadway",
    "200 Park Avenue", "300 Washington Street", "400 Lincoln Boulevard", "500 MLK Drive",
    "12 Cherry Lane", "34 Walnut Street", "56 Birch Road", "78 Spruce Avenue",
    "90 Willow Drive", "15 Magnolia Way", "25 Dogwood Circle", "35 Peach Street",
    "45 Apple Road", "55 Lemon Avenue", "65 Orange Boulevard", "75 Grape Lane",
    "85 Berry Drive", "95 Plum Place", "105 Rose Street", "115 Lily Avenue",
    "125 Daisy Road", "135 Tulip Boulevard", "145 Orchid Drive", "155 Iris Lane",
    "1600 Pennsylvania Avenue", "42 Sunset Boulevard", "10 Downing Street",
    "350 Fifth Avenue", "221B Baker Street", "1 Infinite Loop", "1000 Market Street",
    "2500 University Avenue", "700 Industrial Parkway", "800 Harbor Boulevard",
    "150 Central Park West", "275 Greenwich Street", "420 Lexington Avenue",
    "1250 Sixth Avenue", "30 Rockefeller Plaza", "1 World Trade Center",
    "Empire State Drive", "Liberty Avenue", "Freedom Boulevard",
    "Heritage Lane", "Constitution Road", "Justice Street",
    "Community Drive", "Progress Avenue", "Harmony Boulevard",
    "Unity Road", "Prosperity Lane", "Victory Street",
]

CITIES = [
    "New York", "Los Angeles", "Chicago", "Houston", "Phoenix",
    "Philadelphia", "San Antonio", "San Diego", "Dallas", "San Jose",
    "Austin", "Jacksonville", "Fort Worth", "Columbus", "Charlotte",
    "Indianapolis", "San Francisco", "Seattle", "Denver", "Boston",
    "Nashville", "Baltimore", "Oklahoma City", "Portland", "Las Vegas",
    "Memphis", "Louisville", "Milwaukee", "Albuquerque", "Tucson",
]

BOROUGHS = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island",
            "North District", "South District", "East District", "West District", "Central District"]

LOCATION_TYPES = [
    "Street", "Residential Building", "Commercial Building", "Park",
    "Sidewalk", "Intersection", "Highway", "Bridge", "Public Space",
    "School Zone", "Hospital Zone", "Market Area", "Industrial Area",
    "Parking Lot", "Bus Stop", "Train Station",
]

STATUSES = ["Open", "In Progress", "Closed", "Pending"]

RESOLUTION_TEMPLATES = {
    "Open": ["The complaint is being reviewed.", "Inspection scheduled.", "Complaint received and logged."],
    "In Progress": ["Crew dispatched to the location.", "Work in progress at the site.", "Repair team assigned."],
    "Closed": ["Issue resolved and verified.", "Repair completed successfully.", "Condition corrected by responsible party."],
    "Pending": ["Awaiting further information.", "Pending inspection.", "Additional resources requested."],
}

# Additional sensitive phrases to inject into some records
SENSITIVE_PHRASES = [
    "the person was attacked",
    "threats of violence were made",
    "harassment reported at the scene",
    "assault victim present",
    "domestic abuse situation",
    "stalking behavior observed",
    "weapon was involved",
    "extortion by local gang",
    "personal safety at risk",
    "confidential informant reported",
    "victim afraid for their life",
    "abuse by authority figure",
]


def preprocess_text(text: str) -> str:
    """Clean text for ML training."""
    if pd.isna(text):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = " ".join(text.split())
    return text


def generate_records(department: str, templates: list, count: int) -> list[dict]:
    """Generate records for a single department."""
    records = []
    for _ in range(count):
        template = random.choice(templates)
        complaint_type, desc_template, severity_range, sensitive_prob = template

        location = random.choice(LOCATIONS)
        location_type = random.choice(LOCATION_TYPES)
        city = random.choice(CITIES)
        borough = random.choice(BOROUGHS)
        status = random.choice(STATUSES)
        resolution = random.choice(RESOLUTION_TEMPLATES[status])

        description = desc_template.format(
            location=location,
            location_type=location_type,
        )

        # Determine sensitivity
        is_sensitive = random.random() < sensitive_prob

        # Optionally inject a sensitive phrase
        if is_sensitive and random.random() < 0.6:
            description += " " + random.choice(SENSITIVE_PHRASES)

        severity = round(random.uniform(*severity_range), 2)

        # Response time correlated with severity
        if severity > 0.8:
            response_hours = round(random.uniform(0.5, 6), 2)
        elif severity > 0.6:
            response_hours = round(random.uniform(4, 48), 2)
        elif severity > 0.4:
            response_hours = round(random.uniform(24, 120), 2)
        else:
            response_hours = round(random.uniform(48, 336), 2)

        if status == "Open":
            response_hours = None

        combined_text = f"{complaint_type} {description} {location_type} {location}"

        record = {
            "complaint_type": complaint_type,
            "descriptor": description,
            "incident_address": location,
            "city": city,
            "status": status,
            "resolution_description": resolution,
            "borough": borough,
            "location_type": location_type,
            "combined_text": combined_text,
            "response_time_hours": response_hours,
            "department": department,
            "severity_score": severity,
            "is_sensitive": is_sensitive,
            "processed_text": preprocess_text(combined_text),
            "priority_score": min(1.0, severity + (0.15 if is_sensitive else 0.0)),
        }
        records.append(record)

    return records


def main():
    print("=" * 60)
    print("Generating Original Civic Issues Dataset")
    print("=" * 60)

    records_per_dept = 2000  # 2000 per department = 10,000 total

    all_records = []

    dept_templates = {
        "Medical": MEDICAL_TEMPLATES,
        "Road": ROAD_TEMPLATES,
        "Sanitation": SANITATION_TEMPLATES,
        "Fire": FIRE_TEMPLATES,
        "Electricity": ELECTRICITY_TEMPLATES,
    }

    for dept, templates in dept_templates.items():
        print(f"\nGenerating {records_per_dept} records for {dept}...")
        records = generate_records(dept, templates, records_per_dept)
        all_records.extend(records)
        print(f"  Done. Sensitive: {sum(1 for r in records if r['is_sensitive'])}")

    df = pd.DataFrame(all_records)

    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Add unique key
    df.insert(0, "unique_key", range(1, len(df) + 1))

    print(f"\n{'=' * 60}")
    print(f"Total records: {len(df)}")
    print(f"\nDepartment distribution:")
    print(df["department"].value_counts())
    print(f"\nSensitivity distribution:")
    print(df["is_sensitive"].value_counts())
    print(f"\nSeverity score stats:")
    print(df["severity_score"].describe())

    # Split train/test (80/20) with stratification by department
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["department"]
    )

    print(f"\nTrain set: {len(train_df)} records")
    print(f"Test set: {len(test_df)} records")

    print(f"\nTrain department distribution:")
    print(train_df["department"].value_counts())
    print(f"\nTest department distribution:")
    print(test_df["department"].value_counts())

    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

    print(f"\nSaved to:")
    print(f"  {OUTPUT_DIR / 'train.csv'}")
    print(f"  {OUTPUT_DIR / 'test.csv'}")

    # Also save the full dataset as raw reference
    raw_dir = BASE_DIR / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_dir / "civic_issues_original.csv", index=False)
    print(f"  {raw_dir / 'civic_issues_original.csv'}")

    print(f"\n{'=' * 60}")
    print("Dataset generation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
