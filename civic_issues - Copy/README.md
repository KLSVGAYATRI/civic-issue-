# Smart Civic Issue Reporting Platform

A Flask-based platform that accepts civic issue submissions from citizens, automatically classifies and prioritises them using trained ML models, securely stores the data, and exposes both a public tracker and department dashboards.

## Features

- Web form for reporting issues with optional file uploads
- **Trained ML models** for department routing, severity scoring, and sensitivity detection
- Heuristic fallback when models are unavailable
- Encryption of sensitive narrative and contact fields using Fernet symmetric keys
- SQLite (default) / PostgreSQL persistence with SQLAlchemy and audit logging
- Public tracker page that shows only non-sensitive issues
- Department dashboards with secure decryption for sensitive information
- REST API endpoints for integration with other channels (e.g., chatbots)
- Email notifications for citizens to receive status updates on their reported issues
- Multi-role authentication (Admin, Staff, Citizen)

## ML Models

The platform uses 3 trained scikit-learn models that process every submitted issue:

| Model | Algorithm | Purpose | Metric |
|---|---|---|---|
| Department Classifier | TF-IDF + LinearSVC | Routes issues to 1 of 5 departments | Accuracy: 100% |
| Severity Regressor | TF-IDF + GradientBoosting | Scores severity 0.0 - 1.0 | RMSE: 0.073 |
| Sensitivity Detector | TF-IDF + LogisticRegression | Flags sensitive/confidential content | F1: 0.94 |

**5 Departments:** Medical, Road, Sanitation, Fire, Electricity

### How It Works

```
Citizen submits issue (web form or API)
    |
    v
predict_department()  -->  Routes to correct department
extract_metadata()    -->  Scores severity & priority
detect_sensitivity()  -->  Flags sensitive content, encrypts & restricts access
    |
    v
Issue saved to database with ML scores
```

## Prerequisites

- Python 3.11+
- (Optional) Docker and Docker Compose for containerised development

## Local Setup

### 1. Environment Configuration

Copy `.env.example` to `.env` and provide values:

```bash
cp .env.example .env
```

Generate an encryption key:

```bash
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

### 2. Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Generate Dataset & Train Models

```powershell
# Set Python path (required once per terminal session)
$env:PYTHONPATH = "."

# Generate training dataset (10,000 records across 5 departments)
python scripts/generate_dataset.py

# Train all 3 ML models
python app/ml/training/train_department.py
python app/ml/training/train_severity.py
python app/ml/training/train_sensitivity.py
```

### 4. Seed Database

```powershell
$env:PYTHONPATH = "."
python scripts/seed_departments.py
python scripts/seed_users.py
```

### 5. (Optional) Configure Email Notifications

Set these in `.env`:

```
MAIL_ENABLED=true
MAIL_SERVER=smtp.gmail.com
MAIL_PORT=587
MAIL_USE_TLS=true
MAIL_USERNAME=your-email@gmail.com
MAIL_PASSWORD=your-app-password
MAIL_DEFAULT_SENDER=noreply@civicissues.local
```

### 6. Run the App

```powershell
python run.py
```

Open **http://localhost:5000** in your browser.

The app seeds default departments on first launch and creates tables automatically.

## Docker Usage

```powershell
docker-compose up --build
```

Web interface at `http://localhost:5000`, PostgreSQL at `localhost:5432`.

## Tests

```powershell
pytest
```

## Default Credentials

### Admin

| Email | Password |
|---|---|
| admin@civicissues.local | admin123 |

### Staff (by department)

| Email | Password |
|---|---|
| medical.staff@civicissues.local | staff123 |
| road.staff@civicissues.local | staff123 |
| sanitation.staff@civicissues.local | staff123 |
| fire.staff@civicissues.local | staff123 |
| electricity.staff@civicissues.local | staff123 |

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/issues` | Submit a new issue |
| GET | `/api/issues` | List public issues |
| GET | `/api/issues/<id>` | Get issue details |
| PATCH | `/api/issues/<id>/status` | Update issue status |

### Example: Submit an Issue via API

```bash
curl -X POST http://localhost:5000/api/issues \
  -H "Content-Type: application/json" \
  -d '{"title": "Pothole on Main St", "description": "Large pothole causing accidents", "location": "123 Main Street"}'
```

## Project Structure

```
app/
  ml/                  # ML models and prediction modules
    models/            # Trained .pkl model files
    training/          # Training scripts for each model
    classifier.py      # Department classification (ML + heuristic fallback)
    extractor.py       # Severity/priority scoring
    sensitivity.py     # Sensitive content detection
  routes/              # Flask blueprints (web, auth, staff, admin, api)
  services/            # Business logic (issue creation, notifications, audit)
  security/            # Fernet encryption utilities
  templates/           # HTML templates
  static/              # CSS and frontend assets
data/
  raw/                 # Raw dataset files
  processed/           # train.csv and test.csv for model training
scripts/               # Dataset generation, seeding, and utility scripts
tests/                 # Pytest test suite
```

## Training Dataset

The dataset is generated via `scripts/generate_dataset.py` with:

- **10,000 total records** (2,000 per department, balanced)
- Realistic civic issue descriptions for all 5 departments
- Severity scores correlated with issue urgency
- ~10% sensitive records (violence, harassment, threats)
- 80/20 train/test split with stratification

### Regenerate & Retrain

```powershell
$env:PYTHONPATH = "."
python scripts/generate_dataset.py
python app/ml/training/train_department.py
python app/ml/training/train_severity.py
python app/ml/training/train_sensitivity.py
```
