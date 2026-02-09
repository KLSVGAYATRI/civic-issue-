from app import create_app
from app.services.bootstrap import ensure_seed_data

app = create_app()

with app.app_context():
    ensure_seed_data()
    print("Default departments ensured.")
