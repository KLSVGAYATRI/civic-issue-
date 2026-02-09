# Script to print the number of users in the database
from app import create_app
from app.extensions import db
from app.models import User

app = create_app()

with app.app_context():
    print('User count:', User.query.count())
