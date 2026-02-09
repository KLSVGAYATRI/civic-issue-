from flask import Flask

from .config import get_config
from .extensions import db, login_manager, mail, migrate
from .routes.admin import admin_bp
from .routes.api import api_bp
from .routes.auth import auth_bp
from .routes.staff import staff_bp
from .routes.web import web_bp
from .services.bootstrap import ensure_seed_data


def create_app(config_name: str | None = None) -> Flask:
    """Application factory used by both development and production deployments."""
    app = Flask(__name__, static_folder="static", template_folder="templates")

    config_class = get_config(config_name)
    app.config.from_object(config_class)
    config_class.init_app(app)

    register_extensions(app)
    register_blueprints(app)
    run_startup_tasks(app)

    return app


def register_extensions(app: Flask) -> None:
    """Bind application extensions."""
    db.init_app(app)
    migrate.init_app(app, db)
    login_manager.init_app(app)
    mail.init_app(app)


def register_blueprints(app: Flask) -> None:
    """Attach HTTP blueprints."""
    app.register_blueprint(web_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(staff_bp, url_prefix="/staff")
    app.register_blueprint(admin_bp, url_prefix="/admin")
    app.register_blueprint(api_bp, url_prefix="/api")


def run_startup_tasks(app: Flask) -> None:
    """Execute one-off tasks that require an application context."""
    with app.app_context():
        from . import models  # noqa: F401  Ensures model metadata is registered

        db.create_all()
        ensure_seed_data()

        # Load ML models
        from .ml import load_models

        models_loaded = load_models()
        if models_loaded:
            app.logger.info("ML models loaded successfully")
        else:
            app.logger.warning(
                "ML models not loaded; using heuristic classifiers"
            )


__all__ = ["create_app"]
