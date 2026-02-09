from __future__ import annotations

from http import HTTPStatus

from flask import Blueprint, jsonify, request

from ..security.encryption import get_encryption_manager
from ..services.issue_service import (
    create_issue,
    get_issue,
    list_public_issues,
    update_issue_status,
)

api_bp = Blueprint("api", __name__)


@api_bp.post("/issues")
def api_create_issue():
    payload = request.json or {}
    try:
        issue = create_issue(payload, attachments=None)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), HTTPStatus.BAD_REQUEST

    return jsonify({"id": str(issue.id)}), HTTPStatus.CREATED


@api_bp.get("/issues")
def api_list_public_issues():
    page = int(request.args.get("page", 1))
    return jsonify(list_public_issues(page=page))


@api_bp.get("/issues/<issue_id>")
def api_issue_detail(issue_id: str):
    issue = get_issue(issue_id)
    if not issue:
        return jsonify({"error": "Issue not found"}), HTTPStatus.NOT_FOUND

    if issue.sensitivity_flag:
        return jsonify({"error": "Issue is restricted"}), HTTPStatus.FORBIDDEN

    encryption = get_encryption_manager()
    description = encryption.decrypt(issue.description_ciphertext)

    data = issue.to_public_dict()
    data["description"] = description
    return jsonify(data)


@api_bp.patch("/issues/<issue_id>/status")
def api_issue_status(issue_id: str):
    issue = get_issue(issue_id)
    if not issue:
        return jsonify({"error": "Issue not found"}), HTTPStatus.NOT_FOUND

    new_status = request.json.get("status") if request.json else None
    if not new_status:
        return jsonify({"error": "Missing status"}), HTTPStatus.BAD_REQUEST

    update_issue_status(issue, new_status, actor="api")
    return jsonify({"status": new_status})
