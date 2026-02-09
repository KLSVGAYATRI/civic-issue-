"""Email notification service for civic issue status updates."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from flask import current_app, render_template_string
from flask_mail import Message

from ..extensions import mail
from ..security.encryption import get_encryption_manager

if TYPE_CHECKING:
    from ..models import Issue

logger = logging.getLogger(__name__)

# Email templates
STATUS_UPDATE_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <style>
        body { font-family: Arial, sans-serif; line-height: 1.6; color: #333; }
        .container { max-width: 600px; margin: 0 auto; padding: 20px; }
        .header { background: #0066cc; color: white; padding: 20px; text-align: center; }
        .content { padding: 20px; background: #f9f9f9; }
        .status-badge { display: inline-block; padding: 8px 16px; border-radius: 4px; font-weight: bold; }
        .status-pending_ml { background: #ffc107; color: #000; }
        .status-queued { background: #17a2b8; color: #fff; }
        .status-in_progress { background: #007bff; color: #fff; }
        .status-on_hold { background: #6c757d; color: #fff; }
        .status-resolved { background: #28a745; color: #fff; }
        .status-closed { background: #343a40; color: #fff; }
        .footer { padding: 20px; text-align: center; color: #666; font-size: 12px; }
        .tracking-code { background: #e9ecef; padding: 10px; border-radius: 4px; font-family: monospace; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Civic Issue Status Update</h1>
        </div>
        <div class="content">
            <p>Hello,</p>
            <p>Your civic issue report has been updated.</p>
            
            <h3>Issue Details</h3>
            <p><strong>Title:</strong> {{ issue_title }}</p>
            <p><strong>Tracking Code:</strong> <span class="tracking-code">{{ tracking_code }}</span></p>
            <p><strong>Location:</strong> {{ location }}</p>
            
            <h3>Status Update</h3>
            <p>
                <strong>Previous Status:</strong> {{ previous_status | replace('_', ' ') | title }}<br>
                <strong>New Status:</strong> <span class="status-badge status-{{ new_status }}">{{ new_status | replace('_', ' ') | title }}</span>
            </p>
            
            {% if note %}
            <h3>Note from Staff</h3>
            <p>{{ note }}</p>
            {% endif %}
            
            {% if department %}
            <p><strong>Department:</strong> {{ department }}</p>
            {% endif %}
            
            <p style="margin-top: 30px;">
                You can track your issue status anytime using your tracking code at our public tracker.
            </p>
        </div>
        <div class="footer">
            <p>This is an automated notification. Please do not reply to this email.</p>
            <p>Smart Civic Issue Reporting Platform</p>
        </div>
    </div>
</body>
</html>
"""

ISSUE_CREATED_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <style>
        body { font-family: Arial, sans-serif; line-height: 1.6; color: #333; }
        .container { max-width: 600px; margin: 0 auto; padding: 20px; }
        .header { background: #28a745; color: white; padding: 20px; text-align: center; }
        .content { padding: 20px; background: #f9f9f9; }
        .tracking-code { background: #e9ecef; padding: 15px; border-radius: 4px; font-family: monospace; font-size: 18px; text-align: center; margin: 20px 0; }
        .footer { padding: 20px; text-align: center; color: #666; font-size: 12px; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Issue Submitted Successfully</h1>
        </div>
        <div class="content">
            <p>Hello,</p>
            <p>Thank you for submitting your civic issue report. We have received your submission and it is being processed.</p>
            
            <h3>Your Tracking Code</h3>
            <div class="tracking-code">{{ tracking_code }}</div>
            <p style="text-align: center;"><em>Keep this code safe to track your issue status.</em></p>
            
            <h3>Issue Details</h3>
            <p><strong>Title:</strong> {{ issue_title }}</p>
            <p><strong>Location:</strong> {{ location }}</p>
            <p><strong>Department:</strong> {{ department }}</p>
            
            <p style="margin-top: 30px;">
                You will receive email updates whenever the status of your issue changes. 
                You can also track your issue anytime using the tracking code above.
            </p>
        </div>
        <div class="footer">
            <p>This is an automated notification. Please do not reply to this email.</p>
            <p>Smart Civic Issue Reporting Platform</p>
        </div>
    </div>
</body>
</html>
"""


def is_mail_enabled() -> bool:
    """Check if email notifications are enabled and configured."""
    return current_app.config.get("MAIL_ENABLED", False)


def get_notification_email(issue: "Issue") -> str | None:
    """Decrypt and return the notification email for an issue."""
    if not issue.notification_email_ciphertext:
        return None
    encryption = get_encryption_manager()
    return encryption.decrypt(issue.notification_email_ciphertext)


def send_status_update_notification(
    issue: "Issue",
    previous_status: str,
    new_status: str,
    note: str | None = None,
) -> bool:
    """Send email notification when issue status changes.
    
    Returns True if email was sent successfully, False otherwise.
    """
    if not is_mail_enabled():
        logger.info("Email notifications disabled, skipping status update notification")
        return False

    if not issue.notify_on_status_change:
        logger.debug(f"Issue {issue.tracking_code} has notifications disabled")
        return False

    recipient_email = get_notification_email(issue)
    if not recipient_email:
        logger.debug(f"No notification email for issue {issue.tracking_code}")
        return False

    try:
        html_body = render_template_string(
            STATUS_UPDATE_TEMPLATE,
            issue_title=issue.title,
            tracking_code=issue.tracking_code,
            location=issue.location,
            previous_status=previous_status,
            new_status=new_status,
            note=note,
            department=issue.department.name if issue.department else None,
        )

        msg = Message(
            subject=f"[Civic Issue Update] {issue.title} - Status Changed to {new_status.replace('_', ' ').title()}",
            recipients=[recipient_email],
            html=html_body,
        )
        mail.send(msg)
        logger.info(f"Status update notification sent for issue {issue.tracking_code}")
        return True

    except Exception as e:
        logger.error(f"Failed to send status notification for issue {issue.tracking_code}: {e}")
        return False


def send_issue_created_notification(issue: "Issue") -> bool:
    """Send confirmation email when a new issue is created.
    
    Returns True if email was sent successfully, False otherwise.
    """
    if not is_mail_enabled():
        logger.info("Email notifications disabled, skipping issue created notification")
        return False

    if not issue.notify_on_status_change:
        return False

    recipient_email = get_notification_email(issue)
    if not recipient_email:
        return False

    try:
        html_body = render_template_string(
            ISSUE_CREATED_TEMPLATE,
            issue_title=issue.title,
            tracking_code=issue.tracking_code,
            location=issue.location,
            department=issue.department.name if issue.department else "Processing",
        )

        msg = Message(
            subject=f"[Civic Issue] Your Report Has Been Submitted - {issue.tracking_code}",
            recipients=[recipient_email],
            html=html_body,
        )
        mail.send(msg)
        logger.info(f"Issue created notification sent for {issue.tracking_code}")
        return True

    except Exception as e:
        logger.error(f"Failed to send issue created notification for {issue.tracking_code}: {e}")
        return False


__all__ = [
    "is_mail_enabled",
    "get_notification_email",
    "send_status_update_notification",
    "send_issue_created_notification",
]
