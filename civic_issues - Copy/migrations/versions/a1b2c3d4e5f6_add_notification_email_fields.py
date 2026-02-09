"""add notification email fields

Revision ID: a1b2c3d4e5f6
Revises: f62203ab819e
Create Date: 2024-12-19 10:00:00.000000

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = 'a1b2c3d4e5f6'
down_revision = 'f62203ab819e'
branch_labels = None
depends_on = None


def upgrade():
    # Add notification email fields to issues table
    op.add_column('issues', sa.Column('notification_email_ciphertext', sa.LargeBinary(), nullable=True))
    op.add_column('issues', sa.Column('notify_on_status_change', sa.Boolean(), nullable=False, server_default='false'))


def downgrade():
    op.drop_column('issues', 'notify_on_status_change')
    op.drop_column('issues', 'notification_email_ciphertext')
