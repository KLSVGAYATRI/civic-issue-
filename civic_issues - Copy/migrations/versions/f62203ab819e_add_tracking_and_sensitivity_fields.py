"""Add tracking and sensitivity fields

Revision ID: f62203ab819e
Revises: 
Create Date: 2025-12-09 19:49:54.697205

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = 'f62203ab819e'
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table('issues', schema=None) as batch_op:
        batch_op.add_column(sa.Column('reporter_name_ciphertext', sa.LargeBinary(), nullable=True))
        batch_op.add_column(sa.Column('sensitivity_level', sa.String(length=32), nullable=False, server_default='normal'))
        batch_op.add_column(sa.Column('severity_level', sa.String(length=32), nullable=False, server_default='medium'))
        batch_op.add_column(
            sa.Column(
                'tracking_code',
                sa.String(length=12),
                nullable=False,
                server_default=sa.text("substr(md5(random()::text), 1, 12)"),
            )
        )
        batch_op.add_column(sa.Column('submitted_by_user_id', sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column('assigned_to_user_id', sa.Integer(), nullable=True))
        batch_op.create_unique_constraint('uq_issues_tracking_code', ['tracking_code'])
        batch_op.create_foreign_key('fk_issues_assigned_to_user', 'users', ['assigned_to_user_id'], ['id'])
        batch_op.create_foreign_key('fk_issues_submitted_by_user', 'users', ['submitted_by_user_id'], ['id'])

    with op.batch_alter_table('issues', schema=None) as batch_op:
        batch_op.alter_column('sensitivity_level', server_default=None)
        batch_op.alter_column('severity_level', server_default=None)
        batch_op.alter_column('tracking_code', server_default=None)


def downgrade():
    with op.batch_alter_table('issues', schema=None) as batch_op:
        batch_op.drop_constraint('fk_issues_submitted_by_user', type_='foreignkey')
        batch_op.drop_constraint('fk_issues_assigned_to_user', type_='foreignkey')
        batch_op.drop_constraint('uq_issues_tracking_code', type_='unique')
        batch_op.drop_column('assigned_to_user_id')
        batch_op.drop_column('submitted_by_user_id')
        batch_op.drop_column('tracking_code')
        batch_op.drop_column('severity_level')
        batch_op.drop_column('sensitivity_level')
        batch_op.drop_column('reporter_name_ciphertext')
