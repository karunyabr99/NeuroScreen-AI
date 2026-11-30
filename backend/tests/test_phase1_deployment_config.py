import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

backend_dir = Path(__file__).resolve().parent.parent
root_dir = backend_dir.parent
sys.path.insert(0, str(backend_dir))
sys.path.insert(0, str(root_dir))

from app.core.config import Settings, settings
from app.core.database import Base, get_db
from app.main import app
from app.models.media import MediaUpload
from app.services.auth_service import AuthService


def test_persistent_disk_paths_configurable_without_breaking_local_defaults(monkeypatch):
    monkeypatch.delenv("PERSISTENT_DISK_DIR", raising=False)
    monkeypatch.delenv("SQLITE_DB_PATH", raising=False)
    monkeypatch.delenv("MEDIA_STORAGE_DIR", raising=False)
    monkeypatch.delenv("SAMPLE_MEDIA_DIR", raising=False)

    # Local defaults when PERSISTENT_DISK_DIR is unset
    local_cfg = Settings(JWT_SECRET_KEY="A" * 64)
    assert local_cfg.resolved_db_path == (local_cfg.BASE_DIR / "neuroscreen.db").resolve()
    assert local_cfg.resolved_media_storage_dir == (local_cfg.BASE_DIR / "storage" / "media").resolve()
    assert local_cfg.DATABASE_URL == f"sqlite:///{local_cfg.resolved_db_path}"
    assert local_cfg.PRODUCTION_ENCRYPTED_STORAGE_VERIFIED is False
    assert local_cfg.YOLO_CONFIG_DIR == "/tmp/ultralytics"
    assert local_cfg.MPLCONFIGDIR == "/tmp/matplotlib"

    # Persistent disk routing when PERSISTENT_DISK_DIR is set (e.g. Render /var/data)
    with tempfile.TemporaryDirectory() as tmpdir:
        disk_path = Path(tmpdir).resolve()
        render_cfg = Settings(
            JWT_SECRET_KEY="A" * 64,
            PERSISTENT_DISK_DIR=disk_path,
        )
        assert render_cfg.resolved_db_path == (disk_path / "neuroscreen.db").resolve()
        assert render_cfg.resolved_media_storage_dir == (disk_path / "media").resolve()
        assert render_cfg.resolved_sample_media_dir == (disk_path / "sample_test_media").resolve()
        assert render_cfg.DATABASE_URL == f"sqlite:///{(disk_path / 'neuroscreen.db').resolve()}"


def test_dockerfile_dockerignore_and_prod_env_template_safety():
    dockerfile = (root_dir / "Dockerfile").read_text()
    assert "FROM python:3.11-slim" in dockerfile
    assert "ffmpeg" in dockerfile
    assert "libgl1" in dockerfile
    assert "libglib2.0-0" in dockerfile
    assert "opencv-contrib-python-headless==5.0.0.93" in dockerfile
    assert "YOLO_CONFIG_DIR=/tmp/ultralytics" in dockerfile
    assert "--workers 1" in dockerfile
    assert "uvicorn app.main:app" in dockerfile

    dockerignore = (root_dir / ".dockerignore").read_text()
    for ignored in (".env", "backend/neuroscreen.db*", "backend/storage/", "backend/backups/", "frontend/"):
        assert ignored in dockerignore

    prod_env = (root_dir / ".env.production.example").read_text()
    assert "APP_ENV=production" in prod_env
    assert "PRODUCTION_ENCRYPTED_STORAGE_VERIFIED=false" in prod_env
    assert "PERSISTENT_DISK_DIR=/var/data" in prod_env
    assert "YOLO_CONFIG_DIR=/tmp/ultralytics" in prod_env
    assert "Admin@12345" not in prod_env


def test_media_upload_and_delete_respect_configured_media_storage_dir(monkeypatch):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    try:
        AuthService.seed_default_users(db)
    finally:
        db.close()

    def override_get_db():
        s = TestingSessionLocal()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_disk = Path(tmpdir).resolve()
            monkeypatch.setattr(settings, "PERSISTENT_DISK_DIR", custom_disk)
            monkeypatch.setattr(settings, "MEDIA_STORAGE_DIR", None)

            sess = client.post("/api/v1/auth/session-intake").json()
            headers = {"Authorization": f"Bearer {sess['access_token']}"}
            admin_login = client.post(
                "/api/v1/auth/login",
                json={"email": "admin@neuroscreen.ai", "password": "Admin@12345"},
            ).json()
            admin_headers = {"Authorization": f"Bearer {admin_login['access_token']}"}

            # Synthetic demo participant & sample PNG uploaded to custom persistent media folder (staff-authorized dev route)
            syn_id = client.post(
                "/api/v1/dev-testing/synthetic-participant",
                json={"age_months": 24, "biological_sex": "male"},
                headers=admin_headers,
            ).json()["id"]
            png_bytes = client.get("/api/v1/dev-testing/sample-media/photo", headers=admin_headers).content

            up = client.post(
                "/api/v1/media/upload",
                headers=admin_headers,
                data={"patient_id": syn_id, "media_type": "image", "task_context": "free_play"},
                files={"file": ("disk_test.png", png_bytes, "image/png")},
            )
            assert up.status_code == 201, up.text
            media_id = up.json()["id"]

            check_db = TestingSessionLocal()
            try:
                media_row = check_db.query(MediaUpload).filter(MediaUpload.id == media_id).first()
                assert media_row is not None
                stored_path = Path(media_row.file_path).resolve()
            finally:
                check_db.close()

            expected_media_dir = (custom_disk / "media").resolve()
            assert expected_media_dir in stored_path.parents
            assert stored_path.exists()

            # Deleting synthetic participant removes file cleanly from custom disk
            assert client.delete(f"/api/v1/patients/{syn_id}", headers=admin_headers).status_code == 204
            assert not stored_path.exists()
    finally:
        app.dependency_overrides.pop(get_db, None)
        Base.metadata.drop_all(bind=engine)
