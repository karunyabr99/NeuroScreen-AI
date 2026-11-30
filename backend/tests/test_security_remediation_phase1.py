import io
import os
import stat
import sys
import tempfile
import uuid
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")

import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

backend_dir = Path(__file__).resolve().parent.parent
root_dir = backend_dir.parent
sys.path.insert(0, str(backend_dir))
sys.path.insert(0, str(root_dir))

from app.core.config import settings
from app.core.database import Base, get_db
from app.core.security import build_content_disposition, ensure_restricted_dir, get_password_hash
from app.main import app
from app.models.patient import Patient
from app.models.user import User
from app.services.auth_service import AuthService


SQLALCHEMY_DATABASE_URL = "sqlite:///:memory:"
engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


@pytest.fixture(autouse=True)
def isolated_db():
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    try:
        AuthService.seed_default_users(db)
        if not db.query(User).filter(User.email == "assessor_b@neuroscreen.ai").first():
            db.add(
                User(
                    email="assessor_b@neuroscreen.ai",
                    full_name="Assessor Clinic B",
                    role="Assessor",
                    clinic_id="CLINIC-B",
                    hashed_password=get_password_hash("ClinicB@12345"),
                    is_active=True,
                )
            )
            db.commit()
    finally:
        db.close()

    def override_get_db():
        s = TestingSessionLocal()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_db] = override_get_db
    yield
    app.dependency_overrides.pop(get_db, None)
    Base.metadata.drop_all(bind=engine)


client = TestClient(app)


def _session_headers() -> dict:
    resp = client.post("/api/v1/auth/session-intake")
    assert resp.status_code == 200
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def _login_headers(email: str, password: str) -> dict:
    resp = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def _png_bytes() -> bytes:
    arr = np.full((240, 320, 3), 140, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_docker_ignore_and_non_root_container_config():
    dockerignore = (root_dir / ".dockerignore").read_text()
    for pattern in (
        "**/.env",
        "**/.env.*",
        "!**/.env*.example",
        "backend/backups/",
        "backend/storage/",
        "ml_engine/weights/",
        "ml_engine/vision/models/",
        "ml_engine/datasets/*",
        "!ml_engine/datasets/.gitkeep",
    ):
        assert pattern in dockerignore

    dockerfile = (root_dir / "Dockerfile").read_text()
    assert "USER neuroscreen" in dockerfile
    assert "(including weights and .task/.pt models)" not in dockerfile
    assert "fetch_model_artifacts.py" in dockerfile


def test_vite_local_only_binding_and_port_5174_cors_support():
    vite_cfg = (root_dir / "frontend" / "vite.config.ts").read_text()
    assert "host: '127.0.0.1'" in vite_cfg
    assert "host: true" not in vite_cfg
    assert "0.0.0.0" not in vite_cfg
    assert "http://127.0.0.1:8000" in vite_cfg
    assert "http://localhost:5174" in settings.BACKEND_CORS_ORIGINS
    assert "http://127.0.0.1:5174" in settings.BACKEND_CORS_ORIGINS

    preflight = client.options(
        "/api/v1/patients/",
        headers={
            "Origin": "http://127.0.0.1:5174",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Authorization, Content-Type",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == "http://127.0.0.1:5174"
    allow_methods = preflight.headers.get("access-control-allow-methods", "")
    assert "*" not in allow_methods


def test_research_ml_requires_staff_and_blocks_path_traversal(monkeypatch):
    session_headers = _session_headers()
    staff_headers = _login_headers("researcher@neuroscreen.ai", "Researcher@12345")

    # 1. Public participant sessions MUST be rejected from dataset operations
    assert client.get("/api/v1/ml/datasets", headers=session_headers).status_code == 403
    assert client.get("/api/v1/ml/preview-dataset", headers=session_headers).status_code == 403
    assert client.post("/api/v1/ml/preview-dataset", headers=session_headers).status_code == 403
    assert (
        client.post(
            "/api/v1/ml/upload-dataset",
            headers=session_headers,
            files={"file": ("valid.csv", b"a,b\n1,0\n", "text/csv")},
        ).status_code
        == 403
    )
    assert client.post("/api/v1/ml/train", json={}, headers=session_headers).status_code == 403

    # 2. Staff research dataset listing & preview still succeed
    assert client.get("/api/v1/ml/datasets", headers=staff_headers).status_code == 200
    preview_ok = client.get("/api/v1/ml/preview-dataset", headers=staff_headers)
    assert preview_ok.status_code == 200
    assert preview_ok.json()["row_count"] == 1054

    # 3. Traversal, absolute paths, and unsupported extensions MUST fail
    bad_names = [
        "../backend/.env",
        "../../backend/neuroscreen.db",
        "/etc/passwd",
        "\\windows\\system32\\drivers\\etc\\hosts",
        "toddler_autism_dataset_july_2018.py",
        ".hidden.csv",
    ]
    for bad in bad_names:
        r_prev = client.get(f"/api/v1/ml/preview-dataset?dataset_name={bad}", headers=staff_headers)
        assert r_prev.status_code == 400, f"Expected 400 for {bad}, got {r_prev.status_code}"
        r_train = client.post("/api/v1/ml/train", json={"dataset_name": bad}, headers=staff_headers)
        assert r_train.status_code == 400, f"Expected 400 for train {bad}, got {r_train.status_code}"

    # 4. Upload filename sanitization, extension check, and size cap
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_datasets = Path(tmpdir).resolve()
        monkeypatch.setattr("app.api.v1.endpoints.research_ml._datasets_dir", lambda: tmp_datasets)

        assert (
            client.post(
                "/api/v1/ml/upload-dataset",
                headers=staff_headers,
                files={"file": ("../escape.csv", b"A1,Class/ASD Traits\n1,YES\n", "text/csv")},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/v1/ml/upload-dataset",
                headers=staff_headers,
                files={"file": ("payload.txt", b"A1,Class/ASD Traits\n1,YES\n", "text/plain")},
            ).status_code
            == 400
        )
        monkeypatch.setattr("app.api.v1.endpoints.research_ml.MAX_DATASET_UPLOAD_BYTES", 64)
        oversize = client.post(
            "/api/v1/ml/upload-dataset",
            headers=staff_headers,
            files={"file": ("big.csv", b"col1,col2\n" + b"1,0\n" * 40, "text/csv")},
        )
        assert oversize.status_code == 413
        assert list(tmp_datasets.glob("*.csv")) == []

        monkeypatch.setattr("app.api.v1.endpoints.research_ml.MAX_DATASET_UPLOAD_BYTES", 1024 * 1024)
        valid_up = client.post(
            "/api/v1/ml/upload-dataset",
            headers=staff_headers,
            files={"file": ("research sample.csv", b"A1,Class/ASD Traits\n1,YES\n0,NO\n", "text/csv")},
        )
        assert valid_up.status_code == 200, valid_up.text
        saved_name = valid_up.json()["filename"]
        assert saved_name.startswith("uploaded_")
        assert (tmp_datasets / saved_name).exists()


def test_dev_testing_blocked_for_public_sessions_and_in_production(monkeypatch):
    session_headers = _session_headers()
    staff_headers = _login_headers("assessor@neuroscreen.ai", "Assessor@12345")
    admin_headers = _login_headers("admin@neuroscreen.ai", "Admin@12345")

    # Public sessions cannot call dev-testing routes in dev/test
    assert client.get("/api/v1/dev-testing/assets", headers=session_headers).status_code == 403
    assert client.get("/api/v1/dev-testing/sample-media/photo", headers=session_headers).status_code == 403
    assert client.post("/api/v1/dev-testing/synthetic-participant", json={}, headers=session_headers).status_code == 403

    # Staff works in non-production
    assert client.get("/api/v1/dev-testing/assets", headers=staff_headers).status_code == 200

    # Production mode blocks even staff/admin callers
    monkeypatch.setattr(settings, "APP_ENV", "production")
    assert client.get("/api/v1/dev-testing/assets", headers=admin_headers).status_code == 403
    assert client.get("/api/v1/dev-testing/sample-media/photo", headers=admin_headers).status_code == 403
    assert client.post("/api/v1/dev-testing/synthetic-participant", json={}, headers=admin_headers).status_code == 403


def test_http_security_headers_and_content_disposition_sanitization(monkeypatch):
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        build_content_disposition("attachment", "report.pdf\r\nX-Injected: evil")
    assert exc_info.value.status_code == 400

    header_val = build_content_disposition("attachment", 'odd"name;sep path/report.pdf')
    assert "\r" not in header_val and "\n" not in header_val
    assert header_val == 'attachment; filename="odd_name_sep_path_report.pdf"' or header_val == 'attachment; filename="report.pdf"'

    # Verify security headers are present on normal API responses
    headers = _session_headers()
    health = client.get("/api/v1/health")
    assert health.headers.get("x-content-type-options") == "nosniff"
    assert health.headers.get("x-frame-options") == "DENY"
    assert health.headers.get("cache-control") == "no-store"
    assert "camera=(self)" in health.headers.get("permissions-policy", "")

    # Reject CR/LF injection via JSON endpoint (staff & session input)
    admin_headers = _login_headers("admin@neuroscreen.ai", "Admin@12345")
    bad_pat = client.post(
        "/api/v1/patients/",
        headers=admin_headers,
        json={"anonymized_id": "BAD\r\nINJECT", "age_months": 24, "biological_sex": "Female", "is_synthetic": True},
    )
    assert bad_pat.status_code == 400

    # Verify sanitized quoted Content-Disposition on media upload -> PDF/stream in isolated temp storage
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_media = Path(tmpdir).resolve()
        monkeypatch.setattr(settings, "MEDIA_STORAGE_DIR", tmp_media)
        monkeypatch.setattr(settings, "PERSISTENT_DISK_DIR", None)

        p_resp = client.post(
            "/api/v1/patients/",
            headers=headers,
            json={"age_months": 24, "biological_sex": "Female", "is_synthetic": True},
        )
        assert p_resp.status_code == 201
        pid = p_resp.json()["id"]
        c_resp = client.post(
            f"/api/v1/research/consent/{pid}",
            headers=headers,
            json={
                "consent_status": "granted",
                "guardian_relationship": "Parent",
                "ethics_approval_ref": "SYNTHETIC-DEMO-ONLY",
            },
        )
        assert c_resp.status_code == 200

        up = client.post(
            "/api/v1/media/upload",
            headers=headers,
            data={"patient_id": pid, "media_type": "image", "task_context": "free_play"},
            files={"file": ('odd;file"name.png', _png_bytes(), "image/png")},
        )
        assert up.status_code == 201, up.text
        mid = up.json()["id"]

        stream = client.get(f"/api/v1/media/{mid}/stream", headers=headers)
        assert stream.status_code == 200
        disp = stream.headers.get("content-disposition", "")
        assert disp.startswith('inline; filename="')
        assert ";" not in disp.split('filename="', 1)[1]
        assert "\r" not in disp and "\n" not in disp

        an = client.post(
            f"/api/v1/media/{mid}/analyze",
            headers=headers,
            json={"task_context": "free_play"},
        )
        assert an.status_code == 200
        pdf = client.get(f"/api/v1/media/{mid}/pdf", headers=headers)
        assert pdf.status_code == 200
        assert pdf.content.startswith(b"%PDF-")
        assert pdf.headers.get("x-content-type-options") == "nosniff"
        assert pdf.headers.get("content-disposition", "").startswith('attachment; filename="')


def test_media_upload_applies_restrictive_permissions_in_new_directory(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        new_media_dir = Path(tmpdir) / "private_media"
        new_backup_dir = Path(tmpdir) / "private_backups"
        ensure_restricted_dir(new_backup_dir)
        assert stat.S_IMODE(new_backup_dir.stat().st_mode) == 0o700

        monkeypatch.setattr(settings, "MEDIA_STORAGE_DIR", new_media_dir)
        monkeypatch.setattr(settings, "PERSISTENT_DISK_DIR", None)

        headers = _session_headers()
        p_resp = client.post(
            "/api/v1/patients/",
            headers=headers,
            json={"age_months": 24, "biological_sex": "Male", "is_synthetic": True},
        )
        assert p_resp.status_code == 201
        pid = p_resp.json()["id"]
        c_resp = client.post(
            f"/api/v1/research/consent/{pid}",
            headers=headers,
            json={
                "consent_status": "granted",
                "guardian_relationship": "Parent",
                "ethics_approval_ref": "SYNTHETIC-DEMO-ONLY",
            },
        )
        assert c_resp.status_code == 200

        up = client.post(
            "/api/v1/media/upload",
            headers=headers,
            data={"patient_id": pid, "media_type": "image", "task_context": "free_play"},
            files={"file": ("perm_test.png", _png_bytes(), "image/png")},
        )
        assert up.status_code == 201, up.text
        assert stat.S_IMODE(new_media_dir.stat().st_mode) == 0o700
        created_files = list(new_media_dir.glob("*.png"))
        assert len(created_files) == 1
        assert stat.S_IMODE(created_files[0].stat().st_mode) == 0o600


def test_patient_anonymized_id_cross_session_and_cross_clinic_anti_enumeration():
    # Seed private record inside CLINIC-A directly
    db = TestingSessionLocal()
    try:
        db.add(
            Patient(
                id=str(uuid.uuid4()),
                anonymized_id="CLINIC-SECRET-999",
                age_months=24,
                biological_sex="Male",
                referral_source="Clinic A",
                clinic_id="CLINIC-A",
                is_synthetic=False,
                consent_status="granted",
            )
        )
        db.commit()
    finally:
        db.close()

    # Public session submitting existing CLINIC-A ID vs unseen ID behaves identically (no 409 oracle)
    sess_headers = _session_headers()
    probe_existing = client.post(
        "/api/v1/patients/",
        headers=sess_headers,
        json={"anonymized_id": "CLINIC-SECRET-999", "age_months": 24, "biological_sex": "Male"},
    )
    probe_absent = client.post(
        "/api/v1/patients/",
        headers=sess_headers,
        json={"anonymized_id": "NEVER-SEEN-999", "age_months": 24, "biological_sex": "Male"},
    )
    assert probe_existing.status_code == 201
    assert probe_absent.status_code == 201
    assert probe_existing.json()["anonymized_id"] != "CLINIC-SECRET-999"

    # Cross-clinic Assessor B cannot probe CLINIC-A IDs via 409 conflict
    assessor_b = _login_headers("assessor_b@neuroscreen.ai", "ClinicB@12345")
    b_existing = client.post(
        "/api/v1/patients/",
        headers=assessor_b,
        json={"anonymized_id": "CLINIC-SECRET-999", "age_months": 28, "biological_sex": "Female"},
    )
    assert b_existing.status_code == 201
    assert b_existing.json()["anonymized_id"] == "CLINIC-B-CLINIC-SECRET-999"

    # Repeating the same ID within Assessor B's own clinic still triggers 409 within their clinic
    b_dup = client.post(
        "/api/v1/patients/",
        headers=assessor_b,
        json={"anonymized_id": "CLINIC-SECRET-999", "age_months": 28, "biological_sex": "Female"},
    )
    assert b_dup.status_code == 409
