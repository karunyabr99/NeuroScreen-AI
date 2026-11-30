import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
import urllib.error
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")

import pytest

backend_dir = Path(__file__).resolve().parent.parent
root_dir = backend_dir.parent
sys.path.insert(0, str(backend_dir))
sys.path.insert(0, str(root_dir))

from app.core.config import Settings  # noqa: E402
from backend.scripts import fetch_model_artifacts as fetcher  # noqa: E402
from ml_engine.config import (  # noqa: E402
    REQUIRED_ML_ARTIFACTS,
    REQUIRED_VISION_ARTIFACTS,
    get_datasets_dir,
    get_vision_models_dir,
    get_weights_dir,
    validate_required_artifacts,
)
from ml_engine.registry.model_registry import ModelRegistry  # noqa: E402
from ml_engine.vision.eye_gaze_analyzer import EyeGazeObservationAnalyzer  # noqa: E402
from ml_engine.vision.object_detector import ObjectDetector  # noqa: E402
from ml_engine.vision.unified_cv_engine import UnifiedCVEngine  # noqa: E402


def _make_valid_artifacts_tarball(
    dest_path: Path,
    omit_rel_paths: set[str] | None = None,
    wrapper_dir: str = "",
) -> str:
    omit_rel_paths = omit_rel_paths or set()
    prefix = f"{wrapper_dir.strip('/')}/" if wrapper_dir else ""

    with tarfile.open(dest_path, mode="w:gz") as tf:
        for rel in REQUIRED_ML_ARTIFACTS:
            if rel in omit_rel_paths:
                continue
            arcname = f"{prefix}weights/{rel}"
            payload = (
                json.dumps({"model": rel, "status": "ok"}).encode("utf-8")
                if rel.endswith(".json")
                else b"JOBLIB-DUMMY-ARTIFACT-BYTES"
            )
            info = tarfile.TarInfo(name=arcname)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))

        for rel in REQUIRED_VISION_ARTIFACTS:
            if rel in omit_rel_paths:
                continue
            arcname = f"{prefix}vision/models/{rel}"
            payload = b"VISION-MODEL-DUMMY-BYTES"
            info = tarfile.TarInfo(name=arcname)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))

    return hashlib.sha256(dest_path.read_bytes()).hexdigest()


def test_configurable_artifact_paths_and_registry_lasso_fix(monkeypatch, tmp_path):
    custom_root = tmp_path / "custom_artifacts"
    weights_dir = custom_root / "weights"
    research_dir = weights_dir / "research_ml"
    vision_dir = custom_root / "vision" / "models"
    datasets_dir = custom_root / "datasets"
    research_dir.mkdir(parents=True)
    vision_dir.mkdir(parents=True)
    datasets_dir.mkdir(parents=True)

    # Local defaults when env vars are unset
    for key in ("NEUROSCREEN_ARTIFACTS_DIR", "ML_WEIGHTS_DIR", "VISION_MODELS_DIR", "ML_DATASETS_DIR"):
        monkeypatch.delenv(key, raising=False)
    assert get_weights_dir() == (root_dir / "ml_engine" / "weights").resolve()
    assert get_vision_models_dir() == (root_dir / "ml_engine" / "vision" / "models").resolve()
    assert get_datasets_dir() == (root_dir / "ml_engine" / "datasets").resolve()

    # Overriding NEUROSCREEN_ARTIFACTS_DIR routes ML + vision + datasets dynamically
    monkeypatch.setenv("NEUROSCREEN_ARTIFACTS_DIR", str(custom_root))
    ModelRegistry.reset()
    try:
        assert get_weights_dir() == weights_dir.resolve()
        assert get_vision_models_dir() == vision_dir.resolve()
        assert get_datasets_dir() == datasets_dir.resolve()
        assert ObjectDetector.get_model_path() == (vision_dir / "yolo11n.pt").resolve()
        assert UnifiedCVEngine.get_pose_model_path() == (vision_dir / "pose_landmarker_lite.task").resolve()
        assert UnifiedCVEngine.get_hand_model_path() == (vision_dir / "hand_landmarker.task").resolve()
        assert EyeGazeObservationAnalyzer.get_model_path() == (vision_dir / "face_landmarker.task").resolve()

        # Missing lasso files report unmounted/uncalibrated cleanly (never falsely calibrated)
        missing_lasso = ModelRegistry.get_model_status("lasso_logistic")
        assert missing_lasso["checkpoint_found"] is False
        assert missing_lasso["is_trained"] is False
        assert missing_lasso["is_calibrated"] is False

        # Populate actual research filenames -> lasso_logistic resolves lasso_logistic_research.joblib
        (research_dir / "lasso_logistic_research.joblib").write_bytes(b"lasso-model")
        (research_dir / "lasso_logistic_preprocessor.joblib").write_bytes(b"lasso-prep")
        present_lasso = ModelRegistry.get_model_status("lasso_logistic")
        assert present_lasso["checkpoint_found"] is True
        assert present_lasso["is_trained"] is True
        assert present_lasso["is_calibrated"] is True
        assert present_lasso["weights_path"] == str((research_dir / "lasso_logistic_research.joblib").resolve())
    finally:
        ModelRegistry.reset()


def test_required_artifacts_validation_and_production_fail_closed(tmp_path):
    w_dir = tmp_path / "weights"
    v_dir = tmp_path / "vision" / "models"
    (w_dir / "research_ml").mkdir(parents=True)
    v_dir.mkdir(parents=True)

    tar_path = tmp_path / "bundle.tar.gz"
    _make_valid_artifacts_tarball(tar_path)
    fetcher.safe_extract_archive(tar_path, tmp_path / "extracted")

    valid_report = validate_required_artifacts(
        weights_dir=tmp_path / "extracted" / "weights",
        vision_models_dir=tmp_path / "extracted" / "vision" / "models",
    )
    assert valid_report["valid"] is True
    assert valid_report["verified_count"] == 15

    # Remove one required vision file & corrupt one JSON metadata -> must fail cleanly
    (tmp_path / "extracted" / "vision" / "models" / "face_landmarker.task").unlink()
    (tmp_path / "extracted" / "weights" / "toddler_model_metadata.json").write_text("{bad json")

    bad_cfg = Settings(
        APP_ENV="production",
        JWT_SECRET_KEY="Z" * 64,
        BACKEND_CORS_ORIGINS=["https://neuroscreen.example.org"],
        PRODUCTION_ENCRYPTED_STORAGE_VERIFIED=True,
        NEUROSCREEN_ARTIFACTS_DIR=tmp_path / "extracted",
        REQUIRE_MODEL_ARTIFACTS=True,
    )
    with pytest.raises(RuntimeError, match="REQUIRE_MODEL_ARTIFACTS=true failed"):
        bad_cfg.validate_production_security()


def test_successful_download_cache_reuse_and_token_redaction(monkeypatch, tmp_path, capsys):
    tar_path = tmp_path / "release.tar.gz"
    expected_sha = _make_valid_artifacts_tarball(tar_path, wrapper_dir="ns-bundle")
    tar_bytes = tar_path.read_bytes()

    target_root = tmp_path / "render_disk" / "model_artifacts"
    secret_token = "github_pat_SUPER_SECRET_TOKEN_VALUE_12345"

    calls = []

    class _MockResp:
        def __init__(self, status: int, body: bytes):
            self.status = status
            self._bio = io.BytesIO(body)

        def read(self, n: int = -1) -> bytes:
            return self._bio.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _MockOpener:
        def open(self, req, timeout=30):
            calls.append((req.full_url, dict(req.header_items())))
            if "/releases/tags/" in req.full_url:
                payload = json.dumps({
                    "assets": [
                        {
                            "name": "neuroscreen-artifacts-v1.0.0.tar.gz",
                            "url": "https://api.github.com/repos/org/priv/releases/assets/99",
                        }
                    ]
                }).encode("utf-8")
                return _MockResp(200, payload)
            return _MockResp(200, tar_bytes)

    monkeypatch.setattr(fetcher, "_build_opener", lambda: _MockOpener())
    monkeypatch.setenv("NEUROSCREEN_ARTIFACTS_DIR", str(target_root))
    monkeypatch.setenv("ARTIFACTS_GITHUB_REPO", "org/priv")
    monkeypatch.setenv("ARTIFACTS_RELEASE_TAG", "v1.0.0")
    monkeypatch.setenv("ARTIFACTS_GITHUB_TOKEN", secret_token)
    monkeypatch.setenv("ARTIFACTS_EXPECTED_SHA256", expected_sha)
    monkeypatch.setenv("REQUIRE_MODEL_ARTIFACTS", "true")

    # First run downloads and validates
    rc1 = fetcher.main()
    out1 = capsys.readouterr()
    assert rc1 == 0
    assert secret_token not in out1.out + out1.err
    parsed1 = json.loads(out1.out)
    assert parsed1["status"] == "downloaded"
    assert parsed1["verified_count"] == 15
    assert (target_root / "weights" / "toddler_questionnaire_model.joblib").is_file()
    assert (target_root / "vision" / "models" / "face_landmarker.task").is_file()
    assert len(calls) == 2

    # Second run reuses persistent cache without calling GitHub API
    rc2 = fetcher.main()
    out2 = capsys.readouterr()
    assert rc2 == 0
    parsed2 = json.loads(out2.out)
    assert parsed2["status"] == "cache_hit"
    assert len(calls) == 2


def test_checksum_mismatch_missing_token_and_network_failure(monkeypatch, tmp_path, capsys):
    tar_path = tmp_path / "release.tar.gz"
    _make_valid_artifacts_tarball(tar_path)
    tar_bytes = tar_path.read_bytes()
    target_root = tmp_path / "artifacts"

    secret_token = "github_pat_SENSITIVE_TOKEN_987654"
    monkeypatch.setenv("NEUROSCREEN_ARTIFACTS_DIR", str(target_root))
    monkeypatch.setenv("ARTIFACTS_GITHUB_REPO", "org/priv")
    monkeypatch.setenv("ARTIFACTS_RELEASE_TAG", "v1.0.0")
    monkeypatch.setenv("ARTIFACTS_EXPECTED_SHA256", "0" * 64)

    # 1. Missing token
    monkeypatch.delenv("ARTIFACTS_GITHUB_TOKEN", raising=False)
    assert fetcher.main() == 1
    assert "missing" in capsys.readouterr().err.lower()

    # 2. Checksum mismatch
    class _MockOpener:
        def open(self, req, timeout=30):
            class _R:
                def __init__(self, b):
                    self.status = 200
                    self._b = io.BytesIO(b)
                def read(self, n=-1): return self._b.read(n)
                def __enter__(self): return self
                def __exit__(self, *a): return False
            if "/releases/tags/" in req.full_url:
                return _R(json.dumps({"assets": [{"name": "bundle.tar.gz", "url": "https://api.github.com/a/1"}]}).encode())
            return _R(tar_bytes)

    monkeypatch.setenv("ARTIFACTS_GITHUB_TOKEN", secret_token)
    monkeypatch.setattr(fetcher, "_build_opener", lambda: _MockOpener())
    assert fetcher.main() == 1
    err_checksum = capsys.readouterr().err
    assert "sha-256 verification failed" in err_checksum.lower()
    assert secret_token not in err_checksum
    assert not (target_root / "weights").exists()

    # 3. Network failure never leaks token
    class _FailOpener:
        def open(self, req, timeout=30):
            raise urllib.error.URLError(f"Connection refused for header {secret_token}")

    monkeypatch.setattr(fetcher, "_build_opener", lambda: _FailOpener())
    assert fetcher.main() == 1
    err_net = capsys.readouterr().err
    assert secret_token not in err_net
    assert "[REDACTED]" in err_net or "network error" in err_net.lower()


def test_missing_files_in_archive_and_unsafe_tar_paths_rejected(monkeypatch, tmp_path):
    # 1. Unsafe tar members rejected before extraction
    unsafe_cases = [
        ("traversal", "../evil.txt", tarfile.REGTYPE, b"x", ""),
        ("absolute", "/etc/passwd", tarfile.REGTYPE, b"x", ""),
        ("backslash", "weights\\evil.txt", tarfile.REGTYPE, b"x", ""),
        ("symlink", "weights/link", tarfile.SYMTYPE, b"", "/etc/passwd"),
        ("hardlink", "weights/hard", tarfile.LNKTYPE, b"", "weights/target"),
    ]
    for label, name, ttype, body, linkname in unsafe_cases:
        arc = tmp_path / f"unsafe_{label}.tar.gz"
        with tarfile.open(arc, "w:gz") as tf:
            info = tarfile.TarInfo(name=name)
            info.type = ttype
            info.size = len(body)
            info.linkname = linkname
            tf.addfile(info, io.BytesIO(body) if ttype == tarfile.REGTYPE else None)
        with pytest.raises(ValueError):
            fetcher.safe_extract_archive(arc, tmp_path / f"stage_{label}")

    # 2. Incomplete archive missing face_landmarker.task rejected atomically
    incomplete_arc = tmp_path / "incomplete.tar.gz"
    sha = _make_valid_artifacts_tarball(incomplete_arc, omit_rel_paths={"face_landmarker.task"})
    tar_bytes = incomplete_arc.read_bytes()

    class _MockOpener:
        def open(self, req, timeout=30):
            class _R:
                def __init__(self, b):
                    self.status = 200
                    self._b = io.BytesIO(b)
                def read(self, n=-1): return self._b.read(n)
                def __enter__(self): return self
                def __exit__(self, *a): return False
            if "/releases/tags/" in req.full_url:
                return _R(json.dumps({"assets": [{"name": "inc.tar.gz", "url": "https://api.github.com/a/1"}]}).encode())
            return _R(tar_bytes)

    target_root = tmp_path / "atomic_target"
    monkeypatch.setattr(fetcher, "_build_opener", lambda: _MockOpener())
    monkeypatch.setenv("NEUROSCREEN_ARTIFACTS_DIR", str(target_root))
    monkeypatch.setenv("ARTIFACTS_GITHUB_REPO", "org/priv")
    monkeypatch.setenv("ARTIFACTS_RELEASE_TAG", "v1.0.0")
    monkeypatch.setenv("ARTIFACTS_GITHUB_TOKEN", "github_pat_DUMMY_TOKEN")
    monkeypatch.setenv("ARTIFACTS_EXPECTED_SHA256", sha)

    with pytest.raises(RuntimeError, match="failed required artifact validation"):
        fetcher.bootstrap_artifacts()
    assert not (target_root / "weights").exists()


def test_local_development_fallback_without_github_credentials(monkeypatch, capsys):
    for key in (
        "NEUROSCREEN_ARTIFACTS_DIR",
        "ML_WEIGHTS_DIR",
        "VISION_MODELS_DIR",
        "ML_DATASETS_DIR",
        "PERSISTENT_DISK_DIR",
        "ARTIFACTS_GITHUB_REPO",
        "ARTIFACTS_RELEASE_TAG",
        "ARTIFACTS_GITHUB_TOKEN",
        "ARTIFACTS_EXPECTED_SHA256",
        "REQUIRE_MODEL_ARTIFACTS",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("APP_ENV", "development")

    rc = fetcher.main()
    out = capsys.readouterr()
    assert rc == 0
    payload = json.loads(out.out)
    assert payload["status"] == "local_ready"
    assert payload["verified_count"] == 15


def test_docker_and_env_template_contain_no_secrets_and_preserve_single_worker():
    dockerfile = (root_dir / "Dockerfile").read_text(encoding="utf-8")
    assert "fetch_model_artifacts.py" in dockerfile
    assert "ARTIFACTS_GITHUB_TOKEN" not in dockerfile
    assert "ARG ARTIFACTS_" not in dockerfile
    assert "--workers 1" in dockerfile

    env_tmpl = (root_dir / ".env.production.example").read_text(encoding="utf-8")
    for var in (
        "NEUROSCREEN_ARTIFACTS_DIR=",
        "REQUIRE_MODEL_ARTIFACTS=true",
        "ARTIFACTS_GITHUB_REPO=",
        "ARTIFACTS_RELEASE_TAG=",
        "ARTIFACTS_GITHUB_TOKEN=",
        "ARTIFACTS_EXPECTED_SHA256=",
    ):
        assert var in env_tmpl
    assert "github_pat_" not in env_tmpl
