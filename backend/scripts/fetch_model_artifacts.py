#!/usr/bin/env python3
"""
NeuroScreen AI — Secure Private Model Artifact Bootstrapper

Retrieves versioned ML weights and OpenCV/MediaPipe/YOLO vision models from a
private GitHub repository release at container startup without baking secrets
or private weights into Docker layers or the public repository.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent
ROOT_DIR = BACKEND_DIR.parent

for _p in (str(BACKEND_DIR), str(ROOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ml_engine.config import (  # noqa: E402
    DEFAULT_VISION_MODELS_DIR,
    DEFAULT_WEIGHTS_DIR,
    validate_required_artifacts,
)

GITHUB_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
ALLOWED_AUTH_HOSTS = {"api.github.com"}
CACHE_META_FILENAME = ".artifact_release_meta.json"


def _is_truthy(val: Optional[str]) -> bool:
    return (val or "").strip().lower() in {"1", "true", "yes", "on"}


def _sanitize_text(text: str, secret: Optional[str]) -> str:
    cleaned = text or ""
    if secret and len(secret) >= 4:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


class _SafeAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """
    HTTPS-only redirect handler that strips Authorization headers when
    GitHub redirects asset downloads to CDN / object-storage hosts.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlparse(newurl)
        if parsed.scheme.lower() != "https":
            raise urllib.error.URLError(f"Refusing non-HTTPS redirect to scheme '{parsed.scheme}'")
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and (parsed.hostname or "").lower() not in ALLOWED_AUTH_HOSTS:
            new_req.remove_header("Authorization")
            for k in list(new_req.unredirected_hdrs.keys()):
                if k.lower() == "authorization":
                    del new_req.unredirected_hdrs[k]
        return new_req


def _build_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(_SafeAuthRedirectHandler())


def _resolve_target_dirs() -> Tuple[Optional[Path], Path, Path, Path]:
    """
    Resolve runtime artifact target root and effective weights/vision/datasets paths.
    Priority:
      1. Explicit NEUROSCREEN_ARTIFACTS_DIR
      2. Render Persistent Disk cache /var/data/model_artifacts (when PERSISTENT_DISK_DIR=/var/data or /var/data exists in production)
      3. Local repo ml_engine paths
    """
    env_artifacts = (os.environ.get("NEUROSCREEN_ARTIFACTS_DIR") or "").strip()
    env_weights = (os.environ.get("ML_WEIGHTS_DIR") or "").strip()
    env_vision = (os.environ.get("VISION_MODELS_DIR") or "").strip()
    env_datasets = (os.environ.get("ML_DATASETS_DIR") or "").strip()

    artifacts_root: Optional[Path] = None
    if env_artifacts:
        artifacts_root = Path(env_artifacts).expanduser().resolve()
    else:
        persistent_dir = (os.environ.get("PERSISTENT_DISK_DIR") or "").strip()
        app_env = (os.environ.get("APP_ENV") or "").strip().lower()
        if persistent_dir and Path(persistent_dir).exists():
            artifacts_root = (Path(persistent_dir).expanduser() / "model_artifacts").resolve()
        elif app_env == "production" and Path("/var/data").exists():
            artifacts_root = Path("/var/data/model_artifacts").resolve()

    if env_weights:
        weights_dir = Path(env_weights).expanduser().resolve()
    elif artifacts_root is not None:
        weights_dir = (artifacts_root / "weights").resolve()
    else:
        weights_dir = DEFAULT_WEIGHTS_DIR

    if env_vision:
        vision_dir = Path(env_vision).expanduser().resolve()
    elif artifacts_root is not None:
        vision_dir = (artifacts_root / "vision" / "models").resolve()
    else:
        vision_dir = DEFAULT_VISION_MODELS_DIR

    if env_datasets:
        datasets_dir = Path(env_datasets).expanduser().resolve()
    elif artifacts_root is not None:
        datasets_dir = (artifacts_root / "datasets").resolve()
    else:
        datasets_dir = (ROOT_DIR / "ml_engine" / "datasets").resolve()

    return artifacts_root, weights_dir, vision_dir, datasets_dir


def validate_archive_members(archive_path: Path, dest_dir: Path) -> Optional[str]:
    """
    Validate all tar archive members before extraction:
    - Rejects symlinks, hardlinks, FIFOs, and special device files
    - Rejects absolute paths, Windows drive prefixes, backslashes, and '..' traversal
    - Optionally detects a single top-level wrapper folder (e.g. 'artifacts/')
      when 'weights/' or 'vision/' reside inside that wrapper.
    Returns optional single top-level prefix to strip, or None.
    """
    dest_resolved = dest_dir.resolve()
    top_levels = set()

    with tarfile.open(archive_path, mode="r:gz") as tf:
        members = tf.getmembers()
        if not members:
            raise ValueError("Artifact archive is empty.")

        for m in members:
            raw_name = m.name
            if not raw_name or "\x00" in raw_name or "\\" in raw_name:
                raise ValueError(f"Unsafe archive entry name: {raw_name!r}")
            if raw_name.startswith("/") or re.match(r"^[A-Za-z]:", raw_name):
                raise ValueError(f"Absolute archive entry rejected: {raw_name!r}")
            if m.issym() or m.islnk():
                raise ValueError(f"Unsafe archive link rejected: {raw_name!r}")
            if not (m.isreg() or m.isdir()):
                raise ValueError(f"Unsupported non-regular archive entry rejected: {raw_name!r}")

            posix = PurePosixPath(raw_name)
            parts = [p for p in posix.parts if p not in ("", ".")]
            if not parts:
                continue
            if any(p == ".." for p in parts):
                raise ValueError(f"Path traversal segment rejected in archive entry: {raw_name!r}")

            resolved_target = (dest_resolved / Path(*parts)).resolve()
            if not resolved_target.is_relative_to(dest_resolved):
                raise ValueError(f"Archive path escapes extraction root: {raw_name!r}")

            top_levels.add(parts[0])

    # Strip a single outer directory wrapper if archive was packed as e.g. neuroscreen-artifacts/weights/...
    if len(top_levels) == 1:
        only_top = next(iter(top_levels))
        if only_top not in {"weights", "vision", "datasets"}:
            return only_top
    return None


def safe_extract_archive(archive_path: Path, staging_dir: Path) -> None:
    """Validate and safely extract archive contents into staging_dir."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    strip_prefix = validate_archive_members(archive_path, staging_dir)
    staging_resolved = staging_dir.resolve()

    with tarfile.open(archive_path, mode="r:gz") as tf:
        for m in tf.getmembers():
            posix = PurePosixPath(m.name)
            parts = [p for p in posix.parts if p not in ("", ".")]
            if not parts:
                continue
            if strip_prefix and parts[0] == strip_prefix:
                parts = parts[1:]
                if not parts:
                    continue
            # Also support flat archives containing vision_models/... -> vision/models/...
            if parts[0] == "vision_models":
                parts = ["vision", "models", *parts[1:]]

            target_path = (staging_resolved / Path(*parts)).resolve()
            if not target_path.is_relative_to(staging_resolved):
                raise ValueError(f"Extraction target escaped staging directory: {m.name!r}")

            if m.isdir():
                target_path.mkdir(parents=True, exist_ok=True)
            elif m.isreg():
                target_path.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(m)
                if src is None:
                    raise ValueError(f"Unable to read regular file entry: {m.name!r}")
                with src, open(target_path, "wb") as out_f:
                    shutil.copyfileobj(src, out_f, length=1024 * 64)


def _compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(1024 * 64):
            h.update(chunk)
    return h.hexdigest().lower()


def _select_release_asset(release_payload: Dict[str, Any], preferred_name: str) -> Tuple[str, str]:
    assets: List[Dict[str, Any]] = release_payload.get("assets") or []
    if not assets:
        raise RuntimeError("No downloadable archive assets found on the specified GitHub release tag.")

    if preferred_name:
        for asset in assets:
            if asset.get("name") == preferred_name and asset.get("url"):
                return str(asset["url"]), str(asset["name"])
        raise RuntimeError(f"Requested release asset '{preferred_name}' not found in release.")

    for asset in assets:
        name = str(asset.get("name") or "")
        if (name.endswith(".tar.gz") or name.endswith(".tgz")) and asset.get("url"):
            return str(asset["url"]), name

    raise RuntimeError("Release does not contain a .tar.gz or .tgz model artifact archive.")


def _download_release_archive(
    repo: str,
    tag: str,
    token: str,
    expected_sha256: str,
    dest_file: Path,
    archive_name: str = "",
) -> str:
    if not GITHUB_REPO_RE.match(repo):
        raise ValueError("Invalid ARTIFACTS_GITHUB_REPO format. Expected 'owner/repository'.")
    if not tag:
        raise ValueError("ARTIFACTS_RELEASE_TAG is required for remote artifact download.")
    if not token:
        raise ValueError("ARTIFACTS_GITHUB_TOKEN is required to retrieve private model artifacts.")
    if not SHA256_RE.match(expected_sha256):
        raise ValueError("ARTIFACTS_EXPECTED_SHA256 must be a valid 64-character hex SHA-256 digest.")

    opener = _build_opener()
    release_api_url = f"https://api.github.com/repos/{repo}/releases/tags/{urllib.parse.quote(tag, safe='')}"
    meta_req = urllib.request.Request(
        release_api_url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "NeuroScreen-Artifact-Bootstrap/1.0",
        },
    )

    try:
        with opener.open(meta_req, timeout=30) as resp:
            if resp.status != 200:
                raise RuntimeError(f"GitHub release lookup failed with HTTP {resp.status}.")
            release_payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"GitHub release API error (HTTP {exc.code}).") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(_sanitize_text(f"Network error contacting GitHub API: {exc.reason}", token)) from None

    asset_url, resolved_name = _select_release_asset(release_payload, archive_name)
    parsed_asset = urllib.parse.urlparse(asset_url)
    if parsed_asset.scheme.lower() != "https":
        raise RuntimeError("Refusing non-HTTPS release asset download URL.")

    asset_req = urllib.request.Request(
        asset_url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/octet-stream",
            "User-Agent": "NeuroScreen-Artifact-Bootstrap/1.0",
        },
    )

    try:
        with opener.open(asset_req, timeout=180) as resp, open(dest_file, "wb") as out_f:
            if resp.status != 200:
                raise RuntimeError(f"Artifact download failed with HTTP {resp.status}.")
            shutil.copyfileobj(resp, out_f, length=1024 * 64)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Artifact asset download error (HTTP {exc.code}).") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(_sanitize_text(f"Network error downloading artifact archive: {exc.reason}", token)) from None

    actual_sha = _compute_sha256(dest_file)
    if not hmac.compare_digest(actual_sha, expected_sha256.lower()):
        try:
            dest_file.unlink()
        except OSError:
            pass
        raise RuntimeError(
            f"SHA-256 verification failed for '{resolved_name}': "
            f"expected {expected_sha256.lower()}, got {actual_sha}."
        )
    return resolved_name


def _swap_directory_atomic(src_dir: Path, dst_dir: Path) -> None:
    if not src_dir.exists():
        return
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    backup_dir = dst_dir.parent / f".backup_{dst_dir.name}_{os.getpid()}"
    if backup_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)

    had_existing = dst_dir.exists()
    try:
        if had_existing:
            os.replace(dst_dir, backup_dir)
        os.replace(src_dir, dst_dir)
    except Exception:
        if had_existing and backup_dir.exists() and not dst_dir.exists():
            os.replace(backup_dir, dst_dir)
        raise
    finally:
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def _is_cached_release_valid(
    cache_meta_path: Path,
    tag: str,
    expected_sha256: str,
    weights_dir: Path,
    vision_dir: Path,
) -> bool:
    if not cache_meta_path.is_file():
        return False
    try:
        meta = json.loads(cache_meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if meta.get("release_tag") != tag:
        return False
    if not hmac.compare_digest(str(meta.get("sha256") or "").lower(), expected_sha256.lower()):
        return False
    report = validate_required_artifacts(weights_dir=weights_dir, vision_models_dir=vision_dir)
    return bool(report["valid"])


def bootstrap_artifacts() -> Dict[str, Any]:
    artifacts_root, weights_dir, vision_dir, datasets_dir = _resolve_target_dirs()

    repo = (os.environ.get("ARTIFACTS_GITHUB_REPO") or "").strip()
    tag = (os.environ.get("ARTIFACTS_RELEASE_TAG") or "").strip()
    token = (os.environ.get("ARTIFACTS_GITHUB_TOKEN") or "").strip()
    expected_sha = (os.environ.get("ARTIFACTS_EXPECTED_SHA256") or "").strip()
    archive_name = (os.environ.get("ARTIFACTS_ARCHIVE_NAME") or "").strip()
    force_refresh = _is_truthy(os.environ.get("FORCE_ARTIFACT_REFRESH"))
    require_artifacts = _is_truthy(os.environ.get("REQUIRE_MODEL_ARTIFACTS"))
    app_env = (os.environ.get("APP_ENV") or "").strip().lower()

    meta_root = artifacts_root if artifacts_root is not None else weights_dir.parent
    cache_meta_path = meta_root / CACHE_META_FILENAME

    remote_configured = bool(repo or tag or token or expected_sha)

    # Local dev / fallback mode without remote GitHub credentials
    if not remote_configured:
        report = validate_required_artifacts(weights_dir=weights_dir, vision_models_dir=vision_dir)
        if report["valid"]:
            return {"status": "local_ready", "source": "local_disk", **report}
        if require_artifacts or app_env == "production":
            problems = report["missing"] + report["invalid"]
            raise RuntimeError(
                "Required model artifacts are missing or invalid and no private artifact source is configured: "
                + "; ".join(problems)
            )
        return {"status": "local_partial_fallback", "source": "local_disk", **report}

    # Remote config partially provided -> fail cleanly without exposing secrets
    if not (repo and tag and expected_sha):
        raise ValueError(
            "Incomplete private artifact configuration. Set ARTIFACTS_GITHUB_REPO, "
            "ARTIFACTS_RELEASE_TAG, ARTIFACTS_GITHUB_TOKEN, and ARTIFACTS_EXPECTED_SHA256."
        )

    if not force_refresh and _is_cached_release_valid(cache_meta_path, tag, expected_sha, weights_dir, vision_dir):
        report = validate_required_artifacts(weights_dir=weights_dir, vision_models_dir=vision_dir)
        return {"status": "cache_hit", "source": "persistent_cache", "release_tag": tag, **report}

    if not token:
        raise ValueError("ARTIFACTS_GITHUB_TOKEN is missing; cannot download artifacts from private repository.")

    meta_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ns_artifacts_", dir=str(meta_root)) as tmp_str:
        tmp_dir = Path(tmp_str)
        archive_file = tmp_dir / "artifacts.tar.gz"
        staging_dir = tmp_dir / "staging"

        resolved_name = _download_release_archive(
            repo=repo,
            tag=tag,
            token=token,
            expected_sha256=expected_sha,
            dest_file=archive_file,
            archive_name=archive_name,
        )
        safe_extract_archive(archive_file, staging_dir)

        staged_weights = staging_dir / "weights"
        staged_vision = staging_dir / "vision" / "models"
        staged_datasets = staging_dir / "datasets"

        report = validate_required_artifacts(weights_dir=staged_weights, vision_models_dir=staged_vision)
        if not report["valid"]:
            problems = report["missing"] + report["invalid"]
            raise RuntimeError(
                f"Downloaded archive '{resolved_name}' failed required artifact validation: "
                + "; ".join(problems)
            )

        _swap_directory_atomic(staged_weights, weights_dir)
        _swap_directory_atomic(staged_vision, vision_dir)
        if staged_datasets.exists():
            _swap_directory_atomic(staged_datasets, datasets_dir)

        cache_meta_path.write_text(
            json.dumps(
                {
                    "release_tag": tag,
                    "archive_name": resolved_name,
                    "sha256": expected_sha.lower(),
                    "weights_dir": str(weights_dir),
                    "vision_models_dir": str(vision_dir),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    final_report = validate_required_artifacts(weights_dir=weights_dir, vision_models_dir=vision_dir)
    if require_artifacts and not final_report["valid"]:
        problems = final_report["missing"] + final_report["invalid"]
        raise RuntimeError("Artifact validation failed after extraction: " + "; ".join(problems))

    return {"status": "downloaded", "source": "private_github_release", "release_tag": tag, **final_report}


def main() -> int:
    token = os.environ.get("ARTIFACTS_GITHUB_TOKEN")
    try:
        result = bootstrap_artifacts()
        print(
            json.dumps(
                {
                    "status": result.get("status"),
                    "source": result.get("source"),
                    "verified_count": result.get("verified_count"),
                    "checked_count": result.get("checked_count"),
                    "weights_dir": result.get("weights_dir"),
                    "vision_models_dir": result.get("vision_models_dir"),
                    "missing_count": len(result.get("missing") or []),
                    "invalid_count": len(result.get("invalid") or []),
                }
            )
        )
        return 0
    except Exception as exc:
        safe_msg = _sanitize_text(str(exc), token)
        print(f"[fetch_model_artifacts] ERROR: {safe_msg}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
