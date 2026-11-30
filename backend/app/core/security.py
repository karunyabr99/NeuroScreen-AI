import hashlib
import os
import random
import re
import string
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Dict, Any
import bcrypt
import jwt
from fastapi import HTTPException, status

from app.core.config import settings

_SAFE_FILENAME_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]+")

def get_password_hash(password: str) -> str:
    """Secure bcrypt password hashing with salt."""
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(password.encode('utf-8'), salt).decode('utf-8')

def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify plain password against hashed password."""
    try:
        return bcrypt.checkpw(plain_password.encode('utf-8'), hashed_password.encode('utf-8'))
    except Exception:
        return False

def create_access_token(data: Dict[str, Any], expires_delta: Optional[timedelta] = None) -> str:
    """Create signed JWT access token."""
    to_encode = data.copy()
    expire = datetime.utcnow() + (expires_delta or timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES))
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)

def decode_access_token(token: str) -> Optional[Dict[str, Any]]:
    """Verify and decode signed JWT token. Returns payload dict or None."""
    try:
        return jwt.decode(token, settings.JWT_SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])
    except (jwt.PyJWTError, Exception):
        return None

def generate_anonymized_id(prefix: str = "NS") -> str:
    """Generate research identifier using De-identified Research Identifier Scheme (e.g. NS-2026-A8F2)."""
    current_year = datetime.utcnow().year
    random_token = ''.join(random.choices(string.ascii_uppercase + string.digits, k=4))
    return f"{prefix}-{current_year}-{random_token}"

def calculate_payload_hash(payload_str: str) -> str:
    """Generate SHA-256 hash for screening audit trail verification."""
    return hashlib.sha256(payload_str.encode('utf-8')).hexdigest()


def ensure_restricted_dir(path: Path) -> Path:
    """Create a directory with 0700 permissions if absent, without altering existing directories."""
    existed = path.exists()
    path.mkdir(parents=True, exist_ok=True)
    if not existed:
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass
    return path


def set_restricted_file_mode(path: Path) -> None:
    """Apply restrictive 0600 permissions to a newly created sensitive file where supported."""
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def validate_no_crlf(value: Optional[str], field_name: str = "value") -> Optional[str]:
    """Reject CR, LF, or NUL control characters to prevent HTTP header injection."""
    if value is None:
        return None
    if any(ch in value for ch in ("\r", "\n", "\x00")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid control characters detected in {field_name}.",
        )
    return value


def sanitize_content_disposition_filename(filename: Optional[str], fallback: str = "download.bin") -> str:
    """Validate against CR/LF/NUL injection and return a strictly safe Content-Disposition basename."""
    raw = str(filename or "").strip()
    validate_no_crlf(raw, field_name="filename")
    base = Path(raw).name
    cleaned = _SAFE_FILENAME_CHARS_RE.sub("_", base).strip("._")
    if not cleaned:
        return fallback
    return cleaned[:180]


def build_content_disposition(disposition: str, filename: Optional[str], fallback: str = "download.bin") -> str:
    """Build a quoted, injection-safe Content-Disposition header value."""
    mode = disposition.strip().lower()
    if mode not in {"attachment", "inline"}:
        raise ValueError(f"Unsupported Content-Disposition mode: {disposition}")
    safe_name = sanitize_content_disposition_filename(filename, fallback=fallback)
    return f'{mode}; filename="{safe_name}"'
