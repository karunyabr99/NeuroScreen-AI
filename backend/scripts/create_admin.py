from getpass import getpass

from app.core.config import settings
from app.core.database import SessionLocal
from app.core.security import get_password_hash
from app.models.user import User


def main():
    if settings.APP_ENV.strip().lower() != "production":
        raise SystemExit("ERROR: Set APP_ENV=production before running this script.")

    db = SessionLocal()
    try:
        existing_admin = db.query(User).filter(
            User.role == "Administrator"
        ).first()

        if existing_admin:
            raise SystemExit("An Administrator already exists. No account created.")

        email = input("Administrator email: ").strip().lower()
        full_name = input("Administrator full name: ").strip()
        password = getpass("New password (minimum 12 characters): ")
        confirm = getpass("Confirm password: ")

        if not email or "@" not in email or not full_name:
            raise SystemExit("ERROR: Enter a valid email and full name.")

        if len(password) < 12:
            raise SystemExit("ERROR: Password must contain at least 12 characters.")

        if password != confirm:
            raise SystemExit("ERROR: Passwords do not match.")

        if db.query(User).filter(User.email == email).first():
            raise SystemExit("ERROR: This email is already registered.")

        admin = User(
            email=email,
            full_name=full_name,
            hashed_password=get_password_hash(password),
            role="Administrator",
            is_active=True,
        )
        db.add(admin)
        db.commit()

        print(f"Administrator account created for {email}.")

    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    main()
