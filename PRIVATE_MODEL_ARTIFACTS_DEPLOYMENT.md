# NeuroScreen AI — Private Model Artifact Deployment Guide

This guide describes how to store NeuroScreen AI's trained ML weights and computer-vision models in a **separate private GitHub repository** and securely retrieve them at **Render container runtime** without exposing tokens or weights in the public repository or Docker image layers.

---

## 1. Required Runtime Artifacts (15 Files Total)

The application bootstrapper (`backend/scripts/fetch_model_artifacts.py`) and startup validator (`REQUIRE_MODEL_ARTIFACTS=true`) require the following exact archive layout:

```text
artifacts/
├── weights/
│   ├── toddler_questionnaire_model.joblib
│   ├── toddler_preprocessor.joblib
│   ├── toddler_model_metadata.json
│   ├── toddler_training_metrics.json
│   └── research_ml/
│       ├── catboost_research.joblib
│       ├── catboost_preprocessor.joblib
│       ├── random_forest_research.joblib
│       ├── random_forest_preprocessor.joblib
│       ├── lasso_logistic_research.joblib
│       ├── lasso_logistic_preprocessor.joblib
│       └── research_ml_metadata.json
└── vision/
    └── models/
        ├── yolo11n.pt
        ├── pose_landmarker_lite.task
        ├── hand_landmarker.task
        └── face_landmarker.task
```

*(Optional)* You may also include `weights/stacking_*.joblib`, `weights/rf_multimodal.joblib` (synthetic-only demo/simulation), or `datasets/toddler_autism_dataset_july_2018.csv` (Research ML Dataset preview tab) if needed.

---

## 2. Create and Package the Private Artifact Repository

1. On GitHub, create a **Private** repository (e.g., `<your-org>/neuroscreen-model-artifacts`). Keep its visibility strictly **Private**.
2. On your local machine (from inside the NeuroScreen AI workspace root), package a clean tarball containing only the runtime artifacts (no `.git`, `.env`, `.db`, or `.bak` files):

   ```bash
   mkdir -p /tmp/ns-package
   cp -R ml_engine/weights /tmp/ns-package/weights
   mkdir -p /tmp/ns-package/vision
   cp -R ml_engine/vision/models /tmp/ns-package/vision/models

   # Optional: remove synthetic-only weights if not needed in production
   # rm -f /tmp/ns-package/weights/stacking_* /tmp/ns-package/weights/rf_multimodal.joblib

   tar -czf /tmp/neuroscreen-artifacts-v1.0.0.tar.gz -C /tmp/ns-package weights vision
   shasum -a 256 /tmp/neuroscreen-artifacts-v1.0.0.tar.gz
   ```

3. Record the exact 64-character SHA-256 hex digest printed by `shasum -a 256`.
4. In the **private** repository (`<your-org>/neuroscreen-model-artifacts`), open **Releases -> Draft a new release**:
   - Tag: `v1.0.0`
   - Title: `Model Artifacts v1.0.0`
   - Attach `/tmp/neuroscreen-artifacts-v1.0.0.tar.gz` as a Release Asset.
   - Publish the release.

---

## 3. Create a Fine-Grained Read-Only GitHub Token

1. Go to GitHub **Settings -> Developer settings -> Personal access tokens -> Fine-grained tokens -> Generate new token**.
2. Set:
   - **Token name**: `neuroscreen-render-artifacts-readonly`
   - **Expiration**: e.g., 90 days (rotate before expiry)
   - **Repository access**: **Only select repositories** -> select **only** `<your-org>/neuroscreen-model-artifacts`
   - **Permissions -> Repository permissions**:
     - **Contents**: **Read-only**
     - **Metadata**: **Read-only** (mandatory)
     - Leave all other permissions as **No access**.
3. Copy the generated token (`github_pat_...`). Never commit it to Git or paste it into Dockerfiles or `.env*` files checked into version control.

---

## 4. Configure Render Persistent Disk & Secret Environment Variables

1. In the **Render Dashboard** for your NeuroScreen AI Docker Web Service:
   - Attach a **Render Persistent Disk** mounted at `/var/data` (recommended 2–5 GB depending on media retention).
   - Confirm `--workers 1` is preserved (already configured in `Dockerfile`).
2. Add the following **Environment Variables** in Render (mark secrets appropriately):

   | Variable | Value / Guidance |
   |---|---|
   | `APP_ENV` | `production` |
   | `JWT_SECRET_KEY` | Output of `openssl rand -hex 32` |
   | `BACKEND_CORS_ORIGINS` | `["https://your-vercel-app.vercel.app"]` |
   | `PERSISTENT_DISK_DIR` | `/var/data` |
   | `PRODUCTION_ENCRYPTED_STORAGE_VERIFIED` | `true` (after verifying Render encrypted volume/backups + HTTPS) |
   | `NEUROSCREEN_ARTIFACTS_DIR` | `/var/data/model_artifacts` |
   | `REQUIRE_MODEL_ARTIFACTS` | `true` |
   | `ARTIFACTS_GITHUB_REPO` | `<your-org>/neuroscreen-model-artifacts` |
   | `ARTIFACTS_RELEASE_TAG` | `v1.0.0` |
   | `ARTIFACTS_GITHUB_TOKEN` | Your fine-grained read-only PAT (mark **Secret**) |
   | `ARTIFACTS_EXPECTED_SHA256` | Exact 64-char SHA-256 hex digest of `neuroscreen-artifacts-v1.0.0.tar.gz` |

3. **How Startup & Caching Work**:
   - On first boot, `backend/scripts/fetch_model_artifacts.py` authenticates cleanly against GitHub Releases API over HTTPS, strips the `Authorization` header on CDN redirects, verifies the archive's SHA-256 checksum, validates every tar member against traversal/symlink escapes, extracts atomically to `/var/data/model_artifacts/`, and validates all 15 required files before starting Uvicorn.
   - On subsequent restarts or code redeploys, if `/var/data/model_artifacts/.artifact_release_meta.json` matches `ARTIFACTS_RELEASE_TAG` and `ARTIFACTS_EXPECTED_SHA256` and all 15 files pass integrity checks, startup reuses the persistent disk cache immediately without downloading again.
   - To upgrade models later, publish a new tag (`v1.0.1`) in the private repository and update `ARTIFACTS_RELEASE_TAG` + `ARTIFACTS_EXPECTED_SHA256` in Render.

---

## 5. Local Development Fallback

During local development (`APP_ENV=development` or `test`), you do **not** need GitHub credentials or `ARTIFACTS_*` variables:
- `NEUROSCREEN_ARTIFACTS_DIR`, `ML_WEIGHTS_DIR`, `VISION_MODELS_DIR`, and `ML_DATASETS_DIR` default automatically to `ml_engine/weights`, `ml_engine/vision/models`, and `ml_engine/datasets`.
- Running `python backend/scripts/fetch_model_artifacts.py` locally with no `ARTIFACTS_*` variables verifies local disk artifacts and exits cleanly without contacting GitHub.
