# NeuroScreen AI 🧠
### Explainable, Multimodal Autism Spectrum Disorder (ASD) Screening-Support System

NeuroScreen AI is a full-stack clinical decision-support and screening-triaging platform developed according to the methodologies of **two research papers** and **two patent references**:
- **Research Paper 1**: Behavioral & psychometric feature modeling (digitized AQ-10, M-CHAT-R/F sub-item vectors, and response latencies).
- **Research Paper 2**: Vocal prosody profiling & acoustic biomarkers ($F_0$ pitch variability, jitter, shimmer, hesitation pause dynamics).
- **Patent Reference 1**: Dynamic visual gaze & oculomotor tracking (social region-of-interest dwell %, joint attention saccade latency, scanpath entropy).
- **Patent Reference 2**: Explainable multimodal fusion decision-support architecture (Scikit-Learn Random Forest, XGBoost, CatBoost, and PyTorch deep cross-modal fusion with **SHAP** and **LIME** local/global explanations).

> ⚠️ **Clinical & Ethical Safeguard**:
> NeuroScreen AI is strictly a **screening-support and triaging aid** and **not a diagnostic system**. It provides transparent, explainable feature-attribution vectors to assist specialists. Models are configured with modular interfaces and uncalibrated fallback states; **no fake clinical results or mock weights are fabricated**.

---

## 🏛️ System Architecture

```
neuroscreen-ai/
├── backend/                      # Python FastAPI application
│   ├── app/
│   │   ├── main.py               # FastAPI application & CORS configuration
│   │   ├── core/                 # App settings, SQLite SQLAlchemy engine, security
│   │   ├── models/               # SQLAlchemy ORM models (Patient, ScreeningSession, Features, Explanations, Audit)
│   │   ├── schemas/              # Pydantic v2 schemas for strict data contracts
│   │   ├── services/             # Screening, patient, and ML Bridge services
│   │   └── api/v1/endpoints/     # REST endpoints (health, patients, screenings, multimodal, explainability)
│   ├── tests/                    # Pytest test suite for API & ML verification
│   ├── requirements.txt          # Backend dependencies
│   ├── run.py                    # Local development runner
│   └── seed.py                   # Baseline research data seed script
│
├── ml_engine/                    # Machine Learning & Explainability subsystem
│   ├── config.py                 # 24 standardized multimodal biomarker definitions & normative baselines
│   ├── interfaces/               # BaseMultimodalModel, BaseFeaturePipeline, BaseExplainer
│   ├── pipelines/                # Behavioral, Visual Gaze, and Audio Prosody extraction pipelines
│   ├── models/                   # Random Forest, XGBoost, CatBoost, PyTorch Deep Fusion Network
│   ├── explainability/           # SHAP and LIME explanation engines
│   ├── registry/                 # Central ModelRegistry for dynamic discovery
│   ├── weights/                  # Directory for clinical model checkpoints (.joblib, .json, .bin, .pt)
│   ├── datasets/                 # Reference evaluation datasets
│   └── requirements.txt          # ML engine dependencies
│
└── frontend/                     # React + Vite + TypeScript application
    ├── src/
    │   ├── components/
    │   │   ├── ui/               # shadcn-styled buttons, cards, badges, progress bars, alerts
    │   │   ├── layout/           # Navbar, footer, status indicators
    │   │   ├── screening/        # Multimodal wizard, preset loader, behavioral/gaze/acoustic forms
    │   │   └── explainability/   # Interactive SHAP waterfall chart, LIME feature bar, modality breakdown
    │   ├── pages/                # Dashboard, ScreeningWizard, ResultsDetail, PatientsView, ResearchBasis
    │   ├── services/             # API client connecting to FastAPI backend
    │   ├── types/                # TypeScript interfaces
    │   └── lib/                  # Utility formatting functions
    ├── package.json
    ├── tailwind.config.js
    └── vite.config.ts
```

---

## 💻 macOS Local Execution Guide

Open two separate Terminal windows on your Mac.


### Terminal 1: Backend Service (FastAPI)

Open a Terminal window on macOS.

**1. Navigate to the backend directory**

```bash
cd "$HOME/Desktop/neuroscreen ai/backend"
```

**2. Activate the Python virtual environment**

```bash
source venv/bin/activate
```

**3. Start the backend in local development mode**

```bash
APP_ENV=development python run.py
```

Keep this Terminal window open while using the application.

- Backend API: http://127.0.0.1:8000
- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc

**Important:** `APP_ENV=development` is for local development only. Production deployment requires HTTPS, secure credentials and appropriately protected database and storage infrastructure.



### Terminal 2: Frontend Service (React + Vite + TypeScript)

Open a second Terminal window.

**1. Navigate to the frontend directory**

```bash
cd "$HOME/Desktop/neuroscreen ai/frontend"
```

**2. Install dependencies if this is a fresh setup**

```bash
npm install
```

**3. Start the frontend**

```bash
npm run dev -- --host 127.0.0.1 --port 5174 --strictPort
```

Keep this Terminal window open while using the application.

- Web Application: http://localhost:5174

**Important:** Start the backend before using the application. The frontend uses the Vite development proxy to communicate with FastAPI.


## 🔬 Integrating Trained ML Checkpoints in the Future

The ML engine is built with clean abstract interfaces (`BaseMultimodalModel`). To mount real trained checkpoints from future clinical trial datasets:

| Model Architecture | Expected Checkpoint File | Checkpoint Directory | Interface Class |
| :--- | :--- | :--- | :--- |
| **Random Forest** | `rf_multimodal.joblib` | `ml_engine/weights/` | `RandomForestScreeningModel` |
| **XGBoost** | `xgb_multimodal.json` | `ml_engine/weights/` | `XGBoostScreeningModel` |
| **CatBoost** | `catboost_multimodal.bin` | `ml_engine/weights/` | `CatBoostScreeningModel` |
| **PyTorch Fusion Net** | `pytorch_fusion.pt` | `ml_engine/weights/` | `PyTorchFusionScreeningModel` |

## 🔬 ML Model Architecture and Future Integration

### Current questionnaire screening model

NeuroScreen AI includes a Toddler Q-CHAT-10 stacking ensemble:

- Random Forest
- Support Vector Machine (SVM)
- Gradient Boosting
- Logistic Regression as the final stacking estimator

The model uses questionnaire-derived features for age-eligible children (12–36 months). Children under 12 months follow an observation-only workflow without an autism risk score.

### Future model integration

Additional models and multimodal research approaches may be integrated after implementation, appropriate training, independent validation and calibration.

Placing a checkpoint file in the weights directory does not automatically establish clinical validity or calibration. Each model must pass compatibility checks, evaluation and validation before being enabled for inference.

Questionnaire-based outputs and visual analysis outputs must remain separate unless a properly validated multimodal model is developed.


## 🧪 Verification & Testing

### Backend tests

Run these commands one by one in Terminal:

```bash
cd "$HOME/Desktop/neuroscreen ai/backend"
source venv/bin/activate
PYTHONPATH=. python -m pytest tests -q
```

### Frontend production build

Run these commands in a separate Terminal window:

```bash
cd "$HOME/Desktop/neuroscreen ai/frontend"
npm run build
```

Review the test output and build result before reporting successful verification. Passing software tests does not establish clinical validity or diagnostic accuracy.
