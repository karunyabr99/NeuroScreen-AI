# NeuroScreen AI 🧠
### Explainable, Multimodal Autism Spectrum Disorder (ASD) Screening-Support System

NeuroScreen AI is a full-stack research and developmental screening-support platform designed for children aged 0–36 months. It combines caregiver questionnaire workflows, video-based behavioural observation tools, visual analysis, machine learning and explainability features.

**Core capabilities:**
- Q-CHAT-10 questionnaire-based screening support for eligible children.
- Toddler Q-CHAT-10 stacking ensemble using Random Forest, SVM, Gradient Boosting and Logistic Regression.
- Video and live-camera behavioural observation tools.
- Visual gaze and movement analysis as separate observational outputs.
- Assessment reports and machine-learning research dashboards.
- Explainability features using SHAP and LIME where supported by the model.

**Clinical and ethical safeguards:** NeuroScreen AI is a screening-support and research prototype, not a diagnostic system. Children under 12 months receive an observation-only workflow without an autism risk score. Outputs must be interpreted by qualified professionals and do not replace clinical assessment. Visual observations must not be treated as an autism diagnosis or emotion detection.
---

## 🏛️ System Architecture

NeuroScreen AI follows a modular full-stack architecture consisting of a React frontend, FastAPI backend, machine-learning engine, database and visual observation modules.

```text
NeuroScreen-AI/
│
├── backend/
│   ├── app/
│   │   ├── api/                 # REST API endpoints
│   │   ├── core/                # Configuration, security and database setup
│   │   ├── models/              # Database models
│   │   ├── schemas/             # Request and response validation
│   │   ├── services/            # Application and screening services
│   │   └── main.py              # FastAPI application
│   ├── tests/                   # Backend and API tests
│   ├── requirements.txt         # Python dependencies
│   └── run.py                   # Backend startup
│
├── frontend/
│   ├── src/
│   │   ├── components/          # Reusable UI components
│   │   ├── pages/               # Application pages
│   │   ├── services/            # Backend API communication
│   │   ├── i18n/                # Multilingual support
│   │   └── types/               # TypeScript types
│   ├── public/                  # Static frontend assets
│   ├── package.json             # Frontend dependencies
│   └── vite.config.ts           # Vite configuration
│
├── ml_engine/
│   ├── datasets/                # Research and training datasets
│   ├── weights/                 # Local model artifacts
│   ├── vision/
│   │   ├── models/              # Vision model files
│   │   └── analyzers/           # Visual observation analysis
│   ├── registry/                # Model registration and loading
│   ├── explainability/          # SHAP and LIME functionality
│   └── config.py                # ML configuration
│
├── .env.production.example      # Example production configuration
├── .gitignore                   # Git exclusion rules
├── Dockerfile                   # Container build configuration
├── README.md                    # Project documentation
└── PRIVATE_MODEL_ARTIFACTS_DEPLOYMENT.md
```

### Main application workflow

1. **Frontend:** Caregivers or authorized users interact with the assessment website.
2. **Backend:** FastAPI processes requests, manages records and coordinates assessment workflows.
3. **Questionnaire ML:** The Q-CHAT-10 stacking ensemble provides age-eligible questionnaire-based screening support.
4. **Visual analysis:** Video and camera modules process observable behavioural and movement information separately.
5. **Explainability:** SHAP and LIME provide model explanations where supported.
6. **Reports:** Assessment information is presented through reports and research dashboards.

**Important:** Model datasets, private weights, database files and sensitive participant media are not included in the public source-code repository.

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

Review the test output and build result before reporting successful verification.

Passing software tests demonstrates technical functionality; it does not establish clinical validity or diagnostic accuracy.
