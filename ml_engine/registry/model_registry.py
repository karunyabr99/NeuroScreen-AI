from typing import Dict, List, Any, Optional
from pathlib import Path
from ml_engine.interfaces.base_model import BaseMultimodalModel
from ml_engine.models.stacking_ensemble import StackingEnsembleScreeningModel
from ml_engine.models.toddler_questionnaire_model import ToddlerQuestionnaireModel
from ml_engine.models.random_forest_model import RandomForestScreeningModel
from ml_engine.models.xgboost_model import XGBoostScreeningModel
from ml_engine.models.catboost_model import CatBoostScreeningModel
from ml_engine.config import (
    TOTAL_FEATURE_DIM,
    get_weights_dir,
    get_research_weights_dir,
)

class ModelRegistry:
    """
    Central registry for multimodal ASD screening algorithms.
    Provides decoupled discovery, status inspection, and dynamic instantiation.
    """

    _models: Dict[str, BaseMultimodalModel] = {}
    SYNTHETIC_EXPERIMENTAL_MODELS = {
        "stacking_ensemble",
        "random_forest_multimodal",
        "rf_multimodal",
        "xgboost",
        "catboost_multimodal",
        "pytorch_fusion",
    }

    @classmethod
    def is_synthetic_model(cls, name: str) -> bool:
        """Identify models backed only by synthetic benchmark weights or unmounted multimodal placeholders."""
        clean = (name or "").strip().lower()
        return clean in cls.SYNTHETIC_EXPERIMENTAL_MODELS

    _initialized_weights_dir: Optional[Path] = None

    @classmethod
    def reset(cls) -> None:
        cls._models = {}
        cls._initialized_weights_dir = None

    @classmethod
    def initialize(cls) -> None:
        """Instantiate available model interfaces using the active configured weights directory."""
        active_weights_dir = get_weights_dir()
        if cls._models and cls._initialized_weights_dir == active_weights_dir:
            return
        cls._models = {}
        cls._models["toddler_qchat"] = ToddlerQuestionnaireModel()
        cls._models["stacking_ensemble"] = StackingEnsembleScreeningModel()
        cls._models["random_forest"] = RandomForestScreeningModel()
        cls._models["xgboost"] = XGBoostScreeningModel()
        cls._models["catboost"] = CatBoostScreeningModel()
        try:
            from ml_engine.models.pytorch_fusion_net import PyTorchFusionScreeningModel
            cls._models["pytorch_fusion"] = PyTorchFusionScreeningModel()
        except ImportError:
            pass
        cls._initialized_weights_dir = active_weights_dir

    @classmethod
    def get_model(cls, name: str = "stacking_ensemble") -> BaseMultimodalModel:
        cls.initialize()
        clean_name = name.lower().strip()
        if clean_name not in cls._models:
            clean_name = "stacking_ensemble"
        return cls._models[clean_name]

    @classmethod
    def list_models(cls) -> List[Dict[str, Any]]:
        cls.initialize()
        results = []
        for key, model in cls._models.items():
            results.append(cls.get_model_status(key))
        return results

    @classmethod
    def get_model_status(cls, name: str) -> Dict[str, Any]:
        cls.initialize()
        clean_name = (name or "stacking_ensemble").strip().lower()
        if clean_name == "lasso_logistic":
            research_dir = get_research_weights_dir()
            weights_file = research_dir / "lasso_logistic_research.joblib"
            prep_file = research_dir / "lasso_logistic_preprocessor.joblib"
            checkpoint_found = weights_file.is_file() and prep_file.is_file()
            return {
                "model_name": "LASSO Logistic Regression (L1 Sparse)",
                "model_key": "lasso_logistic",
                "model_family": "L1 Regularized Logistic Regression (Research ML)",
                "is_trained": checkpoint_found,
                "is_calibrated": checkpoint_found,
                "checkpoint_found": checkpoint_found,
                "weights_path": str(weights_file) if checkpoint_found else None,
                "input_feature_dim": TOTAL_FEATURE_DIM,
                "architecture_description": "L1 regularized logistic regression with automatic sparse feature selection on toddler Q-CHAT-10 screening traits.",
                "supported_explainers": ["SHAP", "LIME"],
                "status_message": (
                    "Calibrated & Verified Checkpoint Loaded"
                    if checkpoint_found
                    else "Modular Integration Ready: Checkpoint unmounted. Running in uncalibrated research mode."
                ),
            }

        model = cls.get_model(clean_name)
        weights_path = str(getattr(model, "weights_path", ""))
        checkpoint_found = hasattr(model, "weights_path") and model.weights_path.exists()

        family_map = {
            "toddler_qchat": "Toddler Q-CHAT Stacking Ensemble (12-36 Months)",
            "stacking_ensemble": "Stacking Meta-Classifier (RF + SVM + GB -> LR)",
            "random_forest": "Scikit-Learn Ensemble",
            "xgboost": "Gradient Boosted Trees (XGBoost)",
            "catboost": "Categorical & Gradient Boosted Trees (CatBoost)",
            "pytorch_fusion": "Deep Multimodal Cross-Modal Fusion (PyTorch)"
        }

        desc_map = {
            "toddler_qchat": "Calibrated stacking ensemble specifically trained on Q-CHAT-10 toddler dataset (12-36 months) with external Polish clinical cohort validation.",
            "stacking_ensemble": "Two-tier stacking ensemble combining Random Forest, Support Vector Machine, and Gradient Boosting with Logistic Regression meta-classifier.",
            "random_forest": "Standardized bagging ensemble of orthogonal decision trees aggregating multimodal indicators.",
            "xgboost": "Second-order gradient boosted tree ensemble with regularized loss optimization.",
            "catboost": "Symmetric decision tree booster with robust handling of tabular feature interactions.",
            "pytorch_fusion": "PyTorch deep late-fusion neural network with modality sub-branches and cross-modal attention head."
        }

        status_msg = (
            "Calibrated & Verified Checkpoint Loaded" if model.is_calibrated
            else "Modular Integration Ready: Checkpoint unmounted. Running in uncalibrated research mode."
        )

        return {
            "model_name": model.name,
            "model_key": clean_name,
            "model_family": family_map.get(clean_name, "ML Screener"),
            "is_trained": model.is_trained,
            "is_calibrated": model.is_calibrated,
            "checkpoint_found": checkpoint_found,
            "weights_path": weights_path if checkpoint_found else None,
            "input_feature_dim": TOTAL_FEATURE_DIM,
            "architecture_description": desc_map.get(clean_name, "Multimodal screening model"),
            "supported_explainers": ["SHAP", "LIME"],
            "status_message": status_msg
        }

    @classmethod
    def get_model_eligibility_audit(cls) -> List[Dict[str, Any]]:
        """
        Factual audit of all registered ML architectures, weights, training datasets,
        and Phase 5 eligibility for combined developmental screening support.
        Never claims independent clinical diagnostic validation or merges visual features.
        """
        cls.initialize()
        import json
        import joblib
        from ml_engine.prediction_service import ResearchPredictionService

        weights_dir = get_weights_dir()
        audit: List[Dict[str, Any]] = []

        # 1. Toddler Q-CHAT Stacking Ensemble
        toddler_model = cls.get_model("toddler_qchat")
        toddler_metrics_path = weights_dir / "toddler_training_metrics.json"
        toddler_ext_auc = None
        if toddler_metrics_path.exists():
            try:
                toddler_metrics = json.loads(toddler_metrics_path.read_text())
                toddler_ext_auc = (toddler_metrics.get("external_polish_validation") or {}).get("roc_auc")
            except Exception:
                toddler_ext_auc = None

        audit.append({
            "model_key": "toddler_qchat",
            "model_name": "Toddler Q-CHAT Stacking Ensemble (RF + SVM + GB -> LR)",
            "scope": "Questionnaire Screening Only (12–36 Months)",
            "is_trained": bool(toddler_model.is_trained),
            "is_calibrated": bool(toddler_model.is_calibrated),
            "checkpoint_found": bool(getattr(toddler_model, "weights_path", None) and toddler_model.weights_path.exists()),
            "training_dataset": "toddler_autism_dataset_july_2018.csv (1,054 rows)",
            "target_definition_warning": (
                "Target label 'Class/ASD Traits' in training data is deterministically derived from Q-CHAT-10 score >= 4 "
                "(Qchat-10-Score & Case_No dropped as leakage). Reconstructs questionnaire screening threshold rather than independent clinical ASD diagnosis."
            ),
            "external_validation": f"Polish Toddler Q-CHAT (252 participants, ROC-AUC {toddler_ext_auc})" if toddler_ext_auc else "Not loaded",
            "uses_visual_cv_features": False,
            "eligible_for_screening_support": bool(toddler_model.is_trained and toddler_model.is_calibrated),
            "eligibility_status": "ELIGIBLE_QUESTIONNAIRE_12_36M",
            "age_window_months": [12, 36],
        })

        # 2. Research ML Models (Paper 1 & Paper 2 adaptations)
        pred_svc = ResearchPredictionService.get_instance()
        rmeta = pred_svc.metadata or {}
        for rkey, rtitle, rdesc in [
            ("catboost", "CatBoost Research Screener (Paper 1 Methodology)", "CatBoost trained on toddler_autism_dataset_july_2018.csv (EHR birth/visit variables absent)."),
            ("random_forest", "Random Forest Research Screener (Paper 2 Methodology)", "Random Forest trained on toddler_autism_dataset_july_2018.csv (medical claims codes absent)."),
            ("lasso_logistic", "LASSO Logistic Research Screener (Paper 2 Methodology)", "L1-regularized Logistic Regression trained on toddler_autism_dataset_july_2018.csv (claims codes absent)."),
        ]:
            ready = pred_svc.is_model_ready(rkey)
            r_info = rmeta.get(rkey, {})
            audit.append({
                "model_key": rkey,
                "model_name": rtitle,
                "scope": "Secondary Questionnaire Screening Research (12–36 Months)",
                "is_trained": ready,
                "is_calibrated": ready,
                "checkpoint_found": ready,
                "training_dataset": f"{rmeta.get('dataset_name', 'toddler_autism_dataset_july_2018.csv')} ({rmeta.get('dataset_rows', 1054)} rows)",
                "target_definition_warning": (
                    "Target label 'Class/ASD Traits' is questionnaire-derived (sum(A1..A10) >= 4). "
                    "Experimental benchmark adaptation; does not provide independent medical diagnosis."
                ),
                "external_validation": f"Threshold: {r_info.get('youden_threshold', 0.5)}" if rkey == "catboost" else "Threshold: 0.5",
                "uses_visual_cv_features": False,
                "eligible_for_screening_support": ready,
                "eligibility_status": "ELIGIBLE_RESEARCH_QUESTIONNAIRE_12_36M" if ready else "INELIGIBLE_UNAVAILABLE",
                "age_window_months": [12, 36],
            })

        # 3. Synthetic Multimodal Models (INELIGIBLE)
        stack_meta_path = weights_dir / "stacking_metadata.joblib"
        syn_samples = 160
        if stack_meta_path.exists():
            try:
                smeta = joblib.load(str(stack_meta_path))
                syn_samples = smeta.get("trained_samples", 160)
            except Exception:
                pass
        for skey, sname in [
            ("stacking_ensemble", "Multimodal Stacking Ensemble (stacking_ensemble.joblib)"),
            ("random_forest_multimodal", "Multimodal Random Forest (rf_multimodal.joblib)"),
        ]:
            wpath = weights_dir / ("stacking_ensemble.joblib" if skey == "stacking_ensemble" else "rf_multimodal.joblib")
            audit.append({
                "model_key": skey,
                "model_name": sname,
                "scope": "Synthetic Benchmark Only — Excluded from Screening Support",
                "is_trained": wpath.exists(),
                "is_calibrated": False,
                "checkpoint_found": wpath.exists(),
                "training_dataset": f"Synthetic literature-parameterized dataset ({syn_samples} generated rows)",
                "target_definition_warning": "Trained exclusively on synthetically generated Gaussian benchmark data; NOT clinically valid for real participant decisions.",
                "external_validation": "None (synthetic benchmark only)",
                "uses_visual_cv_features": True,
                "eligible_for_screening_support": False,
                "eligibility_status": "INELIGIBLE_SYNTHETIC_EXPERIMENTAL",
                "age_window_months": None,
            })

        # 4. Unmounted Multimodal Interfaces
        for ukey, uname in [
            ("xgboost", "XGBoost Multimodal Screener"),
            ("catboost_multimodal", "CatBoost Multimodal Screener (catboost_multimodal.bin)"),
            ("pytorch_fusion", "PyTorch Deep Multimodal Fusion Network"),
        ]:
            audit.append({
                "model_key": ukey,
                "model_name": uname,
                "scope": "Unmounted Research Interface",
                "is_trained": False,
                "is_calibrated": False,
                "checkpoint_found": False,
                "training_dataset": "None (no trained weights checkpoint)",
                "target_definition_warning": "No trained checkpoint present.",
                "external_validation": "None",
                "uses_visual_cv_features": True,
                "eligible_for_screening_support": False,
                "eligibility_status": "INELIGIBLE_UNAVAILABLE",
                "age_window_months": None,
            })

        # 5. Joint CV + Questionnaire Combination Rule
        audit.append({
            "model_key": "joint_cv_questionnaire_fusion",
            "model_name": "Combined Computer Vision + Questionnaire Fusion",
            "scope": "Prohibited Without Validated Joint Clinical Dataset",
            "is_trained": False,
            "is_calibrated": False,
            "checkpoint_found": False,
            "training_dataset": "None — no independently validated paired CV + questionnaire cohort exists in repository",
            "target_definition_warning": "Visual CV features and Q-CHAT questionnaire scores MUST remain strictly separate and must not be merged into a combined autism probability.",
            "external_validation": "None",
            "uses_visual_cv_features": True,
            "eligible_for_screening_support": False,
            "eligibility_status": "INELIGIBLE_NO_VALIDATED_JOINT_DATASET",
            "age_window_months": None,
        })

        return audit
