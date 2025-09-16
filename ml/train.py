"""
Wine Quality Model Training Pipeline

This module handles the training of multiple machine learning models for wine quality prediction,
including hyperparameter tuning, cross-validation, and MLflow experiment tracking.
"""

import logging
import pandas as pd
import numpy as np
import yaml
import joblib
from pathlib import Path
from typing import Dict, Any, Tuple
import mlflow
import mlflow.sklearn
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
import warnings

warnings.filterwarnings("ignore")


def setup_logging() -> None:
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


def load_config(config_path: str = "ml/config.yaml") -> dict:
    """Load configuration from YAML file."""
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_file, "r") as f:
        config = yaml.safe_load(f)

    return config


def load_processed_data(
    config: dict,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load processed training and test data."""
    logger = logging.getLogger(__name__)

    # Load training data
    train_file = config["data"]["train_file"]
    if not Path(train_file).exists():
        raise FileNotFoundError(f"Training data not found: {train_file}")

    train_data = pd.read_parquet(train_file)

    # Load test data
    test_file = config["data"]["test_file"]
    if not Path(test_file).exists():
        raise FileNotFoundError(f"Test data not found: {test_file}")

    test_data = pd.read_parquet(test_file)

    # Separate features and target
    target_col = config["data"]["target_column"]

    X_train = train_data.drop(columns=[target_col])
    y_train = train_data[target_col]
    X_test = test_data.drop(columns=[target_col])
    y_test = test_data[target_col]

    logger.info(f"Loaded training data: {X_train.shape}")
    logger.info(f"Loaded test data: {X_test.shape}")

    return X_train, X_test, y_train, y_test


def setup_mlflow(config: dict) -> None:
    """Setup MLflow experiment tracking."""
    logger = logging.getLogger(__name__)

    # Set MLflow tracking URI
    mlflow_uri = config.get("infrastructure", {}).get("mlflow", {}).get("tracking_uri")
    if mlflow_uri:
        mlflow.set_tracking_uri(mlflow_uri)

    # Set or create experiment
    experiment_name = config["training"]["experiment_name"]

    try:
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            experiment_id = mlflow.create_experiment(experiment_name)
            logger.info(
                f"Created MLflow experiment: {experiment_name} (ID: {experiment_id})"
            )
        else:
            experiment_id = experiment.experiment_id
            logger.info(
                f"Using existing MLflow experiment: {experiment_name} (ID: {experiment_id})"
            )

        mlflow.set_experiment(experiment_name)

    except Exception as e:
        logger.warning(f"Could not set up MLflow experiment: {e}")


def create_models(config: dict) -> Dict[str, Any]:
    """Create machine learning models based on configuration."""
    logger = logging.getLogger(__name__)

    models = {}
    enabled_models = config["models"]["enabled_models"]

    for model_name in enabled_models:
        if model_name == "logistic_regression":
            model_config = config["models"]["logistic_regression"]
            models[model_name] = LogisticRegression(**model_config)

        elif model_name == "random_forest":
            model_config = config["models"]["random_forest"]
            models[model_name] = RandomForestClassifier(**model_config)

        elif model_name == "gradient_boosting":
            model_config = config["models"]["gradient_boosting"]
            models[model_name] = GradientBoostingClassifier(**model_config)

        elif model_name == "extra_trees":
            model_config = config["models"]["extra_trees"]
            models[model_name] = ExtraTreesClassifier(**model_config)

        elif model_name == "support_vector":
            model_config = config["models"]["support_vector"]
            models[model_name] = SVC(**model_config, probability=True)

        else:
            logger.warning(f"Unknown model type: {model_name}")

    logger.info(f"Created {len(models)} models: {list(models.keys())}")
    return models


def evaluate_model(
    model: Any, X_test: pd.DataFrame, y_test: pd.Series
) -> Dict[str, float]:
    """Evaluate model performance on test data."""
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)

    # Calculate metrics
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(
            y_test, y_pred, average="macro", zero_division=0
        ),
        "precision_weighted": precision_score(
            y_test, y_pred, average="weighted", zero_division=0
        ),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_weighted": recall_score(
            y_test, y_pred, average="weighted", zero_division=0
        ),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }

    # Calculate ROC AUC for multiclass
    try:
        metrics["roc_auc_ovr"] = roc_auc_score(
            y_test, y_pred_proba, multi_class="ovr", average="weighted"
        )
        metrics["roc_auc_ovo"] = roc_auc_score(
            y_test, y_pred_proba, multi_class="ovo", average="weighted"
        )
    except Exception:
        metrics["roc_auc_ovr"] = 0.0
        metrics["roc_auc_ovo"] = 0.0

    return metrics


def perform_cross_validation(
    model: Any, X_train: pd.DataFrame, y_train: pd.Series, config: dict
) -> Dict[str, float]:
    """Perform cross-validation on training data."""
    cv_folds = config["training"]["cv_folds"]
    cv_scoring = config["training"]["cv_scoring"]

    # Stratified K-Fold cross-validation
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

    # Perform cross-validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=skf, scoring=cv_scoring)

    cv_metrics = {
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
        "cv_scores": cv_scores.tolist(),
    }

    return cv_metrics


def train_and_evaluate_model(
    model_name: str,
    model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    config: dict,
) -> Dict[str, Any]:
    """Train and evaluate a single model."""
    logger = logging.getLogger(__name__)

    logger.info(f"Training {model_name}...")

    with mlflow.start_run(
        run_name=f"{config['training']['run_name_prefix']}_{model_name}"
    ):
        # Log model configuration
        mlflow.log_params(
            {"model_type": model_name, "model_params": str(model.get_params())}
        )

        # Perform cross-validation
        cv_metrics = perform_cross_validation(model, X_train, y_train, config)

        # Log cross-validation results
        mlflow.log_metrics(
            {
                f'cv_{config["training"]["cv_scoring"]}_mean': cv_metrics["cv_mean"],
                f'cv_{config["training"]["cv_scoring"]}_std': cv_metrics["cv_std"],
            }
        )

        # Train model on full training data
        model.fit(X_train, y_train)

        # Evaluate on training data
        train_metrics = evaluate_model(model, X_train, y_train)

        # Evaluate on test data
        test_metrics = evaluate_model(model, X_test, y_test)

        # Log training metrics
        for metric, value in train_metrics.items():
            mlflow.log_metric(f"train_{metric}", value)

        # Log test metrics
        for metric, value in test_metrics.items():
            mlflow.log_metric(f"test_{metric}", value)

        # Log model artifacts
        mlflow.sklearn.log_model(
            model,
            f"{model_name}_model",
            registered_model_name=f"wine_quality_{model_name}",
        )

        # Generate classification report
        y_pred = model.predict(X_test)
        class_report = classification_report(y_test, y_pred, output_dict=True)

        # Log classification report as artifact
        class_report_path = f"classification_report_{model_name}.txt"
        with open(class_report_path, "w") as f:
            f.write(classification_report(y_test, y_pred))
        mlflow.log_artifact(class_report_path)

        # Calculate confusion matrix
        conf_matrix = confusion_matrix(y_test, y_pred)

        # Prepare results
        results = {
            "model_name": model_name,
            "model": model,
            "cv_metrics": cv_metrics,
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "classification_report": class_report,
            "confusion_matrix": conf_matrix.tolist(),
            "mlflow_run_id": mlflow.active_run().info.run_id,
        }

        logger.info(
            f"{model_name} - Test {config['training']['cv_scoring']}: {test_metrics.get('f1_weighted', 0):.4f}"
        )

    return results


def select_best_model(results: Dict[str, Dict], config: dict) -> Tuple[str, Dict]:
    """Select the best model based on selection criteria."""
    logger = logging.getLogger(__name__)

    selection_metric = config["training"]["selection_metric"]

    best_model_name = None
    best_score = -1
    best_result = None

    for model_name, result in results.items():
        # Get the selection metric score
        score = result["test_metrics"].get(selection_metric, 0)

        if score > best_score:
            best_score = score
            best_model_name = model_name
            best_result = result

    logger.info(
        f"Best model: {best_model_name} with {selection_metric}: {best_score:.4f}"
    )

    return best_model_name, best_result


def validate_model_performance(result: Dict, config: dict) -> bool:
    """Validate that model meets minimum performance thresholds."""
    logger = logging.getLogger(__name__)

    performance_config = config["performance"]
    test_metrics = result["test_metrics"]

    # Check minimum thresholds
    thresholds = {
        "accuracy": performance_config["min_accuracy"],
        "f1_weighted": performance_config["min_f1_score"],
        "precision_weighted": performance_config["min_precision"],
        "recall_weighted": performance_config["min_recall"],
    }

    validation_passed = True

    for metric, min_threshold in thresholds.items():
        actual_value = test_metrics.get(metric, 0)

        if actual_value < min_threshold:
            logger.error(
                f"Model failed validation: {metric} = {actual_value:.4f} < {min_threshold}"
            )
            validation_passed = False
        else:
            logger.info(
                f"Model passed validation: {metric} = {actual_value:.4f} >= {min_threshold}"
            )

    return validation_passed


def check_deployment_readiness(result: Dict, config: dict) -> bool:
    """Check if model is ready for deployment."""
    logger = logging.getLogger(__name__)

    deployment_thresholds = config["performance"]["deployment_threshold"]
    test_metrics = result["test_metrics"]

    deployment_ready = True

    for metric, threshold in deployment_thresholds.items():
        actual_value = test_metrics.get(metric, 0)

        if actual_value < threshold:
            logger.warning(
                f"Model not ready for deployment: {metric} = {actual_value:.4f} < {threshold}"
            )
            deployment_ready = False
        else:
            logger.info(
                f"Model deployment ready: {metric} = {actual_value:.4f} >= {threshold}"
            )

    return deployment_ready


def save_best_model(best_result: Dict, config: dict) -> None:
    """Save the best model and related artifacts."""
    logger = logging.getLogger(__name__)

    # Create processed directory
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Save best model
    best_model = best_result["model"]
    model_path = processed_dir / "best_model.pkl"
    joblib.dump(best_model, model_path)
    logger.info(f"Best model saved to {model_path}")

    # Save model information
    model_info = {
        "model_name": best_result["model_name"],
        "model_type": type(best_model).__name__,
        "model_parameters": best_model.get_params(),
        "training_metrics": best_result["train_metrics"],
        "test_metrics": best_result["test_metrics"],
        "cross_validation": best_result["cv_metrics"],
        "mlflow_run_id": best_result["mlflow_run_id"],
        "feature_count": (
            len(best_model.feature_names_in_)
            if hasattr(best_model, "feature_names_in_")
            else None
        ),
        "classes": (
            best_model.classes_.tolist() if hasattr(best_model, "classes_") else None
        ),
    }

    model_info_path = processed_dir / "best_model_info.json"
    import json

    with open(model_info_path, "w") as f:
        json.dump(model_info, f, indent=2, default=str)
    logger.info(f"Model info saved to {model_info_path}")


def generate_training_summary(
    results: Dict[str, Dict], best_model_name: str, config: dict
) -> Dict:
    """Generate comprehensive training summary."""
    logger = logging.getLogger(__name__)

    summary = {
        "training_overview": {
            "total_models_trained": len(results),
            "best_model": best_model_name,
            "selection_metric": config["training"]["selection_metric"],
            "cross_validation_folds": config["training"]["cv_folds"],
        },
        "model_comparison": {},
        "best_model_details": (
            results[best_model_name] if best_model_name in results else {}
        ),
        "performance_validation": {
            "validation_passed": (
                validate_model_performance(results[best_model_name], config)
                if best_model_name in results
                else False
            ),
            "deployment_ready": (
                check_deployment_readiness(results[best_model_name], config)
                if best_model_name in results
                else False
            ),
        },
    }

    # Model comparison summary
    for model_name, result in results.items():
        summary["model_comparison"][model_name] = {
            "test_accuracy": result["test_metrics"]["accuracy"],
            "test_f1_weighted": result["test_metrics"]["f1_weighted"],
            "test_precision_weighted": result["test_metrics"]["precision_weighted"],
            "test_recall_weighted": result["test_metrics"]["recall_weighted"],
            "cv_score_mean": result["cv_metrics"]["cv_mean"],
            "cv_score_std": result["cv_metrics"]["cv_std"],
        }

    logger.info("Generated training summary")
    return summary


def save_training_summary(
    summary: Dict, output_path: str = "data/processed/training_summary.yaml"
) -> None:
    """Save training summary to YAML file."""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Convert numpy types to native Python types for YAML serialization
    def convert_numpy_types(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: convert_numpy_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy_types(item) for item in obj]
        return obj

    summary_clean = convert_numpy_types(summary)

    with open(output_file, "w") as f:
        yaml.dump(summary_clean, f, default_flow_style=False, indent=2)

    logging.info(f"Training summary saved to {output_path}")


def run_training(config_path: str = "ml/config.yaml") -> bool:
    """
    Main training pipeline function.

    Args:
        config_path: Path to configuration file

    Returns:
        bool: True if training successful, False otherwise
    """
    logger = logging.getLogger(__name__)

    try:
        # Load configuration
        config = load_config(config_path)
        logger.info("Configuration loaded successfully")

        # Setup MLflow
        setup_mlflow(config)

        # Load processed data
        X_train, X_test, y_train, y_test = load_processed_data(config)

        # Create models
        models = create_models(config)

        # Train and evaluate all models
        results = {}

        for model_name, model in models.items():
            try:
                result = train_and_evaluate_model(
                    model_name, model, X_train, X_test, y_train, y_test, config
                )
                results[model_name] = result

            except Exception as e:
                logger.error(f"Failed to train {model_name}: {e}")
                continue

        if not results:
            logger.error("No models were successfully trained")
            return False

        # Select best model
        best_model_name, best_result = select_best_model(results, config)

        # Validate model performance
        validation_passed = validate_model_performance(best_result, config)
        deployment_ready = check_deployment_readiness(best_result, config)

        # Save best model
        save_best_model(best_result, config)

        # Generate and save training summary
        summary = generate_training_summary(results, best_model_name, config)
        save_training_summary(summary)

        # Log final results
        logger.info("=== TRAINING COMPLETED ===")
        logger.info(f"Models trained: {len(results)}")
        logger.info(f"Best model: {best_model_name}")
        logger.info(
            f"Best model {config['training']['selection_metric']}: {best_result['test_metrics'][config['training']['selection_metric']]:.4f}"
        )
        logger.info(f"Validation passed: {validation_passed}")
        logger.info(f"Deployment ready: {deployment_ready}")

        # Print model comparison
        logger.info("\nModel Comparison:")
        for model_name, result in results.items():
            logger.info(
                f"  {model_name}: {result['test_metrics']['f1_weighted']:.4f} F1-weighted"
            )

        return True

    except Exception as e:
        logger.error(f"Training failed: {e}")
        return False


if __name__ == "__main__":
    setup_logging()
    logger = logging.getLogger(__name__)

    logger.info("Starting Wine Quality Model Training Pipeline")
    success = run_training()

    if success:
        logger.info("✅ Training completed successfully")
    else:
        logger.error("❌ Training failed")
        exit(1)
