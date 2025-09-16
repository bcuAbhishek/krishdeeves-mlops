"""
Wine Quality Model Inference Pipeline

This module handles batch inference for wine quality prediction using
the trained model and preprocessor.
"""

import logging
import pandas as pd
import numpy as np
import yaml
import joblib
import sys
import os
import argparse
from pathlib import Path
from typing import Optional, Dict

# Add the parent directory to Python path to import ml module
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Also add current directory for relative imports
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# Now we can import the preprocessor
try:
    from ml.preprocessor import WineQualityPreprocessor
except ModuleNotFoundError:
    # Fallback: try direct import if ml module not found
    from preprocessor import WineQualityPreprocessor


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


def load_trained_artifacts() -> tuple:
    """Load trained model and preprocessor from disk."""
    logger = logging.getLogger(__name__)

    processed_dir = Path("data/processed")

    # Load model
    model_path = processed_dir / "best_model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found: {model_path}")

    model = joblib.load(model_path)
    logger.info(f"Loaded model: {type(model).__name__}")

    # Load preprocessor
    preprocessor_path = processed_dir / "preprocessor.pkl"
    if not preprocessor_path.exists():
        raise FileNotFoundError(f"Preprocessor not found: {preprocessor_path}")

    preprocessor = WineQualityPreprocessor.load(str(preprocessor_path))
    logger.info("Loaded preprocessor")

    return model, preprocessor


def load_model_info() -> Dict:
    """Load model information and metadata."""
    logger = logging.getLogger(__name__)

    info_path = Path("data/processed/best_model_info.json")
    if not info_path.exists():
        logger.warning(f"Model info not found: {info_path}")
        return {}

    import json

    with open(info_path, "r") as f:
        model_info = json.load(f)

    logger.info(f"Loaded model info: {model_info.get('model_name', 'unknown')}")
    return model_info


def validate_input_data(df: pd.DataFrame, config: dict) -> bool:
    """Validate input data format and content."""
    logger = logging.getLogger(__name__)

    required_features = config["data"]["feature_columns"]

    # Check required columns
    missing_cols = set(required_features) - set(df.columns)
    if missing_cols:
        logger.error(f"Missing required columns: {missing_cols}")
        return False

    # Check data types
    for col in required_features:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            logger.error(f"Column '{col}' is not numeric")
            return False

    # Check for reasonable value ranges (basic sanity check)
    feature_validation = config["validation"]["feature_validation"]
    range_mappings = {
        "fixed acidity": "fixed_acidity_range",
        "volatile acidity": "volatile_acidity_range",
        "citric acid": "citric_acid_range",
        "residual sugar": "residual_sugar_range",
        "chlorides": "chlorides_range",
        "free sulfur dioxide": "free_sulfur_dioxide_range",
        "total sulfur dioxide": "total_sulfur_dioxide_range",
        "density": "density_range",
        "pH": "pH_range",
        "sulphates": "sulphates_range",
        "alcohol": "alcohol_range",
    }

    warnings = []
    for col_name, range_key in range_mappings.items():
        if col_name in df.columns and range_key in feature_validation:
            min_val, max_val = feature_validation[range_key]
            out_of_range = df[(df[col_name] < min_val) | (df[col_name] > max_val)]

            if len(out_of_range) > 0:
                warnings.append(
                    f"Column '{col_name}': {len(out_of_range)} values outside typical range [{min_val}, {max_val}]"
                )

    if warnings:
        logger.warning("Data validation warnings:")
        for warning in warnings:
            logger.warning(f"  - {warning}")

    logger.info("Input data validation passed")
    return True


def predict_batch(
    df: pd.DataFrame, model, preprocessor: WineQualityPreprocessor, config: dict
) -> pd.DataFrame:
    """
    Perform batch prediction on input data.

    Args:
        df: Input features DataFrame
        model: Trained model
        preprocessor: Fitted preprocessor
        config: Configuration dictionary

    Returns:
        DataFrame with predictions and probabilities
    """
    logger = logging.getLogger(__name__)

    # Extract features
    feature_cols = config["data"]["feature_columns"]
    X = df[feature_cols].copy()

    logger.info(f"Making predictions for {len(X)} samples")

    # Preprocess features
    X_processed = preprocessor.transform(X)

    # Make predictions
    predictions = model.predict(X_processed)
    prediction_probabilities = model.predict_proba(X_processed)

    # Get class labels
    if hasattr(model, "classes_"):
        classes = model.classes_
    else:
        classes = (
            sorted(df[config["data"]["target_column"]].unique())
            if config["data"]["target_column"] in df.columns
            else range(len(prediction_probabilities[0]))
        )

    # Create results DataFrame
    results = df.copy()

    # Add predictions
    results["predicted_quality"] = predictions
    results["predicted_quality_label"] = results["predicted_quality"].map(
        config["domain"]["quality_labels"]
    )

    # Add prediction probabilities
    for i, quality_class in enumerate(classes):
        results[f"probability_quality_{quality_class}"] = prediction_probabilities[:, i]

    # Add confidence (max probability)
    results["prediction_confidence"] = np.max(prediction_probabilities, axis=1)

    # Add quality assessment
    results["confidence_level"] = pd.cut(
        results["prediction_confidence"],
        bins=[0, 0.4, 0.6, 0.8, 1.0],
        labels=["Low", "Medium", "High", "Very High"],
        include_lowest=True,
    )

    logger.info(
        f"Predictions completed. Average confidence: {results['prediction_confidence'].mean():.3f}"
    )

    return results


def analyze_predictions(results: pd.DataFrame, config: dict) -> Dict:
    """Analyze prediction results and generate summary statistics."""
    logger = logging.getLogger(__name__)

    analysis = {
        "prediction_summary": {
            "total_samples": len(results),
            "quality_distribution": results["predicted_quality"]
            .value_counts()
            .sort_index()
            .to_dict(),
            "average_confidence": float(results["prediction_confidence"].mean()),
            "confidence_distribution": results["confidence_level"]
            .value_counts()
            .to_dict(),
        },
        "quality_analysis": {},
        "confidence_analysis": {
            "high_confidence_count": int(
                (results["prediction_confidence"] > 0.8).sum()
            ),
            "medium_confidence_count": int(
                (
                    (results["prediction_confidence"] > 0.6)
                    & (results["prediction_confidence"] <= 0.8)
                ).sum()
            ),
            "low_confidence_count": int(
                (results["prediction_confidence"] <= 0.6).sum()
            ),
        },
    }

    # Quality-specific analysis
    for quality in sorted(results["predicted_quality"].unique()):
        quality_subset = results[results["predicted_quality"] == quality]
        quality_label = config["domain"]["quality_labels"].get(
            quality, f"Quality {quality}"
        )

        analysis["quality_analysis"][quality] = {
            "count": int(len(quality_subset)),
            "percentage": float(len(quality_subset) / len(results) * 100),
            "label": quality_label,
            "average_confidence": float(quality_subset["prediction_confidence"].mean()),
        }

    logger.info("Prediction analysis completed")
    return analysis


def save_predictions(results: pd.DataFrame, output_path: str) -> None:
    """Save prediction results to file."""
    logger = logging.getLogger(__name__)

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Save as CSV for easy viewing
    if output_path.endswith(".csv"):
        results.to_csv(output_path, index=False)
    elif output_path.endswith(".parquet"):
        results.to_parquet(output_path, index=False)
    else:
        # Default to CSV
        output_path_csv = str(output_file.with_suffix(".csv"))
        results.to_csv(output_path_csv, index=False)
        output_path = output_path_csv

    logger.info(f"Predictions saved to {output_path}")


def save_analysis(
    analysis: Dict, output_path: str = "data/processed/inference_analysis.yaml"
) -> None:
    """Save prediction analysis to YAML file."""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        yaml.dump(analysis, f, default_flow_style=False, indent=2)

    logging.info(f"Prediction analysis saved to {output_path}")


def predict_single_sample(
    sample_data: Dict, model, preprocessor: WineQualityPreprocessor, config: dict
) -> Dict:
    """
    Predict wine quality for a single sample.

    Args:
        sample_data: Dictionary with feature values
        model: Trained model
        preprocessor: Fitted preprocessor
        config: Configuration dictionary

    Returns:
        Dictionary with prediction results
    """
    # Convert to DataFrame
    df = pd.DataFrame([sample_data])

    # Make prediction
    results = predict_batch(df, model, preprocessor, config)

    # Extract single result
    result = results.iloc[0]

    # Format result
    prediction_result = {
        "predicted_quality": int(result["predicted_quality"]),
        "predicted_quality_label": result["predicted_quality_label"],
        "prediction_confidence": float(result["prediction_confidence"]),
        "confidence_level": result["confidence_level"],
        "quality_probabilities": {},
    }

    # Add individual class probabilities
    for col in results.columns:
        if col.startswith("probability_quality_"):
            quality_class = col.replace("probability_quality_", "")
            prediction_result["quality_probabilities"][quality_class] = float(
                result[col]
            )

    return prediction_result


def run_inference(
    input_file: Optional[str] = None,
    output_file: Optional[str] = None,
    config_path: str = "ml/config.yaml",
) -> bool:
    """
    Main inference pipeline function.

    Args:
        input_file: Path to input data file
        output_file: Path to save predictions
        config_path: Path to configuration file

    Returns:
        bool: True if inference successful, False otherwise
    """
    logger = logging.getLogger(__name__)

    try:
        # Load configuration
        config = load_config(config_path)
        logger.info("Configuration loaded successfully")

        # Load trained artifacts
        model, preprocessor = load_trained_artifacts()
        model_info = load_model_info()

        # Determine input file
        if input_file is None:
            # Use sample data for testing
            input_file = "sample_compounds.csv"
            if not Path(input_file).exists():
                logger.info(
                    "No input file provided and sample file not found. Creating sample data..."
                )
                create_sample_data(config)

        # Load input data
        if not Path(input_file).exists():
            raise FileNotFoundError(f"Input file not found: {input_file}")

        df = pd.read_csv(input_file)
        logger.info(f"Loaded {len(df)} samples from {input_file}")

        # Validate input data
        if not validate_input_data(df, config):
            logger.error("Input data validation failed")
            return False

        # Make predictions
        results = predict_batch(df, model, preprocessor, config)

        # Analyze predictions
        analysis = analyze_predictions(results, config)

        # Determine output file
        if output_file is None:
            output_file = "wine_quality_predictions.csv"

        # Save results
        save_predictions(results, output_file)
        save_analysis(analysis)

        # Log summary
        logger.info("=== INFERENCE COMPLETED ===")
        logger.info(f"Model used: {model_info.get('model_name', 'unknown')}")
        logger.info(f"Samples processed: {len(results)}")
        logger.info(
            f"Average confidence: {analysis['prediction_summary']['average_confidence']:.3f}"
        )
        logger.info(
            f"Quality distribution: {analysis['prediction_summary']['quality_distribution']}"
        )
        logger.info(f"Results saved to: {output_file}")

        return True

    except Exception as e:
        logger.error(f"Inference failed: {e}")
        return False


def create_sample_data(config: dict, num_samples: int = 10) -> None:
    """Create sample wine data for testing."""
    logger = logging.getLogger(__name__)

    np.random.seed(42)

    # Define realistic ranges for wine properties
    sample_data = {
        "fixed acidity": np.random.uniform(6.0, 12.0, num_samples),
        "volatile acidity": np.random.uniform(0.2, 0.8, num_samples),
        "citric acid": np.random.uniform(0.0, 0.6, num_samples),
        "residual sugar": np.random.uniform(1.0, 8.0, num_samples),
        "chlorides": np.random.uniform(0.04, 0.15, num_samples),
        "free sulfur dioxide": np.random.uniform(5.0, 40.0, num_samples),
        "total sulfur dioxide": np.random.uniform(20.0, 150.0, num_samples),
        "density": np.random.uniform(0.992, 1.002, num_samples),
        "pH": np.random.uniform(2.9, 3.8, num_samples),
        "sulphates": np.random.uniform(0.4, 1.2, num_samples),
        "alcohol": np.random.uniform(8.5, 14.0, num_samples),
    }

    df = pd.DataFrame(sample_data)
    df.to_csv("sample_wine_data.csv", index=False)

    logger.info(f"Created sample data with {num_samples} wine samples")


if __name__ == "__main__":
    setup_logging()
    logger = logging.getLogger(__name__)

    # Setup command line arguments
    parser = argparse.ArgumentParser(description="Wine Quality Inference Pipeline")
    parser.add_argument("--input", type=str, help="Input data file path")
    parser.add_argument("--output", type=str, help="Output predictions file path")
    parser.add_argument(
        "--config", type=str, default="ml/config.yaml", help="Configuration file path"
    )

    args = parser.parse_args()

    logger.info("Starting Wine Quality Inference Pipeline")
    success = run_inference(
        input_file=args.input, output_file=args.output, config_path=args.config
    )

    if success:
        logger.info("✅ Inference completed successfully")
    else:
        logger.error("❌ Inference failed")
        exit(1)
