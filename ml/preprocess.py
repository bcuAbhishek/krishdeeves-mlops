"""
Wine Quality Preprocessing Pipeline

This module handles the preprocessing of wine quality data including feature engineering,
train/test split, and preparation for model training.
"""

import logging
import pandas as pd
import numpy as np
import yaml
import sys
import os
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split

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


def load_data(config: dict) -> pd.DataFrame:
    """Load validated data from interim storage."""
    logger = logging.getLogger(__name__)

    interim_file = config["data"]["interim_file"]
    if not Path(interim_file).exists():
        raise FileNotFoundError(f"Interim data file not found: {interim_file}")

    df = pd.read_parquet(interim_file)
    logger.info(f"Loaded {len(df)} rows from {interim_file}")

    return df


def prepare_features_and_target(df: pd.DataFrame, config: dict) -> tuple:
    """
    Separate features and target variable.

    Args:
        df: Input DataFrame
        config: Configuration dictionary

    Returns:
        Tuple of (features_df, target_series)
    """
    logger = logging.getLogger(__name__)

    feature_cols = config["data"]["feature_columns"]
    target_col = config["data"]["target_column"]

    # Extract features and target
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    logger.info(f"Prepared {len(feature_cols)} features and target '{target_col}'")
    logger.info(f"Target distribution: {y.value_counts().sort_index().to_dict()}")

    return X, y


def split_data(X: pd.DataFrame, y: pd.Series, config: dict) -> tuple:
    """
    Split data into training and testing sets.

    Args:
        X: Features DataFrame
        y: Target Series
        config: Configuration dictionary

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    logger = logging.getLogger(__name__)

    test_size = config["data"]["test_size"]
    random_state = config["data"]["random_state"]
    stratify = config["data"]["stratify"]

    # Perform stratified split if requested
    stratify_target = y if stratify else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_target
    )

    logger.info(f"Data split: {len(X_train)} train, {len(X_test)} test samples")
    logger.info(
        f"Train target distribution: {y_train.value_counts().sort_index().to_dict()}"
    )
    logger.info(
        f"Test target distribution: {y_test.value_counts().sort_index().to_dict()}"
    )

    return X_train, X_test, y_train, y_test


def create_and_fit_preprocessor(
    X_train: pd.DataFrame, config: dict
) -> WineQualityPreprocessor:
    """
    Create and fit the preprocessor on training data.

    Args:
        X_train: Training features
        config: Configuration dictionary

    Returns:
        Fitted preprocessor
    """
    logger = logging.getLogger(__name__)

    preprocessing_config = config["preprocessing"]

    # Create preprocessor with configuration
    preprocessor = WineQualityPreprocessor(
        scaling_method=preprocessing_config["scaling_method"],
        missing_value_strategy=preprocessing_config["missing_value_strategy"],
        create_engineered_features=preprocessing_config["create_engineered_features"],
        handle_outliers=preprocessing_config["outlier_detection"]["enabled"],
        outlier_method=preprocessing_config["outlier_detection"]["method"],
        outlier_threshold=preprocessing_config["outlier_detection"]["threshold"],
    )

    # Fit preprocessor on training data
    logger.info("Fitting preprocessor on training data...")
    preprocessor.fit(X_train)

    # Log preprocessing info
    info = preprocessor.get_preprocessing_info()
    logger.info(
        f"Preprocessor created: {info['input_features']} -> {info['output_features']} features"
    )
    logger.info(f"Scaling method: {info['scaling_method']}")
    logger.info(f"Missing value strategy: {info['missing_value_strategy']}")
    logger.info(f"Engineered features: {info['create_engineered_features']}")

    return preprocessor


def transform_data(
    X_train: pd.DataFrame, X_test: pd.DataFrame, preprocessor: WineQualityPreprocessor
) -> tuple:
    """
    Transform training and test data using fitted preprocessor.

    Args:
        X_train: Training features
        X_test: Test features
        preprocessor: Fitted preprocessor

    Returns:
        Tuple of (X_train_processed, X_test_processed)
    """
    logger = logging.getLogger(__name__)

    # Transform training data
    logger.info("Transforming training data...")
    X_train_processed = preprocessor.transform(X_train)

    # Transform test data
    logger.info("Transforming test data...")
    X_test_processed = preprocessor.transform(X_test)

    logger.info(f"Training data transformed: {X_train_processed.shape}")
    logger.info(f"Test data transformed: {X_test_processed.shape}")

    return X_train_processed, X_test_processed


def save_processed_data(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    config: dict,
) -> None:
    """Save processed data to files."""
    logger = logging.getLogger(__name__)

    # Create output directory
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Combine features and target for saving
    train_data = X_train.copy()
    train_data[config["data"]["target_column"]] = y_train

    test_data = X_test.copy()
    test_data[config["data"]["target_column"]] = y_test

    # Save training data
    train_file = config["data"]["train_file"]
    train_data.to_parquet(train_file, compression="snappy", index=False)
    logger.info(f"Training data saved to {train_file}")

    # Save test data
    test_file = config["data"]["test_file"]
    test_data.to_parquet(test_file, compression="snappy", index=False)
    logger.info(f"Test data saved to {test_file}")


def save_artifacts(preprocessor: WineQualityPreprocessor, config: dict) -> None:
    """Save preprocessing artifacts."""
    logger = logging.getLogger(__name__)

    # Create processed directory
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Save preprocessor
    preprocessor_path = processed_dir / "preprocessor.pkl"
    preprocessor.save(str(preprocessor_path))

    # Save scaler separately for compatibility
    scaler_path = processed_dir / "scaler.pkl"
    joblib.dump(preprocessor.scaler, scaler_path)
    logger.info(f"Scaler saved to {scaler_path}")

    # Save feature names
    feature_names_path = processed_dir / "feature_names.txt"
    with open(feature_names_path, "w") as f:
        f.write("\n".join(preprocessor.get_feature_names_out()))
    logger.info(f"Feature names saved to {feature_names_path}")

    # Save preprocessing info
    info_path = processed_dir / "preprocessing_info.yaml"
    with open(info_path, "w") as f:
        yaml.dump(
            preprocessor.get_preprocessing_info(), f, default_flow_style=False, indent=2
        )
    logger.info(f"Preprocessing info saved to {info_path}")


def generate_preprocessing_summary(
    X_train_orig: pd.DataFrame,
    X_train_processed: pd.DataFrame,
    X_test_orig: pd.DataFrame,
    X_test_processed: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    preprocessor: WineQualityPreprocessor,
) -> dict:
    """Generate comprehensive preprocessing summary."""
    logger = logging.getLogger(__name__)

    summary = {
        "data_overview": {
            "original_features": len(X_train_orig.columns),
            "processed_features": len(X_train_processed.columns),
            "feature_engineering_gain": len(X_train_processed.columns)
            - len(X_train_orig.columns),
            "training_samples": len(X_train_processed),
            "test_samples": len(X_test_processed),
        },
        "target_distribution": {
            "train": y_train.value_counts().sort_index().to_dict(),
            "test": y_test.value_counts().sort_index().to_dict(),
        },
        "feature_statistics": {
            "original_features": X_train_orig.columns.tolist(),
            "processed_features": X_train_processed.columns.tolist(),
            "engineered_features": [
                col
                for col in X_train_processed.columns
                if col not in X_train_orig.columns
            ],
        },
        "preprocessing_config": preprocessor.get_preprocessing_info(),
        "data_quality": {
            "train_missing_values": X_train_processed.isnull().sum().sum(),
            "test_missing_values": X_test_processed.isnull().sum().sum(),
            "train_infinite_values": np.isinf(
                X_train_processed.select_dtypes(include=[np.number])
            )
            .sum()
            .sum(),
            "test_infinite_values": np.isinf(
                X_test_processed.select_dtypes(include=[np.number])
            )
            .sum()
            .sum(),
        },
    }

    logger.info("Generated preprocessing summary")
    return summary


def save_preprocessing_summary(
    summary: dict, output_path: str = "data/processed/preprocessing_summary.yaml"
) -> None:
    """Save preprocessing summary to YAML file."""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        yaml.dump(summary, f, default_flow_style=False, indent=2)

    logging.info(f"Preprocessing summary saved to {output_path}")


def run_preprocessing(config_path: str = "ml/config.yaml") -> bool:
    """
    Main preprocessing pipeline function.

    Args:
        config_path: Path to configuration file

    Returns:
        bool: True if preprocessing successful, False otherwise
    """
    logger = logging.getLogger(__name__)

    try:
        # Load configuration
        config = load_config(config_path)
        logger.info("Configuration loaded successfully")

        # Load validated data
        df = load_data(config)

        # Prepare features and target
        X, y = prepare_features_and_target(df, config)

        # Split data
        X_train, X_test, y_train, y_test = split_data(X, y, config)

        # Create and fit preprocessor
        preprocessor = create_and_fit_preprocessor(X_train, config)

        # Transform data
        X_train_processed, X_test_processed = transform_data(
            X_train, X_test, preprocessor
        )

        # Save processed data
        save_processed_data(
            X_train_processed, X_test_processed, y_train, y_test, config
        )

        # Save artifacts
        save_artifacts(preprocessor, config)

        # Generate and save summary
        summary = generate_preprocessing_summary(
            X_train,
            X_train_processed,
            X_test,
            X_test_processed,
            y_train,
            y_test,
            preprocessor,
        )
        save_preprocessing_summary(summary)

        # Log final results
        logger.info("=== PREPROCESSING COMPLETED ===")
        logger.info(f"Original features: {len(X.columns)}")
        logger.info(f"Processed features: {len(X_train_processed.columns)}")
        logger.info(
            f"Feature engineering gain: {len(X_train_processed.columns) - len(X.columns)}"
        )
        logger.info(f"Training samples: {len(X_train_processed)}")
        logger.info(f"Test samples: {len(X_test_processed)}")
        logger.info(f"Target classes: {sorted(y.unique())}")

        return True

    except Exception as e:
        logger.error(f"Preprocessing failed: {e}")
        return False


if __name__ == "__main__":
    setup_logging()
    logger = logging.getLogger(__name__)

    logger.info("Starting Wine Quality Preprocessing Pipeline")
    success = run_preprocessing()

    if success:
        logger.info("✅ Preprocessing completed successfully")
    else:
        logger.error("❌ Preprocessing failed")
        exit(1)
