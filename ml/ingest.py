"""
Wine Quality Data Ingestion Pipeline

This module handles the ingestion of raw wine quality data from CSV format
and converts it to efficient Parquet format for downstream processing.
"""

import logging
import pandas as pd
import yaml
from pathlib import Path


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


def create_directories(config: dict) -> None:
    """Create necessary directories for data storage."""
    directories = [
        "data/raw",
        "data/interim",
        "data/processed",
        "data/monitoring",
        "data/monitoring/alerts",
        "data/monitoring/backups",
        "data/monitoring/reports",
        "logs",
    ]

    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logging.info(f"Created directory: {directory}")


def validate_raw_data(df: pd.DataFrame, config: dict) -> bool:
    """Perform basic validation on raw data."""
    logger = logging.getLogger(__name__)

    # Check if DataFrame is empty
    if df.empty:
        logger.error("Data is empty")
        return False

    # Check expected columns
    expected_cols = config["data"]["feature_columns"] + [
        config["data"]["target_column"]
    ]
    missing_cols = set(expected_cols) - set(df.columns)

    if missing_cols:
        logger.error(f"Missing columns: {missing_cols}")
        return False

    # Check data types
    numeric_columns = config["data"]["feature_columns"] + [
        config["data"]["target_column"]
    ]
    for col in numeric_columns:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            logger.warning(f"Column {col} is not numeric, attempting conversion")
            try:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            except Exception as e:
                logger.error(f"Failed to convert {col} to numeric: {e}")
                return False

    # Check for reasonable data size
    min_rows = config["validation"]["data_quality"]["min_rows"]
    max_rows = config["validation"]["data_quality"]["max_rows"]

    if len(df) < min_rows:
        logger.error(f"Dataset too small: {len(df)} rows < {min_rows} minimum")
        return False

    if len(df) > max_rows:
        logger.warning(f"Dataset large: {len(df)} rows > {max_rows} expected")

    # Check target variable range
    target_col = config["data"]["target_column"]
    min_quality = config["validation"]["target_validation"]["min_value"]
    max_quality = config["validation"]["target_validation"]["max_value"]

    quality_range = df[target_col].agg(["min", "max"])
    if quality_range["min"] < min_quality or quality_range["max"] > max_quality:
        logger.error(
            f"Quality values outside expected range [{min_quality}, {max_quality}]: {quality_range}"
        )
        return False

    logger.info("Basic data validation passed")
    return True


def load_and_clean_data(file_path: str, config: dict) -> pd.DataFrame:
    """Load and perform basic cleaning of wine quality data."""
    logger = logging.getLogger(__name__)

    try:
        # Load CSV data
        df = pd.read_csv(file_path)
        logger.info(f"Loaded {len(df)} rows from {file_path}")

        # Display basic info
        logger.info(f"Dataset shape: {df.shape}")
        logger.info(f"Columns: {list(df.columns)}")

        # Check for missing values
        missing_summary = df.isnull().sum()
        if missing_summary.sum() > 0:
            logger.warning("Missing values found:")
            for col, count in missing_summary[missing_summary > 0].items():
                logger.warning(f"  {col}: {count} missing values")

        # Check for duplicates
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            logger.warning(f"Found {duplicates} duplicate rows, removing them")
            df = df.drop_duplicates()

        # Basic data type optimization
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                # Convert to appropriate numeric type
                if df[col].dtype == "float64":
                    if (
                        df[col].min() >= 0
                        and df[col].max() <= 255
                        and df[col].apply(lambda x: x.is_integer()).all()
                    ):
                        df[col] = df[col].astype("uint8")
                    elif df[col].apply(lambda x: x.is_integer()).all():
                        df[col] = df[col].astype("int32")
                    else:
                        df[col] = df[col].astype("float32")

        return df

    except Exception as e:
        logger.error(f"Error loading data from {file_path}: {e}")
        raise


def generate_data_summary(df: pd.DataFrame, config: dict) -> dict:
    """Generate comprehensive data summary."""
    logger = logging.getLogger(__name__)

    target_col = config["data"]["target_column"]
    feature_cols = config["data"]["feature_columns"]

    summary = {
        "basic_info": {
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "missing_values": df.isnull().sum().sum(),
            "duplicates": df.duplicated().sum(),
            "memory_usage_mb": df.memory_usage(deep=True).sum() / 1024 / 1024,
        },
        "target_distribution": {
            "value_counts": df[target_col].value_counts().sort_index().to_dict(),
            "statistics": df[target_col].describe().to_dict(),
        },
        "feature_statistics": {},
        "data_quality": {
            "complete_cases": len(df.dropna()),
            "completion_rate": len(df.dropna()) / len(df) * 100,
        },
    }

    # Feature statistics
    for col in feature_cols:
        if col in df.columns:
            summary["feature_statistics"][col] = {
                "mean": float(df[col].mean()),
                "std": float(df[col].std()),
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "missing_count": int(df[col].isnull().sum()),
                "unique_values": int(df[col].nunique()),
            }

    logger.info("Generated comprehensive data summary")
    return summary


def save_data_summary(
    summary: dict, output_path: str = "data/interim/data_summary.yaml"
) -> None:
    """Save data summary to YAML file."""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        yaml.dump(summary, f, default_flow_style=False, indent=2)

    logging.info(f"Data summary saved to {output_path}")


def run_ingestion(config_path: str = "ml/config.yaml") -> bool:
    """
    Main ingestion pipeline function.

    Args:
        config_path: Path to configuration file

    Returns:
        bool: True if ingestion successful, False otherwise
    """
    logger = logging.getLogger(__name__)

    try:
        # Load configuration
        config = load_config(config_path)
        logger.info("Configuration loaded successfully")

        # Create directories
        create_directories(config)

        # Load raw data
        raw_file = config["data"]["raw_file"]
        df = load_and_clean_data(raw_file, config)

        # Validate data
        if not validate_raw_data(df, config):
            logger.error("Data validation failed")
            return False

        # Generate data summary
        summary = generate_data_summary(df, config)
        save_data_summary(summary)

        # Save processed data as Parquet
        interim_file = config["data"]["interim_file"]
        output_path = Path(interim_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        df.to_parquet(output_path, compression="snappy", index=False)
        logger.info(f"Data saved to {interim_file}")

        # Log final statistics
        logger.info("=== INGESTION COMPLETED ===")
        logger.info(f"Total rows processed: {len(df)}")
        logger.info(f"Total features: {len(config['data']['feature_columns'])}")
        logger.info(f"Target variable: {config['data']['target_column']}")
        logger.info(
            f"Quality distribution: {df[config['data']['target_column']].value_counts().sort_index().to_dict()}"
        )
        logger.info(f"Data saved to: {interim_file}")

        return True

    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        return False


if __name__ == "__main__":
    setup_logging()
    logger = logging.getLogger(__name__)

    logger.info("Starting Wine Quality Data Ingestion Pipeline")
    success = run_ingestion()

    if success:
        logger.info("✅ Data ingestion completed successfully")
    else:
        logger.error("❌ Data ingestion failed")
        exit(1)
