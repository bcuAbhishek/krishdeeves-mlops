"""
Wine Quality Data Validation Pipeline

This module performs comprehensive data quality validation using statistical
checks and domain-specific validation rules for wine quality datasets.
"""

import logging
import pandas as pd
import numpy as np
import yaml
from pathlib import Path
from scipy import stats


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


class WineQualityDataValidator:
    """Comprehensive data validation for wine quality datasets."""

    def __init__(self, config: dict):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.validation_results = {
            "passed": [],
            "warnings": [],
            "failed": [],
            "summary": {},
        }

    def validate_basic_structure(self, df: pd.DataFrame) -> bool:
        """Validate basic data structure and format."""
        self.logger.info("Validating basic data structure...")

        # Check if data is empty
        if df.empty:
            self.validation_results["failed"].append("Dataset is empty")
            return False

        # Check expected number of columns
        expected_cols = self.config["validation"]["data_quality"]["expected_columns"]
        if len(df.columns) != expected_cols:
            self.validation_results["failed"].append(
                f"Expected {expected_cols} columns, got {len(df.columns)}"
            )
            return False

        # Check row count bounds
        min_rows = self.config["validation"]["data_quality"]["min_rows"]
        max_rows = self.config["validation"]["data_quality"]["max_rows"]

        if len(df) < min_rows:
            self.validation_results["failed"].append(
                f"Dataset too small: {len(df)} rows < {min_rows} minimum"
            )
            return False

        if len(df) > max_rows:
            self.validation_results["warnings"].append(
                f"Dataset larger than expected: {len(df)} rows > {max_rows}"
            )

        # Check for required columns
        feature_cols = self.config["data"]["feature_columns"]
        target_col = self.config["data"]["target_column"]
        required_cols = feature_cols + [target_col]

        missing_cols = set(required_cols) - set(df.columns)
        if missing_cols:
            self.validation_results["failed"].append(
                f"Missing required columns: {missing_cols}"
            )
            return False

        self.validation_results["passed"].append("Basic structure validation passed")
        return True

    def validate_data_types(self, df: pd.DataFrame) -> bool:
        """Validate data types for all columns."""
        self.logger.info("Validating data types...")

        feature_cols = self.config["data"]["feature_columns"]
        target_col = self.config["data"]["target_column"]

        # Check that all feature columns are numeric
        for col in feature_cols:
            if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
                self.validation_results["failed"].append(
                    f"Feature column '{col}' is not numeric: {df[col].dtype}"
                )
                return False

        # Check target column is numeric
        if not pd.api.types.is_numeric_dtype(df[target_col]):
            self.validation_results["failed"].append(
                f"Target column '{target_col}' is not numeric: {df[target_col].dtype}"
            )
            return False

        self.validation_results["passed"].append("Data type validation passed")
        return True

    def validate_missing_values(self, df: pd.DataFrame) -> bool:
        """Validate missing value patterns."""
        self.logger.info("Validating missing values...")

        max_missing_pct = self.config["validation"]["data_quality"][
            "max_missing_percentage"
        ]

        # Check overall missing value percentage
        total_missing = df.isnull().sum().sum()
        total_values = df.size
        missing_percentage = (total_missing / total_values) * 100

        if missing_percentage > max_missing_pct * 100:
            self.validation_results["failed"].append(
                f"Too many missing values: {missing_percentage:.2f}% > {max_missing_pct * 100}%"
            )
            return False

        # Check per-column missing values
        for col in df.columns:
            col_missing_pct = (df[col].isnull().sum() / len(df)) * 100
            if col_missing_pct > max_missing_pct * 100:
                self.validation_results["warnings"].append(
                    f"Column '{col}' has {col_missing_pct:.2f}% missing values"
                )

        # Target column should have no missing values
        target_col = self.config["data"]["target_column"]
        if df[target_col].isnull().any():
            self.validation_results["failed"].append(
                f"Target column '{target_col}' has missing values"
            )
            return False

        self.validation_results["passed"].append("Missing value validation passed")
        return True

    def validate_target_variable(self, df: pd.DataFrame) -> bool:
        """Validate target variable distribution and values."""
        self.logger.info("Validating target variable...")

        target_col = self.config["data"]["target_column"]
        target_config = self.config["validation"]["target_validation"]

        # Check value range
        min_val = target_config["min_value"]
        max_val = target_config["max_value"]

        if df[target_col].min() < min_val or df[target_col].max() > max_val:
            self.validation_results["failed"].append(
                f"Target values outside expected range [{min_val}, {max_val}]: "
                f"actual range [{df[target_col].min()}, {df[target_col].max()}]"
            )
            return False

        # Check expected classes
        expected_classes = set(target_config["expected_classes"])
        actual_classes = set(df[target_col].unique())

        if not actual_classes.issubset(expected_classes):
            unexpected = actual_classes - expected_classes
            self.validation_results["failed"].append(
                f"Unexpected quality values: {unexpected}"
            )
            return False

        # Check class distribution
        min_class_pct = target_config["min_class_percentage"]
        class_dist = df[target_col].value_counts(normalize=True)

        for quality_class, percentage in class_dist.items():
            if percentage < min_class_pct:
                self.validation_results["warnings"].append(
                    f"Quality class {quality_class} has only {percentage:.3f} "
                    f"({percentage*100:.1f}%) of samples (< {min_class_pct*100}%)"
                )

        # Log distribution
        self.logger.info(
            f"Target distribution: {df[target_col].value_counts().sort_index().to_dict()}"
        )

        self.validation_results["passed"].append("Target variable validation passed")
        return True

    def validate_feature_ranges(self, df: pd.DataFrame) -> bool:
        """Validate feature values are within reasonable ranges."""
        self.logger.info("Validating feature ranges...")

        feature_validation = self.config["validation"]["feature_validation"]
        validation_passed = True

        # Define range mappings (config uses underscore format)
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

        for col_name, range_key in range_mappings.items():
            if col_name in df.columns and range_key in feature_validation:
                min_val, max_val = feature_validation[range_key]

                # Check for values outside reasonable range
                out_of_range = df[(df[col_name] < min_val) | (df[col_name] > max_val)]

                if len(out_of_range) > 0:
                    pct_out_of_range = (len(out_of_range) / len(df)) * 100

                    if pct_out_of_range > 5:  # More than 5% out of range is concerning
                        self.validation_results["failed"].append(
                            f"Feature '{col_name}': {len(out_of_range)} values "
                            f"({pct_out_of_range:.1f}%) outside range [{min_val}, {max_val}]"
                        )
                        validation_passed = False
                    else:
                        self.validation_results["warnings"].append(
                            f"Feature '{col_name}': {len(out_of_range)} values "
                            f"({pct_out_of_range:.1f}%) outside typical range [{min_val}, {max_val}]"
                        )

        if validation_passed:
            self.validation_results["passed"].append("Feature range validation passed")

        return validation_passed

    def validate_statistical_properties(self, df: pd.DataFrame) -> bool:
        """Validate statistical properties of the dataset."""
        self.logger.info("Validating statistical properties...")

        feature_cols = self.config["data"]["feature_columns"]

        for col in feature_cols:
            if col in df.columns:
                # Check for constant values
                if df[col].nunique() <= 1:
                    self.validation_results["failed"].append(
                        f"Feature '{col}' has constant values (no variance)"
                    )
                    return False

                # Check for extreme outliers (beyond 5 standard deviations)
                mean_val = df[col].mean()
                std_val = df[col].std()

                if std_val > 0:
                    z_scores = np.abs((df[col] - mean_val) / std_val)
                    extreme_outliers = (z_scores > 5).sum()

                    if extreme_outliers > 0:
                        outlier_pct = (extreme_outliers / len(df)) * 100
                        if outlier_pct > 1:  # More than 1% extreme outliers
                            self.validation_results["warnings"].append(
                                f"Feature '{col}': {extreme_outliers} extreme outliers "
                                f"({outlier_pct:.1f}%) beyond 5 standard deviations"
                            )

                # Check for normal distribution (Shapiro-Wilk test on sample)
                if len(df) > 5000:
                    sample = df[col].sample(5000, random_state=42)
                else:
                    sample = df[col]

                try:
                    _, p_value = stats.shapiro(sample)
                    if p_value < 0.05:
                        self.validation_results["warnings"].append(
                            f"Feature '{col}' may not be normally distributed (p={p_value:.4f})"
                        )
                except Exception as e:
                    self.logger.warning(f"Could not test normality for '{col}': {e}")

        self.validation_results["passed"].append(
            "Statistical properties validation completed"
        )
        return True

    def validate_correlations(self, df: pd.DataFrame) -> bool:
        """Validate feature correlations and multicollinearity."""
        self.logger.info("Validating feature correlations...")

        feature_cols = self.config["data"]["feature_columns"]
        numeric_features = df[feature_cols].select_dtypes(include=[np.number])

        # Calculate correlation matrix
        corr_matrix = numeric_features.corr()

        # Check for perfect correlations (excluding diagonal)
        perfect_corr_pairs = []
        high_corr_pairs = []

        for i, col1 in enumerate(corr_matrix.columns):
            for j, col2 in enumerate(corr_matrix.columns):
                if i < j:  # Only check upper triangle
                    corr_val = abs(corr_matrix.loc[col1, col2])

                    if corr_val >= 0.99:
                        perfect_corr_pairs.append((col1, col2, corr_val))
                    elif corr_val >= 0.9:
                        high_corr_pairs.append((col1, col2, corr_val))

        # Report findings
        if perfect_corr_pairs:
            for col1, col2, corr in perfect_corr_pairs:
                self.validation_results["warnings"].append(
                    f"Perfect correlation between '{col1}' and '{col2}': {corr:.3f}"
                )

        if high_corr_pairs:
            for col1, col2, corr in high_corr_pairs:
                self.validation_results["warnings"].append(
                    f"High correlation between '{col1}' and '{col2}': {corr:.3f}"
                )

        self.validation_results["passed"].append("Correlation validation completed")
        return True

    def generate_validation_report(self) -> dict:
        """Generate comprehensive validation report."""
        total_checks = (
            len(self.validation_results["passed"])
            + len(self.validation_results["warnings"])
            + len(self.validation_results["failed"])
        )

        report = {
            "validation_summary": {
                "total_checks": total_checks,
                "passed": len(self.validation_results["passed"]),
                "warnings": len(self.validation_results["warnings"]),
                "failed": len(self.validation_results["failed"]),
                "success_rate": (
                    len(self.validation_results["passed"]) / total_checks * 100
                    if total_checks > 0
                    else 0
                ),
            },
            "details": self.validation_results,
        }

        return report

    def validate_all(self, df: pd.DataFrame) -> bool:
        """Run all validation checks."""
        self.logger.info("Running comprehensive data validation...")

        validations = [
            self.validate_basic_structure(df),
            self.validate_data_types(df),
            self.validate_missing_values(df),
            self.validate_target_variable(df),
            self.validate_feature_ranges(df),
            self.validate_statistical_properties(df),
            self.validate_correlations(df),
        ]

        # All critical validations must pass
        critical_passed = all(validations[:5])  # First 5 are critical

        return critical_passed


def save_validation_report(
    report: dict, output_path: str = "data/interim/validation_report.yaml"
) -> None:
    """Save validation report to YAML file."""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        yaml.dump(report, f, default_flow_style=False, indent=2)

    logging.info(f"Validation report saved to {output_path}")


def run_validation(config_path: str = "ml/config.yaml") -> bool:
    """
    Main validation pipeline function.

    Args:
        config_path: Path to configuration file

    Returns:
        bool: True if validation passed, False otherwise
    """
    logger = logging.getLogger(__name__)

    try:
        # Load configuration
        config = load_config(config_path)
        logger.info("Configuration loaded successfully")

        # Load data
        interim_file = config["data"]["interim_file"]
        if not Path(interim_file).exists():
            logger.error(f"Data file not found: {interim_file}")
            return False

        df = pd.read_parquet(interim_file)
        logger.info(f"Loaded {len(df)} rows from {interim_file}")

        # Initialize validator
        validator = WineQualityDataValidator(config)

        # Run validation
        validation_passed = validator.validate_all(df)

        # Generate and save report
        report = validator.generate_validation_report()
        save_validation_report(report)

        # Log results
        summary = report["validation_summary"]
        logger.info("=== VALIDATION RESULTS ===")
        logger.info(f"Total checks: {summary['total_checks']}")
        logger.info(f"Passed: {summary['passed']}")
        logger.info(f"Warnings: {summary['warnings']}")
        logger.info(f"Failed: {summary['failed']}")
        logger.info(f"Success rate: {summary['success_rate']:.1f}%")

        if validation_passed:
            logger.info("✅ All critical validations passed")
        else:
            logger.error("❌ Critical validation failures detected")

            # Log failures
            for failure in validator.validation_results["failed"]:
                logger.error(f"  - {failure}")

        # Log warnings
        if validator.validation_results["warnings"]:
            logger.warning("Validation warnings:")
            for warning in validator.validation_results["warnings"]:
                logger.warning(f"  - {warning}")

        return validation_passed

    except Exception as e:
        logger.error(f"Validation failed: {e}")
        return False


if __name__ == "__main__":
    setup_logging()
    logger = logging.getLogger(__name__)

    logger.info("Starting Wine Quality Data Validation Pipeline")
    success = run_validation()

    if success:
        logger.info("✅ Data validation completed successfully")
    else:
        logger.error("❌ Data validation failed")
        exit(1)
