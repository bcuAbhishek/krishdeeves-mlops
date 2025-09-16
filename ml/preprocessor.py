"""
Wine Quality Preprocessing Module

This module contains the WineQualityPreprocessor class that handles feature engineering,
scaling, and preprocessing for wine quality prediction models.
"""

import logging
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer
from typing import Optional, List
import joblib
from pathlib import Path


class WineQualityPreprocessor(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible preprocessor for wine quality data.

    This preprocessor handles:
    - Missing value imputation
    - Feature engineering for wine quality
    - Data scaling and normalization
    - Outlier detection and handling
    """

    def __init__(
        self,
        scaling_method: str = "standard",
        missing_value_strategy: str = "median",
        create_engineered_features: bool = True,
        handle_outliers: bool = True,
        outlier_method: str = "iqr",
        outlier_threshold: float = 3.0,
    ):
        """
        Initialize the preprocessor.

        Args:
            scaling_method: Method for scaling features ("standard", "minmax", "robust")
            missing_value_strategy: Strategy for handling missing values ("mean", "median", "drop")
            create_engineered_features: Whether to create domain-specific features
            handle_outliers: Whether to detect and handle outliers
            outlier_method: Method for outlier detection ("iqr", "zscore")
            outlier_threshold: Threshold for outlier detection
        """
        self.scaling_method = scaling_method
        self.missing_value_strategy = missing_value_strategy
        self.create_engineered_features = create_engineered_features
        self.handle_outliers = handle_outliers
        self.outlier_method = outlier_method
        self.outlier_threshold = outlier_threshold

        # Components (initialized during fit)
        self.imputer = None
        self.scaler = None
        self.feature_names_in_ = None
        self.feature_names_out_ = None
        self.outlier_bounds_ = {}

        self.logger = logging.getLogger(__name__)

    def _create_wine_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Create domain-specific features for wine quality prediction.

        Args:
            X: Input features DataFrame

        Returns:
            DataFrame with additional engineered features
        """
        X_eng = X.copy()

        # 1. Acidity Balance Features
        if "fixed acidity" in X.columns and "volatile acidity" in X.columns:
            # Ratio of fixed to volatile acidity (higher is generally better)
            X_eng["acidity_balance"] = X["fixed acidity"] / (
                X["volatile acidity"] + 0.001
            )

            # Total acidity
            X_eng["total_acidity"] = X["fixed acidity"] + X["volatile acidity"]

            # Acidity difference
            X_eng["acidity_difference"] = X["fixed acidity"] - X["volatile acidity"]

        # 2. Sulfur Dioxide Features
        if "free sulfur dioxide" in X.columns and "total sulfur dioxide" in X.columns:
            # Free sulfur dioxide ratio (important for wine preservation)
            X_eng["free_sulfur_ratio"] = X["free sulfur dioxide"] / (
                X["total sulfur dioxide"] + 0.001
            )

            # Bound sulfur dioxide
            X_eng["bound_sulfur_dioxide"] = (
                X["total sulfur dioxide"] - X["free sulfur dioxide"]
            )

            # Sulfur dioxide efficiency
            X_eng["sulfur_efficiency"] = X["free sulfur dioxide"] / (
                X_eng["bound_sulfur_dioxide"] + 0.001
            )

        # 3. Alcohol and Sugar Interaction
        if "alcohol" in X.columns and "residual sugar" in X.columns:
            # Alcohol to sugar ratio (fermentation efficiency indicator)
            X_eng["alcohol_sugar_ratio"] = X["alcohol"] / (X["residual sugar"] + 0.001)

            # Alcohol sugar interaction
            X_eng["alcohol_sugar_interaction"] = X["alcohol"] * X["residual sugar"]

        # 4. Density and Alcohol Relationship
        if "density" in X.columns and "alcohol" in X.columns:
            # Density-alcohol ratio (should be negatively correlated)
            X_eng["density_alcohol_ratio"] = X["density"] / (X["alcohol"] + 0.001)

            # Alcohol strength indicator
            X_eng["alcohol_strength"] = X["alcohol"] / X["density"]

        # 5. pH and Acidity Consistency
        if "pH" in X.columns and "fixed acidity" in X.columns:
            # pH-acidity consistency (lower pH should mean higher acidity)
            X_eng["ph_acidity_consistency"] = X["fixed acidity"] / (X["pH"] + 0.001)

            # pH-acidity balance
            X_eng["ph_acidity_balance"] = X["pH"] * X["fixed acidity"]

        # 6. Wine Quality Indicators
        if "sulphates" in X.columns and "alcohol" in X.columns:
            # Sulphate-alcohol interaction (both important for quality)
            X_eng["sulphate_alcohol_interaction"] = X["sulphates"] * X["alcohol"]

        if "citric acid" in X.columns and "volatile acidity" in X.columns:
            # Citric to volatile acid ratio (citric acid adds freshness)
            X_eng["citric_volatile_ratio"] = X["citric acid"] / (
                X["volatile acidity"] + 0.001
            )

        # 7. Salt and Mineral Content
        if "chlorides" in X.columns and "sulphates" in X.columns:
            # Total mineral content
            X_eng["total_minerals"] = X["chlorides"] + X["sulphates"]

            # Chloride to sulphate ratio
            X_eng["chloride_sulphate_ratio"] = X["chlorides"] / (X["sulphates"] + 0.001)

        # 8. Preservation Quality Index
        if all(col in X.columns for col in ["free sulfur dioxide", "pH", "alcohol"]):
            # Combined preservation factors
            X_eng["preservation_index"] = (
                X["free sulfur dioxide"] * X["alcohol"] / (X["pH"] + 0.001)
            )

        # 9. Fermentation Quality Indicators
        if all(col in X.columns for col in ["alcohol", "residual sugar", "density"]):
            # Fermentation completion indicator
            X_eng["fermentation_completion"] = X["alcohol"] / (
                X["residual sugar"] + X["density"]
            )

        # 10. Wine Style Indicators
        if all(col in X.columns for col in ["alcohol", "residual sugar"]):
            # Dry wine indicator (low sugar, higher alcohol)
            X_eng["dry_wine_indicator"] = X["alcohol"] / (X["residual sugar"] + 1)

        self.logger.info(
            f"Created {len(X_eng.columns) - len(X.columns)} engineered features"
        )

        return X_eng

    def _detect_outliers(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Detect and handle outliers in the dataset.

        Args:
            X: Input features DataFrame

        Returns:
            DataFrame with outliers handled
        """
        X_clean = X.copy()

        for column in X.select_dtypes(include=[np.number]).columns:
            if self.outlier_method == "iqr":
                Q1 = X[column].quantile(0.25)
                Q3 = X[column].quantile(0.75)
                IQR = Q3 - Q1

                lower_bound = Q1 - self.outlier_threshold * IQR
                upper_bound = Q3 + self.outlier_threshold * IQR

                # Store bounds for future use
                self.outlier_bounds_[column] = (lower_bound, upper_bound)

                # Cap outliers
                X_clean[column] = X_clean[column].clip(lower_bound, upper_bound)

            elif self.outlier_method == "zscore":
                mean_val = X[column].mean()
                std_val = X[column].std()

                lower_bound = mean_val - self.outlier_threshold * std_val
                upper_bound = mean_val + self.outlier_threshold * std_val

                # Store bounds for future use
                self.outlier_bounds_[column] = (lower_bound, upper_bound)

                # Cap outliers
                X_clean[column] = X_clean[column].clip(lower_bound, upper_bound)

        return X_clean

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        """
        Fit the preprocessor to the training data.

        Args:
            X: Training features
            y: Training target (optional, not used)

        Returns:
            self
        """
        self.logger.info("Fitting wine quality preprocessor...")

        # Store feature names
        self.feature_names_in_ = list(X.columns)

        # Create engineered features
        if self.create_engineered_features:
            X_eng = self._create_wine_features(X)
        else:
            X_eng = X.copy()

        # Handle outliers
        if self.handle_outliers:
            X_eng = self._detect_outliers(X_eng)

        # Initialize and fit imputer
        if self.missing_value_strategy in ["mean", "median"]:
            self.imputer = SimpleImputer(strategy=self.missing_value_strategy)
            self.imputer.fit(X_eng)

        # Initialize and fit scaler
        if self.scaling_method == "standard":
            self.scaler = StandardScaler()
        elif self.scaling_method == "minmax":
            self.scaler = MinMaxScaler()
        elif self.scaling_method == "robust":
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown scaling method: {self.scaling_method}")

        # Fit scaler on imputed data
        if self.imputer:
            X_imputed = self.imputer.transform(X_eng)
            X_imputed = pd.DataFrame(
                X_imputed, columns=X_eng.columns, index=X_eng.index
            )
        else:
            X_imputed = X_eng

        self.scaler.fit(X_imputed)

        # Store output feature names
        self.feature_names_out_ = list(X_imputed.columns)

        self.logger.info(
            f"Preprocessor fitted on {len(X)} samples with {len(self.feature_names_out_)} features"
        )

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the input data using fitted preprocessor.

        Args:
            X: Input features to transform

        Returns:
            Transformed features DataFrame
        """
        # Create engineered features
        if self.create_engineered_features:
            X_eng = self._create_wine_features(X)
        else:
            X_eng = X.copy()

        # Apply outlier bounds if available
        if self.handle_outliers and self.outlier_bounds_:
            for column, (lower_bound, upper_bound) in self.outlier_bounds_.items():
                if column in X_eng.columns:
                    X_eng[column] = X_eng[column].clip(lower_bound, upper_bound)

        # Apply imputation
        if self.imputer:
            X_imputed = self.imputer.transform(X_eng)
            X_imputed = pd.DataFrame(
                X_imputed, columns=X_eng.columns, index=X_eng.index
            )
        else:
            X_imputed = X_eng

        # Apply scaling
        X_scaled = self.scaler.transform(X_imputed)
        X_scaled = pd.DataFrame(
            X_scaled, columns=X_imputed.columns, index=X_imputed.index
        )

        return X_scaled

    def fit_transform(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None
    ) -> pd.DataFrame:
        """
        Fit the preprocessor and transform the data in one step.

        Args:
            X: Input features
            y: Target variable (optional, not used)

        Returns:
            Transformed features DataFrame
        """
        return self.fit(X, y).transform(X)

    def get_feature_names_out(self) -> List[str]:
        """Get output feature names after transformation."""
        if self.feature_names_out_ is None:
            raise ValueError("Preprocessor has not been fitted yet.")
        return self.feature_names_out_

    def save(self, filepath: str) -> None:
        """Save the fitted preprocessor to disk."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, filepath)
        self.logger.info(f"Preprocessor saved to {filepath}")

    @classmethod
    def load(cls, filepath: str):
        """Load a fitted preprocessor from disk."""
        return joblib.load(filepath)

    def get_preprocessing_info(self) -> dict:
        """Get information about the preprocessing configuration."""
        return {
            "scaling_method": self.scaling_method,
            "missing_value_strategy": self.missing_value_strategy,
            "create_engineered_features": self.create_engineered_features,
            "handle_outliers": self.handle_outliers,
            "outlier_method": self.outlier_method,
            "outlier_threshold": self.outlier_threshold,
            "input_features": (
                len(self.feature_names_in_) if self.feature_names_in_ else 0
            ),
            "output_features": (
                len(self.feature_names_out_) if self.feature_names_out_ else 0
            ),
            "feature_names_in": self.feature_names_in_,
            "feature_names_out": self.feature_names_out_,
        }
