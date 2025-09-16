"""
Wine Quality Data Drift Detector

This module implements data drift detection for wine quality features.
It monitors the distribution of input features and detects when they deviate
significantly from the training data distribution.
"""

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional, Any

import numpy as np
import pandas as pd
from scipy import stats


class WineQualityDriftDetector:
    """
    Detects data drift in wine quality features using statistical tests.

    This class monitors wine features for distribution changes that could
    indicate model degradation or data quality issues.
    """

    def __init__(self, db_path: str = "data/monitoring/monitoring.db"):
        """
        Initialize the drift detector.

        Args:
            db_path: Path to the SQLite database for storing monitoring data
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # Wine quality feature configuration
        self.wine_features = [
            "fixed_acidity",
            "volatile_acidity",
            "citric_acid",
            "residual_sugar",
            "chlorides",
            "free_sulfur_dioxide",
            "total_sulfur_dioxide",
            "density",
            "pH",
            "sulphates",
            "alcohol",
        ]

        # Statistical test thresholds
        self.drift_threshold = 0.05  # p-value threshold for drift detection
        self.warning_threshold = 0.1  # p-value threshold for warnings

        self._init_database()

    def _init_database(self):
        """Initialize the monitoring database tables."""
        with sqlite3.connect(self.db_path) as conn:
            # Create drift detection results table
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS drift_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    feature_name TEXT NOT NULL,
                    drift_score REAL NOT NULL,
                    p_value REAL NOT NULL,
                    drift_detected BOOLEAN NOT NULL,
                    test_method TEXT NOT NULL,
                    sample_size INTEGER NOT NULL,
                    reference_mean REAL,
                    current_mean REAL,
                    reference_std REAL,
                    current_std REAL
                )
            """
            )

            # Create feature statistics table
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feature_statistics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    feature_name TEXT NOT NULL,
                    mean_value REAL NOT NULL,
                    std_value REAL NOT NULL,
                    min_value REAL NOT NULL,
                    max_value REAL NOT NULL,
                    q25 REAL NOT NULL,
                    q50 REAL NOT NULL,
                    q75 REAL NOT NULL,
                    sample_size INTEGER NOT NULL
                )
            """
            )

            # Create alerts table
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS drift_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    alert_type TEXT NOT NULL,
                    feature_name TEXT,
                    severity TEXT NOT NULL,
                    message TEXT NOT NULL,
                    metadata TEXT
                )
            """
            )

            conn.commit()

    def store_reference_data(self, reference_data: pd.DataFrame) -> None:
        """
        Store reference data statistics for future drift comparisons.

        Args:
            reference_data: DataFrame with wine quality features from training data
        """
        reference_stats = {}

        for feature in self.wine_features:
            if feature in reference_data.columns:
                stats_dict = {
                    "mean": float(reference_data[feature].mean()),
                    "std": float(reference_data[feature].std()),
                    "min": float(reference_data[feature].min()),
                    "max": float(reference_data[feature].max()),
                    "q25": float(reference_data[feature].quantile(0.25)),
                    "q50": float(reference_data[feature].quantile(0.50)),
                    "q75": float(reference_data[feature].quantile(0.75)),
                    "sample_size": len(reference_data),
                }
                reference_stats[feature] = stats_dict

                # Store in database
                with sqlite3.connect(self.db_path) as conn:
                    conn.execute(
                        """
                        INSERT INTO feature_statistics 
                        (feature_name, mean_value, std_value, min_value, max_value, 
                         q25, q50, q75, sample_size)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                        (
                            f"{feature}_reference",
                            stats_dict["mean"],
                            stats_dict["std"],
                            stats_dict["min"],
                            stats_dict["max"],
                            stats_dict["q25"],
                            stats_dict["q50"],
                            stats_dict["q75"],
                            stats_dict["sample_size"],
                        ),
                    )

        # Store reference statistics as JSON for quick access
        stats_file = self.db_path.parent / "reference_stats.json"
        with open(stats_file, "w") as f:
            json.dump(reference_stats, f, indent=2)

    def detect_drift(
        self, current_data: pd.DataFrame, reference_data: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """
        Detect data drift in wine quality features.

        Args:
            current_data: Current batch of wine quality data
            reference_data: Reference data (if None, loads from stored stats)

        Returns:
            Dictionary with drift detection results
        """
        drift_results = {
            "timestamp": datetime.now().isoformat(),
            "overall_drift_detected": False,
            "features_with_drift": [],
            "features_with_warnings": [],
            "drift_summary": {},
            "total_features_tested": 0,
            "alerts": [],
        }

        # Load reference statistics
        if reference_data is None:
            reference_stats = self._load_reference_stats()
            if not reference_stats:
                raise ValueError(
                    "No reference statistics found. Please store reference data first."
                )
        else:
            reference_stats = self._compute_stats(reference_data)

        # Test each feature for drift
        for feature in self.wine_features:
            if feature not in current_data.columns:
                continue

            current_values = current_data[feature].dropna()
            if len(current_values) < 10:  # Minimum sample size
                continue

            drift_results["total_features_tested"] += 1

            # Get reference statistics
            ref_stats = reference_stats.get(feature, {})
            if not ref_stats:
                continue

            # Perform statistical tests
            test_result = self._perform_drift_test(current_values, ref_stats, feature)

            # Store results
            drift_results["drift_summary"][feature] = test_result

            # Check for drift
            if test_result["p_value"] < self.drift_threshold:
                drift_results["features_with_drift"].append(feature)
                drift_results["overall_drift_detected"] = True

                # Create alert
                alert = {
                    "type": "DRIFT_DETECTED",
                    "feature": feature,
                    "severity": "HIGH",
                    "message": f"Significant drift detected in {feature} (p-value: {test_result['p_value']:.4f})",
                    "metadata": test_result,
                }
                drift_results["alerts"].append(alert)

            elif test_result["p_value"] < self.warning_threshold:
                drift_results["features_with_warnings"].append(feature)

                # Create warning
                alert = {
                    "type": "DRIFT_WARNING",
                    "feature": feature,
                    "severity": "MEDIUM",
                    "message": f"Potential drift in {feature} (p-value: {test_result['p_value']:.4f})",
                    "metadata": test_result,
                }
                drift_results["alerts"].append(alert)

            # Store in database
            self._store_drift_result(test_result)

        # Store alerts in database
        for alert in drift_results["alerts"]:
            self._store_alert(alert)

        return drift_results

    def _perform_drift_test(
        self, current_values: pd.Series, ref_stats: Dict, feature_name: str
    ) -> Dict[str, Any]:
        """Perform statistical drift test for a single feature."""
        current_stats = {
            "mean": float(current_values.mean()),
            "std": float(current_values.std()),
            "size": len(current_values),
        }

        # Kolmogorov-Smirnov test for distribution comparison
        # Generate reference sample from stored statistics
        np.random.seed(42)  # For reproducibility
        ref_sample = np.random.normal(
            ref_stats["mean"], ref_stats["std"], min(1000, current_stats["size"])
        )

        # Perform KS test
        ks_statistic, p_value = stats.ks_2samp(current_values, ref_sample)

        # Additional tests
        # T-test for mean difference
        t_stat, t_p_value = stats.ttest_1samp(current_values, ref_stats["mean"])

        result = {
            "feature_name": feature_name,
            "timestamp": datetime.now().isoformat(),
            "test_method": "kolmogorov_smirnov",
            "ks_statistic": float(ks_statistic),
            "p_value": float(p_value),
            "t_statistic": float(t_stat),
            "t_p_value": float(t_p_value),
            "drift_detected": p_value < self.drift_threshold,
            "sample_size": current_stats["size"],
            "reference_mean": ref_stats["mean"],
            "current_mean": current_stats["mean"],
            "reference_std": ref_stats["std"],
            "current_std": current_stats["std"],
            "mean_shift": abs(current_stats["mean"] - ref_stats["mean"]),
            "std_ratio": (
                current_stats["std"] / ref_stats["std"] if ref_stats["std"] > 0 else 0
            ),
        }

        return result

    def _compute_stats(self, data: pd.DataFrame) -> Dict[str, Dict]:
        """Compute statistics for each feature."""
        stats_dict = {}
        for feature in self.wine_features:
            if feature in data.columns:
                values = data[feature].dropna()
                if len(values) > 0:
                    stats_dict[feature] = {
                        "mean": float(values.mean()),
                        "std": float(values.std()),
                        "min": float(values.min()),
                        "max": float(values.max()),
                        "q25": float(values.quantile(0.25)),
                        "q50": float(values.quantile(0.50)),
                        "q75": float(values.quantile(0.75)),
                        "sample_size": len(values),
                    }
        return stats_dict

    def _load_reference_stats(self) -> Dict[str, Dict]:
        """Load reference statistics from file."""
        stats_file = self.db_path.parent / "reference_stats.json"
        if stats_file.exists():
            with open(stats_file, "r") as f:
                return json.load(f)
        return {}

    def _store_drift_result(self, result: Dict[str, Any]) -> None:
        """Store drift detection result in database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO drift_results 
                (feature_name, drift_score, p_value, drift_detected, test_method,
                 sample_size, reference_mean, current_mean, reference_std, current_std)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    result["feature_name"],
                    result["ks_statistic"],
                    result["p_value"],
                    result["drift_detected"],
                    result["test_method"],
                    result["sample_size"],
                    result["reference_mean"],
                    result["current_mean"],
                    result["reference_std"],
                    result["current_std"],
                ),
            )

    def _store_alert(self, alert: Dict[str, Any]) -> None:
        """Store alert in database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO drift_alerts 
                (alert_type, feature_name, severity, message, metadata)
                VALUES (?, ?, ?, ?, ?)
            """,
                (
                    alert["type"],
                    alert.get("feature"),
                    alert["severity"],
                    alert["message"],
                    json.dumps(alert.get("metadata", {})),
                ),
            )

    def get_drift_history(self, days: int = 30) -> pd.DataFrame:
        """Get drift detection history for the last N days."""
        cutoff_date = datetime.now() - timedelta(days=days)

        with sqlite3.connect(self.db_path) as conn:
            query = """
                SELECT * FROM drift_results 
                WHERE timestamp >= ? 
                ORDER BY timestamp DESC
            """
            return pd.read_sql_query(query, conn, params=(cutoff_date,))

    def get_alerts(self, days: int = 7, severity: Optional[str] = None) -> pd.DataFrame:
        """Get recent alerts."""
        cutoff_date = datetime.now() - timedelta(days=days)

        query = "SELECT * FROM drift_alerts WHERE timestamp >= ?"
        params = [cutoff_date]

        if severity:
            query += " AND severity = ?"
            params.append(severity)

        query += " ORDER BY timestamp DESC"

        with sqlite3.connect(self.db_path) as conn:
            return pd.read_sql_query(query, conn, params=params)

    def clear_old_data(self, days: int = 90) -> None:
        """Clear monitoring data older than specified days."""
        cutoff_date = datetime.now() - timedelta(days=days)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "DELETE FROM drift_results WHERE timestamp < ?", (cutoff_date,)
            )
            conn.execute(
                "DELETE FROM feature_statistics WHERE timestamp < ?", (cutoff_date,)
            )
            conn.execute("DELETE FROM drift_alerts WHERE timestamp < ?", (cutoff_date,))
            conn.commit()


# Example usage and testing functions
def test_drift_detector():
    """Test the drift detector with sample wine data."""
    import numpy as np

    # Create sample reference data
    np.random.seed(42)
    n_samples = 1000

    reference_data = pd.DataFrame(
        {
            "fixed_acidity": np.random.normal(8.0, 1.5, n_samples),
            "volatile_acidity": np.random.normal(0.5, 0.2, n_samples),
            "citric_acid": np.random.normal(0.3, 0.3, n_samples),
            "residual_sugar": np.random.lognormal(1.0, 0.8, n_samples),
            "chlorides": np.random.normal(0.08, 0.03, n_samples),
            "free_sulfur_dioxide": np.random.normal(30, 10, n_samples),
            "total_sulfur_dioxide": np.random.normal(120, 40, n_samples),
            "density": np.random.normal(0.996, 0.003, n_samples),
            "pH": np.random.normal(3.3, 0.2, n_samples),
            "sulphates": np.random.normal(0.6, 0.2, n_samples),
            "alcohol": np.random.normal(10.5, 1.2, n_samples),
        }
    )

    # Create current data with slight drift
    current_data = pd.DataFrame(
        {
            "fixed_acidity": np.random.normal(8.2, 1.5, 100),  # Slight mean shift
            "volatile_acidity": np.random.normal(0.5, 0.25, 100),  # Increased variance
            "citric_acid": np.random.normal(0.3, 0.3, 100),
            "residual_sugar": np.random.lognormal(1.0, 0.8, 100),
            "chlorides": np.random.normal(0.08, 0.03, 100),
            "free_sulfur_dioxide": np.random.normal(30, 10, 100),
            "total_sulfur_dioxide": np.random.normal(120, 40, 100),
            "density": np.random.normal(0.996, 0.003, 100),
            "pH": np.random.normal(3.3, 0.2, 100),
            "sulphates": np.random.normal(0.6, 0.2, 100),
            "alcohol": np.random.normal(10.5, 1.2, 100),
        }
    )

    # Initialize detector
    detector = WineQualityDriftDetector()

    # Store reference data
    detector.store_reference_data(reference_data)

    # Detect drift
    results = detector.detect_drift(current_data)

    print("Drift Detection Results:")
    print(f"Overall drift detected: {results['overall_drift_detected']}")
    print(f"Features with drift: {results['features_with_drift']}")
    print(f"Features with warnings: {results['features_with_warnings']}")

    return results


if __name__ == "__main__":
    # Run test
    test_results = test_drift_detector()
