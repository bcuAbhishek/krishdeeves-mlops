"""
Wine Quality Monitoring Service

This module provides a comprehensive monitoring service for the wine quality MLOps pipeline.
It coordinates data drift detection, model performance monitoring, and alert management.
"""

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any

import pandas as pd

# Use absolute import instead of relative import to avoid package issues
try:
    from drift_detector import WineQualityDriftDetector
except ImportError:
    # Try alternative import path
    import sys
    import os

    current_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, current_dir)
    from drift_detector import WineQualityDriftDetector


class WineQualityMonitoringService:
    """
    Main monitoring service for wine quality MLOps pipeline.

    This service orchestrates all monitoring activities including:
    - Data drift detection
    - Model performance tracking
    - Alert management
    - Monitoring dashboard data
    """

    def __init__(self, config_path: str = "data/monitoring/monitoring_config.json"):
        """
        Initialize the monitoring service.

        Args:
            config_path: Path to monitoring configuration file
        """
        self.config_path = Path(config_path)
        self.config_path.parent.mkdir(parents=True, exist_ok=True)

        # Initialize components
        self.drift_detector = WineQualityDriftDetector()
        self.db_path = Path("data/monitoring/monitoring.db")

        # Load or create configuration
        self.config = self._load_or_create_config()

        # Initialize database
        self._init_monitoring_database()

    def _load_or_create_config(self) -> Dict[str, Any]:
        """Load monitoring configuration or create default."""
        default_config = {
            "monitoring": {
                "drift_detection": {
                    "enabled": True,
                    "threshold": 0.05,
                    "warning_threshold": 0.1,
                    "check_interval_hours": 6,
                    "min_samples": 10,
                },
                "performance_tracking": {
                    "enabled": True,
                    "metrics": ["mae", "rmse", "r2"],
                    "degradation_threshold": 0.15,
                    "check_interval_hours": 12,
                },
                "alerts": {
                    "enabled": True,
                    "channels": ["database", "log"],
                    "retention_days": 30,
                },
                "data_quality": {
                    "enabled": True,
                    "missing_value_threshold": 0.1,
                    "outlier_detection": True,
                    "feature_correlation_monitoring": True,
                },
            },
            "wine_features": [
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
            ],
            "quality_ranges": {"min": 3, "max": 9, "normal_range": [4, 8]},
        }

        if self.config_path.exists():
            with open(self.config_path, "r") as f:
                config = json.load(f)
        else:
            config = default_config
            with open(self.config_path, "w") as f:
                json.dump(config, f, indent=2)

        return config

    def _init_monitoring_database(self):
        """Initialize additional monitoring tables."""
        with sqlite3.connect(self.db_path) as conn:
            # Model performance tracking table
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS model_performance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    model_version TEXT,
                    metric_name TEXT NOT NULL,
                    metric_value REAL NOT NULL,
                    sample_size INTEGER,
                    data_period_start DATETIME,
                    data_period_end DATETIME,
                    metadata TEXT
                )
            """
            )

            # Prediction logs table
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    prediction_id TEXT UNIQUE,
                    model_version TEXT,
                    input_features TEXT NOT NULL,
                    predicted_quality REAL NOT NULL,
                    actual_quality REAL,
                    prediction_confidence REAL,
                    processing_time_ms REAL
                )
            """
            )

            # Data quality metrics table
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS data_quality_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    batch_id TEXT,
                    metric_name TEXT NOT NULL,
                    metric_value REAL NOT NULL,
                    feature_name TEXT,
                    threshold_value REAL,
                    is_violation BOOLEAN DEFAULT FALSE
                )
            """
            )

            # System health metrics table
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS system_health (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    service_name TEXT NOT NULL,
                    metric_name TEXT NOT NULL,
                    metric_value REAL NOT NULL,
                    status TEXT NOT NULL,
                    metadata TEXT
                )
            """
            )

            conn.commit()

    def log_prediction(self, prediction_data: Dict[str, Any]) -> None:
        """
        Log a prediction for monitoring and analysis.

        Args:
            prediction_data: Dictionary containing prediction details
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO prediction_logs 
                (prediction_id, model_version, input_features, predicted_quality, 
                 actual_quality, prediction_confidence, processing_time_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    prediction_data.get("prediction_id"),
                    prediction_data.get("model_version"),
                    json.dumps(prediction_data.get("input_features", {})),
                    prediction_data.get("predicted_quality"),
                    prediction_data.get("actual_quality"),
                    prediction_data.get("prediction_confidence"),
                    prediction_data.get("processing_time_ms"),
                ),
            )

    def track_model_performance(
        self,
        metrics: Dict[str, float],
        model_version: str = None,
        sample_size: int = None,
    ) -> None:
        """
        Track model performance metrics.

        Args:
            metrics: Dictionary of metric names and values
            model_version: Version of the model being tracked
            sample_size: Number of samples used for evaluation
        """
        with sqlite3.connect(self.db_path) as conn:
            for metric_name, metric_value in metrics.items():
                conn.execute(
                    """
                    INSERT INTO model_performance 
                    (model_version, metric_name, metric_value, sample_size)
                    VALUES (?, ?, ?, ?)
                """,
                    (model_version, metric_name, metric_value, sample_size),
                )

    def check_data_quality(
        self, data: pd.DataFrame, batch_id: str = None
    ) -> Dict[str, Any]:
        """
        Perform comprehensive data quality checks.

        Args:
            data: DataFrame to check
            batch_id: Identifier for this data batch

        Returns:
            Dictionary with data quality results
        """
        if batch_id is None:
            batch_id = f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        quality_report = {
            "batch_id": batch_id,
            "timestamp": datetime.now().isoformat(),
            "total_rows": len(data),
            "quality_issues": [],
            "metrics": {},
            "passed_checks": 0,
            "total_checks": 0,
        }

        wine_features = self.config["wine_features"]

        # Check for missing values
        for feature in wine_features:
            if feature in data.columns:
                missing_pct = data[feature].isnull().sum() / len(data)
                threshold = self.config["monitoring"]["data_quality"][
                    "missing_value_threshold"
                ]

                quality_report["metrics"][f"{feature}_missing_pct"] = missing_pct
                quality_report["total_checks"] += 1

                if missing_pct > threshold:
                    quality_report["quality_issues"].append(
                        {
                            "type": "missing_values",
                            "feature": feature,
                            "severity": "high" if missing_pct > 0.2 else "medium",
                            "value": missing_pct,
                            "threshold": threshold,
                        }
                    )
                else:
                    quality_report["passed_checks"] += 1

                # Store metric in database
                self._store_data_quality_metric(
                    batch_id,
                    "missing_values_pct",
                    missing_pct,
                    feature,
                    threshold,
                    missing_pct > threshold,
                )

        # Check for outliers using IQR method
        if self.config["monitoring"]["data_quality"]["outlier_detection"]:
            for feature in wine_features:
                if feature in data.columns and data[feature].dtype in [
                    "float64",
                    "int64",
                ]:
                    Q1 = data[feature].quantile(0.25)
                    Q3 = data[feature].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR

                    outliers = (
                        (data[feature] < lower_bound) | (data[feature] > upper_bound)
                    ).sum()
                    outlier_pct = outliers / len(data)

                    quality_report["metrics"][f"{feature}_outlier_pct"] = outlier_pct
                    quality_report["total_checks"] += 1

                    if outlier_pct > 0.1:  # More than 10% outliers
                        quality_report["quality_issues"].append(
                            {
                                "type": "outliers",
                                "feature": feature,
                                "severity": "medium",
                                "value": outlier_pct,
                                "count": outliers,
                            }
                        )
                    else:
                        quality_report["passed_checks"] += 1

                    # Store metric
                    self._store_data_quality_metric(
                        batch_id,
                        "outlier_pct",
                        outlier_pct,
                        feature,
                        0.1,
                        outlier_pct > 0.1,
                    )

        # Check feature correlations for stability
        if (
            self.config["monitoring"]["data_quality"]["feature_correlation_monitoring"]
            and len(data) > 50
        ):

            numeric_features = [
                f
                for f in wine_features
                if f in data.columns and data[f].dtype in ["float64", "int64"]
            ]

            if len(numeric_features) > 1:
                correlation_matrix = data[numeric_features].corr()

                # Check for extremely high correlations (potential multicollinearity)
                high_corr_pairs = []
                for i in range(len(correlation_matrix.columns)):
                    for j in range(i + 1, len(correlation_matrix.columns)):
                        corr_value = abs(correlation_matrix.iloc[i, j])
                        if corr_value > 0.95:  # Very high correlation
                            high_corr_pairs.append(
                                {
                                    "feature1": correlation_matrix.columns[i],
                                    "feature2": correlation_matrix.columns[j],
                                    "correlation": corr_value,
                                }
                            )

                if high_corr_pairs:
                    quality_report["quality_issues"].append(
                        {
                            "type": "high_correlation",
                            "severity": "low",
                            "pairs": high_corr_pairs,
                        }
                    )

        # Calculate overall quality score
        if quality_report["total_checks"] > 0:
            quality_report["quality_score"] = (
                quality_report["passed_checks"] / quality_report["total_checks"]
            )
        else:
            quality_report["quality_score"] = 1.0

        return quality_report

    def _store_data_quality_metric(
        self,
        batch_id: str,
        metric_name: str,
        metric_value: float,
        feature_name: str = None,
        threshold_value: float = None,
        is_violation: bool = False,
    ) -> None:
        """Store data quality metric in database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO data_quality_metrics 
                (batch_id, metric_name, metric_value, feature_name, 
                 threshold_value, is_violation)
                VALUES (?, ?, ?, ?, ?, ?)
            """,
                (
                    batch_id,
                    metric_name,
                    metric_value,
                    feature_name,
                    threshold_value,
                    is_violation,
                ),
            )

    def run_comprehensive_monitoring(
        self, current_data: pd.DataFrame, model_version: str = None
    ) -> Dict[str, Any]:
        """
        Run comprehensive monitoring including drift detection and data quality.

        Args:
            current_data: Current batch of wine quality data
            model_version: Version of the model being monitored

        Returns:
            Comprehensive monitoring report
        """
        monitoring_report = {
            "timestamp": datetime.now().isoformat(),
            "model_version": model_version,
            "data_summary": {
                "total_samples": len(current_data),
                "features_monitored": len(self.config["wine_features"]),
                "monitoring_period": "real_time",
            },
            "drift_detection": {},
            "data_quality": {},
            "alerts": [],
            "recommendations": [],
        }

        try:
            # 1. Data Quality Assessment
            if self.config["monitoring"]["data_quality"]["enabled"]:
                quality_report = self.check_data_quality(current_data)
                monitoring_report["data_quality"] = quality_report

                # Add quality-based alerts
                for issue in quality_report["quality_issues"]:
                    if issue["severity"] == "high":
                        monitoring_report["alerts"].append(
                            {
                                "type": "DATA_QUALITY",
                                "severity": "HIGH",
                                "message": f"Data quality issue in {issue.get('feature', 'dataset')}: {issue['type']}",
                                "details": issue,
                            }
                        )

            # 2. Drift Detection
            if self.config["monitoring"]["drift_detection"]["enabled"]:
                drift_report = self.drift_detector.detect_drift(current_data)
                monitoring_report["drift_detection"] = drift_report

                # Merge drift alerts
                monitoring_report["alerts"].extend(drift_report.get("alerts", []))

            # 3. Generate Recommendations
            monitoring_report["recommendations"] = self._generate_recommendations(
                monitoring_report
            )

            # 4. Store monitoring summary
            self._store_monitoring_summary(monitoring_report)

        except Exception as e:
            monitoring_report["error"] = str(e)
            monitoring_report["status"] = "failed"

        return monitoring_report

    def _generate_recommendations(self, monitoring_report: Dict[str, Any]) -> list:
        """Generate actionable recommendations based on monitoring results."""
        recommendations = []

        # Data quality recommendations
        if "data_quality" in monitoring_report:
            quality_score = monitoring_report["data_quality"].get("quality_score", 1.0)
            if quality_score < 0.8:
                recommendations.append(
                    {
                        "type": "data_quality",
                        "priority": "high",
                        "message": "Data quality is below acceptable threshold",
                        "action": "Review data preprocessing pipeline and validate data sources",
                    }
                )

        # Drift recommendations
        if "drift_detection" in monitoring_report:
            if monitoring_report["drift_detection"].get("overall_drift_detected"):
                recommendations.append(
                    {
                        "type": "model_retraining",
                        "priority": "high",
                        "message": "Significant data drift detected",
                        "action": "Consider retraining the model with recent data",
                    }
                )
            elif monitoring_report["drift_detection"].get("features_with_warnings"):
                recommendations.append(
                    {
                        "type": "monitoring",
                        "priority": "medium",
                        "message": "Potential drift detected in some features",
                        "action": "Monitor closely and collect more data for validation",
                    }
                )

        return recommendations

    def _store_monitoring_summary(self, report: Dict[str, Any]) -> None:
        """Store monitoring summary for dashboard and analysis."""
        summary_file = (
            self.db_path.parent
            / "monitoring_summaries"
            / f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        summary_file.parent.mkdir(exist_ok=True)

        with open(summary_file, "w") as f:
            json.dump(report, f, indent=2)

    def get_monitoring_dashboard_data(self, days: int = 7) -> Dict[str, Any]:
        """Get data for monitoring dashboard."""
        dashboard_data = {
            "period": f"last_{days}_days",
            "generated_at": datetime.now().isoformat(),
            "model_performance": {},
            "data_quality_trends": {},
            "drift_history": {},
            "recent_alerts": {},
            "system_health": {},
        }

        cutoff_date = datetime.now() - timedelta(days=days)

        with sqlite3.connect(self.db_path) as conn:
            # Model performance trends
            perf_query = """
                SELECT metric_name, AVG(metric_value) as avg_value, 
                       COUNT(*) as measurements,
                       DATE(timestamp) as date
                FROM model_performance 
                WHERE timestamp >= ?
                GROUP BY metric_name, DATE(timestamp)
                ORDER BY date DESC
            """
            dashboard_data["model_performance"] = pd.read_sql_query(
                perf_query, conn, params=(cutoff_date,)
            ).to_dict("records")

            # Data quality trends
            quality_query = """
                SELECT metric_name, AVG(metric_value) as avg_value,
                       SUM(CASE WHEN is_violation THEN 1 ELSE 0 END) as violations,
                       DATE(timestamp) as date
                FROM data_quality_metrics 
                WHERE timestamp >= ?
                GROUP BY metric_name, DATE(timestamp)
                ORDER BY date DESC
            """
            dashboard_data["data_quality_trends"] = pd.read_sql_query(
                quality_query, conn, params=(cutoff_date,)
            ).to_dict("records")

            # Recent alerts
            alerts_query = """
                SELECT alert_type, severity, COUNT(*) as count,
                       MAX(timestamp) as latest_alert
                FROM drift_alerts 
                WHERE timestamp >= ?
                GROUP BY alert_type, severity
                ORDER BY latest_alert DESC
            """
            dashboard_data["recent_alerts"] = pd.read_sql_query(
                alerts_query, conn, params=(cutoff_date,)
            ).to_dict("records")

        # Drift history from drift detector
        drift_history = self.drift_detector.get_drift_history(days)
        dashboard_data["drift_history"] = (
            drift_history.to_dict("records") if not drift_history.empty else []
        )

        return dashboard_data

    def cleanup_old_data(self, days: int = 90) -> None:
        """Clean up old monitoring data."""
        cutoff_date = datetime.now() - timedelta(days=days)

        with sqlite3.connect(self.db_path) as conn:
            # Clean up old records
            tables = [
                "model_performance",
                "prediction_logs",
                "data_quality_metrics",
                "system_health",
            ]

            for table in tables:
                conn.execute(f"DELETE FROM {table} WHERE timestamp < ?", (cutoff_date,))

            conn.commit()

        # Clean up drift detector data
        self.drift_detector.clear_old_data(days)

        # Clean up summary files
        summary_dir = self.db_path.parent / "monitoring_summaries"
        if summary_dir.exists():
            for file_path in summary_dir.glob("*.json"):
                if file_path.stat().st_mtime < cutoff_date.timestamp():
                    file_path.unlink()


# Example usage and testing
def test_monitoring_service():
    """Test the monitoring service with sample data."""
    import numpy as np

    # Create sample wine data
    np.random.seed(42)
    sample_data = pd.DataFrame(
        {
            "fixed_acidity": np.random.normal(8.0, 1.5, 100),
            "volatile_acidity": np.random.normal(0.5, 0.2, 100),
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

    # Initialize monitoring service
    service = WineQualityMonitoringService()

    # Run comprehensive monitoring
    report = service.run_comprehensive_monitoring(
        sample_data, model_version="wine_quality_v1.0"
    )

    print("Monitoring Report Summary:")
    print(
        f"Data Quality Score: {report.get('data_quality', {}).get('quality_score', 'N/A')}"
    )
    print(
        f"Drift Detected: {report.get('drift_detection', {}).get('overall_drift_detected', 'N/A')}"
    )
    print(f"Total Alerts: {len(report.get('alerts', []))}")
    print(f"Recommendations: {len(report.get('recommendations', []))}")

    return report


if __name__ == "__main__":
    # Run test
    test_report = test_monitoring_service()
