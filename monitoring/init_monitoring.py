"""
Wine Quality Monitoring Initialization

This module initializes the monitoring infrastructure for the wine quality MLOps pipeline.
It sets up databases, creates initial configurations, and prepares the monitoring system.
"""

import json
import sqlite3
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, Any

# Use absolute imports to avoid package issues in Airflow
try:
    from drift_detector import WineQualityDriftDetector
    from monitoring_service import WineQualityMonitoringService
except ImportError:
    # Fallback for when module is imported as package
    from .drift_detector import WineQualityDriftDetector
    from .monitoring_service import WineQualityMonitoringService


def initialize_monitoring_infrastructure() -> Dict[str, Any]:
    """
    Initialize the complete monitoring infrastructure.

    Returns:
        Dictionary with initialization results
    """
    print("🍷 Initializing Wine Quality Monitoring Infrastructure...")

    results = {
        "timestamp": datetime.now().isoformat(),
        "initialization_status": "success",
        "components_initialized": [],
        "errors": [],
        "configuration": {},
    }

    try:
        # 1. Create monitoring directories
        monitoring_dirs = [
            "data/monitoring",
            "data/monitoring/alerts",
            "data/monitoring/reports",
            "data/monitoring/backups",
            "data/monitoring/monitoring_summaries",
        ]

        for dir_path in monitoring_dirs:
            Path(dir_path).mkdir(parents=True, exist_ok=True)
            print(f"  ✓ Created directory: {dir_path}")

        results["components_initialized"].append("directories")

        # 2. Initialize drift detector
        print("  📊 Initializing drift detector...")
        drift_detector = WineQualityDriftDetector()
        results["components_initialized"].append("drift_detector")

        # 3. Initialize monitoring service
        print("  🔍 Initializing monitoring service...")
        monitoring_service = WineQualityMonitoringService()
        results["components_initialized"].append("monitoring_service")

        # 4. Create sample reference data for testing
        print("  🧪 Creating sample reference data...")
        sample_reference_data = create_sample_reference_data()

        # Store reference data in drift detector
        drift_detector.store_reference_data(sample_reference_data)
        results["components_initialized"].append("reference_data")

        # 5. Create monitoring configuration
        print("  ⚙️ Setting up monitoring configuration...")
        config = create_monitoring_config()
        results["configuration"] = config
        results["components_initialized"].append("configuration")

        # 6. Test the monitoring system
        print("  🧪 Testing monitoring system...")
        test_results = test_monitoring_system(drift_detector, monitoring_service)
        results["test_results"] = test_results
        results["components_initialized"].append("system_tests")

        # 7. Create initial alerts configuration
        print("  🚨 Setting up alerts system...")
        setup_alerts_system()
        results["components_initialized"].append("alerts_system")

        print("✅ Wine Quality Monitoring Infrastructure initialized successfully!")

    except Exception as e:
        results["initialization_status"] = "failed"
        results["errors"].append(str(e))
        print(f"❌ Initialization failed: {e}")

    return results


def create_sample_reference_data() -> pd.DataFrame:
    """Create sample reference data for wine quality monitoring."""
    import numpy as np

    # Set seed for reproducibility
    np.random.seed(42)

    # Generate wine feature data based on typical ranges
    n_samples = 1000

    reference_data = pd.DataFrame(
        {
            # Acidity features (g/L)
            "fixed_acidity": np.random.normal(8.0, 1.5, n_samples),
            "volatile_acidity": np.random.gamma(
                2, 0.25, n_samples
            ),  # Gamma for positive skew
            "citric_acid": np.random.exponential(
                0.3, n_samples
            ),  # Exponential for wine citric acid
            # Sugar and minerals
            "residual_sugar": np.random.lognormal(
                1.0, 0.8, n_samples
            ),  # Log-normal for sugar
            "chlorides": np.random.gamma(2, 0.04, n_samples),  # Gamma for chlorides
            # Sulfur compounds (mg/L)
            "free_sulfur_dioxide": np.random.gamma(3, 10, n_samples),
            "total_sulfur_dioxide": np.random.gamma(4, 30, n_samples),
            # Physical properties
            "density": np.random.normal(0.996, 0.003, n_samples),
            "pH": np.random.normal(3.3, 0.2, n_samples),
            # Chemical additives
            "sulphates": np.random.gamma(3, 0.2, n_samples),
            "alcohol": np.random.normal(10.5, 1.2, n_samples),
        }
    )

    # Ensure realistic ranges
    reference_data["fixed_acidity"] = np.clip(
        reference_data["fixed_acidity"], 4.0, 16.0
    )
    reference_data["volatile_acidity"] = np.clip(
        reference_data["volatile_acidity"], 0.1, 1.6
    )
    reference_data["citric_acid"] = np.clip(reference_data["citric_acid"], 0.0, 1.0)
    reference_data["residual_sugar"] = np.clip(
        reference_data["residual_sugar"], 0.9, 15.0
    )
    reference_data["chlorides"] = np.clip(reference_data["chlorides"], 0.01, 0.6)
    reference_data["free_sulfur_dioxide"] = np.clip(
        reference_data["free_sulfur_dioxide"], 1, 72
    )
    reference_data["total_sulfur_dioxide"] = np.clip(
        reference_data["total_sulfur_dioxide"], 6, 290
    )
    reference_data["density"] = np.clip(reference_data["density"], 0.99, 1.004)
    reference_data["pH"] = np.clip(reference_data["pH"], 2.7, 4.0)
    reference_data["sulphates"] = np.clip(reference_data["sulphates"], 0.3, 2.0)
    reference_data["alcohol"] = np.clip(reference_data["alcohol"], 8.4, 14.9)

    # Add quality scores (target variable for reference)
    # Quality is correlated with several features
    quality_score = (
        5.5
        + 0.2 * (reference_data["alcohol"] - 10.5)
        + -2.0 * (reference_data["volatile_acidity"] - 0.5)
        + 0.5 * (reference_data["citric_acid"] - 0.3)
        + -0.3 * (reference_data["chlorides"] - 0.08) * 10
        + np.random.normal(0, 0.5, n_samples)  # Add noise
    )

    reference_data["quality"] = np.clip(np.round(quality_score), 3, 9).astype(int)

    return reference_data


def create_monitoring_config() -> Dict[str, Any]:
    """Create comprehensive monitoring configuration."""
    config = {
        "wine_quality_monitoring": {
            "version": "1.0.0",
            "created_at": datetime.now().isoformat(),
            "drift_detection": {
                "enabled": True,
                "statistical_tests": ["kolmogorov_smirnov", "t_test"],
                "significance_threshold": 0.05,
                "warning_threshold": 0.1,
                "minimum_sample_size": 10,
                "check_frequency_hours": 6,
                "features_to_monitor": [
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
            },
            "data_quality": {
                "enabled": True,
                "missing_value_threshold": 0.1,
                "outlier_detection_method": "iqr",
                "outlier_threshold": 0.1,
                "correlation_monitoring": True,
                "high_correlation_threshold": 0.95,
                "feature_ranges": {
                    "fixed_acidity": [4.0, 16.0],
                    "volatile_acidity": [0.1, 1.6],
                    "citric_acid": [0.0, 1.0],
                    "residual_sugar": [0.9, 15.0],
                    "chlorides": [0.01, 0.6],
                    "free_sulfur_dioxide": [1, 72],
                    "total_sulfur_dioxide": [6, 290],
                    "density": [0.99, 1.004],
                    "pH": [2.7, 4.0],
                    "sulphates": [0.3, 2.0],
                    "alcohol": [8.4, 14.9],
                },
            },
            "model_performance": {
                "enabled": True,
                "metrics_to_track": ["mae", "mse", "rmse", "r2", "mape"],
                "performance_degradation_threshold": 0.15,
                "evaluation_frequency_hours": 12,
                "minimum_evaluation_samples": 50,
            },
            "alerts": {
                "enabled": True,
                "notification_channels": ["database", "log_file"],
                "severity_levels": ["low", "medium", "high", "critical"],
                "alert_retention_days": 30,
                "escalation_rules": {"high": "immediate", "critical": "immediate"},
            },
            "system_health": {
                "enabled": True,
                "metrics": ["api_response_time", "prediction_throughput", "error_rate"],
                "health_check_interval_minutes": 5,
                "service_timeout_seconds": 30,
            },
        }
    }

    # Save configuration to file
    config_path = Path("data/monitoring/monitoring_config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    print(f"  ✓ Configuration saved to: {config_path}")
    return config


def test_monitoring_system(
    drift_detector: WineQualityDriftDetector,
    monitoring_service: WineQualityMonitoringService,
) -> Dict[str, Any]:
    """Test the monitoring system with sample data."""
    import numpy as np

    test_results = {
        "drift_detection_test": {},
        "data_quality_test": {},
        "monitoring_service_test": {},
        "database_test": {},
    }

    # Create test data with slight drift
    np.random.seed(123)  # Different seed for test data
    test_data = pd.DataFrame(
        {
            "fixed_acidity": np.random.normal(8.2, 1.5, 50),  # Slight mean shift
            "volatile_acidity": np.random.normal(0.5, 0.25, 50),  # Increased variance
            "citric_acid": np.random.normal(0.3, 0.3, 50),
            "residual_sugar": np.random.lognormal(1.0, 0.8, 50),
            "chlorides": np.random.normal(0.08, 0.03, 50),
            "free_sulfur_dioxide": np.random.normal(30, 10, 50),
            "total_sulfur_dioxide": np.random.normal(120, 40, 50),
            "density": np.random.normal(0.996, 0.003, 50),
            "pH": np.random.normal(3.3, 0.2, 50),
            "sulphates": np.random.normal(0.6, 0.2, 50),
            "alcohol": np.random.normal(10.5, 1.2, 50),
        }
    )

    try:
        # Test drift detection
        drift_results = drift_detector.detect_drift(test_data)
        test_results["drift_detection_test"] = {
            "status": "success",
            "features_tested": drift_results["total_features_tested"],
            "drift_detected": drift_results["overall_drift_detected"],
            "alerts_generated": len(drift_results["alerts"]),
        }

        # Test data quality
        quality_results = monitoring_service.check_data_quality(
            test_data, "test_batch_001"
        )
        test_results["data_quality_test"] = {
            "status": "success",
            "quality_score": quality_results["quality_score"],
            "issues_found": len(quality_results["quality_issues"]),
            "checks_passed": quality_results["passed_checks"],
        }

        # Test comprehensive monitoring
        monitoring_results = monitoring_service.run_comprehensive_monitoring(
            test_data, model_version="test_v1.0"
        )
        test_results["monitoring_service_test"] = {
            "status": "success",
            "recommendations": len(monitoring_results["recommendations"]),
            "total_alerts": len(monitoring_results["alerts"]),
        }

        # Test database connectivity
        with sqlite3.connect("data/monitoring/monitoring.db") as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM drift_results")
            drift_count = cursor.fetchone()[0]
            test_results["database_test"] = {
                "status": "success",
                "drift_records": drift_count,
            }

    except Exception as e:
        test_results["error"] = str(e)

    return test_results


def setup_alerts_system() -> None:
    """Set up the alerts system with initial configuration."""
    alerts_config = {
        "alert_rules": {
            "data_drift": {
                "enabled": True,
                "threshold": 0.05,
                "severity": "high",
                "notification_channels": ["database", "log"],
            },
            "data_quality": {
                "enabled": True,
                "quality_threshold": 0.8,
                "severity": "medium",
                "notification_channels": ["database", "log"],
            },
            "model_performance": {
                "enabled": True,
                "degradation_threshold": 0.15,
                "severity": "high",
                "notification_channels": ["database", "log"],
            },
        },
        "notification_settings": {
            "database": {"enabled": True, "table_name": "drift_alerts"},
            "log_file": {
                "enabled": True,
                "log_path": "data/monitoring/alerts/monitoring_alerts.log",
            },
        },
    }

    # Create alerts configuration file
    alerts_config_path = Path("data/monitoring/alerts/alerts_config.json")
    alerts_config_path.parent.mkdir(parents=True, exist_ok=True)

    with open(alerts_config_path, "w") as f:
        json.dump(alerts_config, f, indent=2)

    # Create initial log file
    log_file_path = Path("data/monitoring/alerts/monitoring_alerts.log")
    with open(log_file_path, "w") as f:
        f.write("# Wine Quality Monitoring Alerts Log\n")
        f.write(f"# Initialized at: {datetime.now().isoformat()}\n\n")


def create_monitoring_report() -> Dict[str, Any]:
    """Create an initial monitoring report."""
    report = {
        "wine_quality_monitoring_initialization": {
            "timestamp": datetime.now().isoformat(),
            "version": "1.0.0",
            "status": "initialized",
            "components": {
                "drift_detector": "active",
                "monitoring_service": "active",
                "alerts_system": "configured",
                "database": "initialized",
            },
            "next_steps": [
                "Load production training data as reference",
                "Configure API integration for real-time monitoring",
                "Set up automated model retraining triggers",
                "Implement dashboard visualizations",
            ],
        }
    }

    # Save report
    report_path = Path("data/monitoring/reports/initialization_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    """Run monitoring initialization."""
    print("🍷 Starting Wine Quality Monitoring Initialization...\n")

    # Initialize monitoring infrastructure
    init_results = initialize_monitoring_infrastructure()

    # Create initialization report
    report = create_monitoring_report()

    # Print summary
    print("\n📋 Initialization Summary:")
    print(f"Status: {init_results['initialization_status']}")
    print(f"Components initialized: {len(init_results['components_initialized'])}")

    if init_results["errors"]:
        print(f"Errors encountered: {len(init_results['errors'])}")
        for error in init_results["errors"]:
            print(f"  - {error}")

    print("\n🎯 Monitoring system is ready for wine quality MLOps!")
    print("Next: Run 'task up' to start all services.")
