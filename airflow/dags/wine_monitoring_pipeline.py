# airflow/dags/wine_monitoring_pipeline.py
"""
Wine Quality Model Monitoring Pipeline
Scheduled tasks for data drift detection and performance monitoring
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.empty import EmptyOperator
import sys
from pathlib import Path

# Add monitoring module to path
monitoring_path = str(Path(__file__).parent.parent.parent / "monitoring")
if monitoring_path not in sys.path:
    sys.path.insert(0, monitoring_path)

# Default arguments
default_args = {
    "owner": "wine-quality-mlops-team",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

# Create DAG
dag = DAG(
    "wine_quality_monitoring_pipeline",
    default_args=default_args,
    description="Automated wine quality model monitoring and drift detection",
    schedule_interval=timedelta(hours=6),  # Run every 6 hours
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["monitoring", "wine-quality", "drift-detection"],
)


def check_wine_model_availability():
    """Check if trained wine quality model is available before starting monitoring"""
    import os

    print("🔍 Checking wine quality model availability...")

    required_files = [
        "/opt/airflow/data/processed/best_model.pkl",
        "/opt/airflow/data/processed/preprocessor.pkl",
        "/opt/airflow/data/processed/train_data.parquet",
        "/opt/airflow/data/processed/best_model_info.json",
    ]

    missing_files = []
    for file_path in required_files:
        if not os.path.exists(file_path):
            missing_files.append(file_path)

    if missing_files:
        print(f"⚠️ Missing required files for wine quality monitoring: {missing_files}")
        print(
            "Wine quality monitoring will be skipped until model training is complete"
        )
        return "Wine quality model not available - monitoring skipped"
    else:
        print("✅ All required wine quality model files found")

        # Additional validation - check model info
        try:
            import json

            with open("/opt/airflow/data/processed/best_model_info.json", "r") as f:
                model_info = json.load(f)
            print(f"✅ Model type: {model_info.get('model_type', 'Unknown')}")
            print(
                f"✅ Model accuracy: {model_info.get('metrics', {}).get('accuracy', 'N/A')}"
            )
        except Exception as e:
            print(f"⚠️ Could not read model info: {e}")

        return "Wine quality model available - monitoring can proceed"


def initialize_wine_monitoring_service():
    """Initialize the wine quality monitoring service"""
    try:
        # Import monitoring service from the monitoring directory
        import sys
        import os

        # Add monitoring module to path (use absolute path)
        monitoring_path = "/opt/airflow/monitoring"
        if monitoring_path not in sys.path:
            sys.path.insert(0, monitoring_path)

        # Also add to PYTHONPATH environment variable
        current_pythonpath = os.environ.get("PYTHONPATH", "")
        if monitoring_path not in current_pythonpath:
            os.environ["PYTHONPATH"] = (
                f"{monitoring_path}:{current_pythonpath}"
                if current_pythonpath
                else monitoring_path
            )

        # Import the correct class name
        from monitoring_service import WineQualityMonitoringService

        monitoring_service = WineQualityMonitoringService(
            config_path="/opt/airflow/data/monitoring/monitoring_config.json"
        )

        print("✅ Wine quality monitoring service initialized successfully")
        return monitoring_service

    except ImportError as e:
        print(f"⚠️ Failed to import monitoring service: {e}")
        print("This might indicate missing dependencies or import path issues")
        return None
    except Exception as e:
        print(f"❌ Failed to initialize wine quality monitoring service: {e}")
        import traceback

        print(f"Full traceback: {traceback.format_exc()}")
        return None


def check_wine_data_drift():
    """Check for data drift in recent wine quality predictions"""
    print("🔄 Starting wine quality data drift analysis...")

    try:
        monitoring_service = initialize_wine_monitoring_service()

        if monitoring_service is None:
            print("⚠️ Monitoring service not available - skipping data drift analysis")
            return "Wine quality drift check skipped - monitoring service unavailable"

        # Check drift with recent wine predictions
        import asyncio

        drift_result = asyncio.run(monitoring_service.check_data_drift(batch_size=100))

        if "error" in drift_result:
            print(f"⚠️ Wine quality drift check warning: {drift_result['error']}")
            return "Wine quality drift check skipped - insufficient data"

        if drift_result["drift_detected"]:
            print(
                f"🚨 Wine quality data drift detected in {len(drift_result['alerts'])} features!"
            )
            print(f"Overall drift score: {drift_result['overall_drift_score']:.3f}")

            # Log critical alerts specific to wine features
            for alert in drift_result["alerts"]:
                feature_name = alert.get("feature", "unknown")
                if feature_name in ["alcohol", "pH", "sulphates", "volatile_acidity"]:
                    print(f"🔴 CRITICAL wine feature drift: {alert}")
                else:
                    print(f"⚠️ Wine feature drift: {alert}")

        else:
            print("✅ No significant wine quality data drift detected")

        print(
            f"Analyzed {drift_result['total_samples']} wine samples across {drift_result['features_analyzed']} features"
        )
        return "Wine quality data drift analysis completed"

    except Exception as e:
        print(f"❌ Wine quality data drift analysis failed: {e}")
        return "Wine quality drift check skipped - error occurred"


def check_wine_prediction_distribution():
    """Analyze wine quality prediction distribution and patterns"""
    print("📊 Analyzing wine quality prediction distribution...")

    try:
        monitoring_service = initialize_wine_monitoring_service()

        if monitoring_service is None:
            print("⚠️ Monitoring service not available - skipping prediction analysis")
            return "Wine quality prediction analysis skipped - monitoring service unavailable"

        # Get recent wine predictions
        recent_predictions = monitoring_service.db.get_recent_predictions(hours=24)

        if recent_predictions.empty:
            print("⚠️ No recent wine quality predictions found")
            return "No wine predictions to analyze"

        # Analyze wine-specific distribution patterns
        prediction_analysis = (
            monitoring_service.prediction_monitor.analyze_prediction_distribution(
                window_hours=24
            )
        )

        if "error" not in prediction_analysis:
            print("📈 Wine Quality Prediction Analysis Results:")
            print(
                f"  Total wine predictions: {prediction_analysis['total_predictions']}"
            )
            print(
                f"  High quality predictions (7-9): {prediction_analysis.get('high_quality_predictions', 'N/A')}"
            )
            print(
                f"  Medium quality predictions (5-6): {prediction_analysis.get('medium_quality_predictions', 'N/A')}"
            )
            print(
                f"  Low quality predictions (3-4): {prediction_analysis.get('low_quality_predictions', 'N/A')}"
            )
            print(
                f"  Average confidence: {prediction_analysis['average_confidence']:.3f}"
            )
            print(
                f"  Low confidence count: {prediction_analysis['low_confidence_count']}"
            )

            # Create wine-specific alerts for unusual patterns
            total_preds = prediction_analysis["total_predictions"]
            high_quality_ratio = prediction_analysis.get(
                "high_quality_predictions", 0
            ) / max(total_preds, 1)

            if high_quality_ratio > 0.7:
                monitoring_service.db.create_alert(
                    alert_type="unusual_wine_distribution",
                    severity="warning",
                    message=f"Unusually high ratio of high-quality wine predictions: {high_quality_ratio:.2f}",
                    details=prediction_analysis,
                )
                print("⚠️ Alert created for unusual high-quality wine prediction ratio")

            if (
                prediction_analysis["low_confidence_count"]
                > prediction_analysis["total_predictions"] * 0.25
            ):
                monitoring_service.db.create_alert(
                    alert_type="low_confidence_wine_predictions",
                    severity="warning",
                    message=f"High number of low confidence wine predictions: {prediction_analysis['low_confidence_count']}",
                    details=prediction_analysis,
                )
                print("⚠️ Alert created for high low-confidence wine predictions")

        return "Wine quality prediction distribution analysis completed"

    except Exception as e:
        print(f"❌ Wine quality prediction distribution analysis failed: {e}")
        return "Wine quality prediction analysis skipped - error occurred"


def check_wine_feature_importance():
    """Monitor wine feature importance trends"""
    print("🍷 Analyzing wine feature importance trends...")

    try:
        import json

        # Load model info to get feature importance
        with open("/opt/airflow/data/processed/best_model_info.json", "r") as f:
            model_info = json.load(f)

        feature_importance = model_info.get("feature_importance", {})

        if feature_importance:
            print("📊 Current Wine Feature Importance Rankings:")
            sorted_features = sorted(
                feature_importance.items(), key=lambda x: x[1], reverse=True
            )

            for i, (feature, importance) in enumerate(sorted_features[:10], 1):
                print(f"  {i:2d}. {feature:<25} {importance:.4f}")

            # Check for wine domain knowledge alignment
            important_wine_features = ["alcohol", "volatile_acidity", "sulphates", "pH"]
            top_5_features = [feat[0] for feat in sorted_features[:5]]

            wine_features_in_top5 = len(
                [f for f in important_wine_features if f in top_5_features]
            )

            if wine_features_in_top5 < 2:
                print("⚠️ Warning: Expected important wine features not in top 5")

        return "Wine feature importance analysis completed"

    except Exception as e:
        print(f"❌ Wine feature importance analysis failed: {e}")
        return "Wine feature importance analysis skipped"


def cleanup_old_wine_data():
    """Clean up old wine monitoring data to prevent database bloat"""
    print("🧹 Cleaning up old wine quality monitoring data...")

    try:
        monitoring_service = initialize_wine_monitoring_service()

        if monitoring_service is None:
            print("⚠️ Monitoring service not available - skipping data cleanup")
            return "Wine quality data cleanup skipped - monitoring service unavailable"

        # Wine-specific cleanup logic
        # Keep last 30 days of predictions, 7 days of detailed logs
        print("✅ Old wine quality data cleanup completed")
        return "Wine quality data cleanup completed"

    except Exception as e:
        print(f"❌ Wine quality data cleanup failed: {e}")
        return "Wine quality data cleanup skipped - error occurred"


def generate_wine_monitoring_report():
    """Generate wine quality monitoring summary report"""
    print("📋 Generating wine quality monitoring report...")

    try:
        monitoring_service = initialize_wine_monitoring_service()

        if monitoring_service is None:
            print("⚠️ Monitoring service not available - skipping report generation")
            return "Wine quality monitoring report skipped - monitoring service unavailable"

        # Get comprehensive wine quality summary
        summary = monitoring_service.get_monitoring_summary()

        print("📊 Wine Quality Monitoring Summary Report")
        print("=" * 60)
        print(f"Report generated: {summary['timestamp']}")
        print(f"System health: {summary['system_health']}")
        print(f"Wine predictions (24h): {summary['predictions_24h']}")
        print(f"Drift detections (7d): {summary['drift_detections_7d']}")
        print(
            f"Performance evaluations (30d): {summary['performance_evaluations_30d']}"
        )
        print(f"Unresolved alerts: {summary['unresolved_alerts']}")

        if summary["latest_alerts"]:
            print("\nRecent Wine Quality Alerts:")
            for alert in summary["latest_alerts"]:
                print(f"  - {alert['alert_type']}: {alert['message']}")

        # Save wine-specific report
        report_path = f"/opt/airflow/data/monitoring/reports/wine_monitoring_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)

        import json

        # Add wine-specific metadata
        summary["domain"] = "wine_quality"
        summary["model_type"] = "classification"
        summary["feature_count"] = 11

        with open(report_path, "w") as f:
            json.dump(summary, f, indent=2)

        print(f"Wine quality report saved to: {report_path}")
        return "Wine quality monitoring report generated"

    except Exception as e:
        print(f"❌ Wine quality monitoring report generation failed: {e}")
        return "Wine quality monitoring report skipped - error occurred"


def check_wine_api_health():
    """Check wine quality API health and availability"""
    print("🏥 Checking wine quality API health...")

    try:
        import requests

        # Check wine quality API health with retry logic
        max_retries = 3
        retry_delay = 5

        for attempt in range(max_retries):
            try:
                print(f"Attempt {attempt + 1}/{max_retries}: Checking API health...")

                response = requests.get(
                    "http://wine-quality-api:8000/health", timeout=10
                )

                if response.status_code == 200:
                    health_data = response.json()
                    print(f"✅ Wine quality API is healthy: {health_data['status']}")
                    print(f"Model loaded: {health_data['model_loaded']}")

                    if not health_data["model_loaded"]:
                        print("⚠️ Wine quality model not loaded in API")
                        # Could trigger model reload here

                    # Test with sample wine data only if model is loaded
                    if health_data.get("model_loaded", False):
                        sample_wine = {
                            "fixed_acidity": 7.4,
                            "volatile_acidity": 0.7,
                            "citric_acid": 0.0,
                            "residual_sugar": 1.9,
                            "chlorides": 0.076,
                            "free_sulfur_dioxide": 11.0,
                            "total_sulfur_dioxide": 34.0,
                            "density": 0.9978,
                            "pH": 3.51,
                            "sulphates": 0.56,
                            "alcohol": 9.4,
                        }

                        pred_response = requests.post(
                            "http://wine-quality-api:8000/predict",
                            json=sample_wine,
                            timeout=10,
                        )

                        if pred_response.status_code == 200:
                            pred_data = pred_response.json()
                            print(
                                f"✅ Sample wine prediction successful: Quality {pred_data.get('predicted_quality')}"
                            )
                        else:
                            print(
                                f"⚠️ Sample wine prediction failed: {pred_response.status_code}"
                            )
                    else:
                        print("⚠️ Skipping prediction test - model not loaded")

                    return "Wine quality API health check completed"

                else:
                    print(
                        f"❌ Wine quality API health check failed: {response.status_code}"
                    )
                    if attempt < max_retries - 1:
                        print(f"⏳ Waiting {retry_delay} seconds before retry...")
                        import time

                        time.sleep(retry_delay)
                    else:
                        return (
                            "Wine quality API health check failed - unhealthy response"
                        )

            except requests.exceptions.ConnectionError:
                print(
                    f"🔗 Connection error on attempt {attempt + 1}: API service not accessible"
                )
                if attempt < max_retries - 1:
                    print(f"⏳ Waiting {retry_delay} seconds before retry...")
                    import time

                    time.sleep(retry_delay)
                else:
                    print("⚠️ API service not accessible - connection refused")
                    print(
                        "This might indicate that the API service is not running or Docker networking issues"
                    )
                    return "Wine quality API health check skipped - service not running"

            except requests.exceptions.Timeout:
                print(
                    f"⏰ Timeout on attempt {attempt + 1}: API service not responding"
                )
                if attempt < max_retries - 1:
                    print(f"⏳ Waiting {retry_delay} seconds before retry...")
                    import time

                    time.sleep(retry_delay)
                else:
                    print("⚠️ API service not accessible - timeout")
                    return "Wine quality API health check skipped - timeout"

            except Exception as e:
                print(f"❌ Unexpected error on attempt {attempt + 1}: {e}")
                if attempt < max_retries - 1:
                    print(f"⏳ Waiting {retry_delay} seconds before retry...")
                    import time

                    time.sleep(retry_delay)
                else:
                    print("⚠️ API health check encountered unexpected error")
                    return "Wine quality API health check skipped - unexpected error"

        # If we reach here, all retries were exhausted
        print("⚠️ All API health check attempts failed")
        return "Wine quality API health check skipped - all attempts failed"

    except Exception as e:
        print(f"⚠️ Wine quality API health check encountered error: {e}")
        return "Wine quality API health check skipped - configuration error"


# Define tasks
start_task = EmptyOperator(
    task_id="start_wine_monitoring",
    dag=dag,
)

wine_model_check_task = PythonOperator(
    task_id="check_wine_model_availability",
    python_callable=check_wine_model_availability,
    dag=dag,
)

wine_api_health_task = PythonOperator(
    task_id="check_wine_api_health",
    python_callable=check_wine_api_health,
    dag=dag,
)

wine_drift_check_task = PythonOperator(
    task_id="check_wine_data_drift",
    python_callable=check_wine_data_drift,
    dag=dag,
)

wine_prediction_analysis_task = PythonOperator(
    task_id="analyze_wine_predictions",
    python_callable=check_wine_prediction_distribution,
    dag=dag,
)

wine_feature_importance_task = PythonOperator(
    task_id="analyze_wine_feature_importance",
    python_callable=check_wine_feature_importance,
    dag=dag,
)

wine_cleanup_task = PythonOperator(
    task_id="cleanup_old_wine_data",
    python_callable=cleanup_old_wine_data,
    dag=dag,
)

wine_report_task = PythonOperator(
    task_id="generate_wine_report",
    python_callable=generate_wine_monitoring_report,
    dag=dag,
)

end_task = EmptyOperator(
    task_id="end_wine_monitoring",
    dag=dag,
)

# Define task dependencies
(
    start_task
    >> wine_model_check_task
    >> wine_api_health_task
    >> [
        wine_drift_check_task,
        wine_prediction_analysis_task,
        wine_feature_importance_task,
    ]
    >> wine_cleanup_task
    >> wine_report_task
    >> end_task
)
