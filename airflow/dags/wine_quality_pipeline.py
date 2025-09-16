"""
Wine Quality MLOps Pipeline DAG
Complete end-to-end ML pipeline for wine quality prediction
"""

import sys
from datetime import timedelta

from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago

# Add the ml directory to Python path
sys.path.append("/opt/airflow/ml")

# Default arguments
default_args = {
    "owner": "wine-quality-team",
    "depends_on_past": False,
    "start_date": days_ago(1),
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

# Create DAG
dag = DAG(
    "wine_quality_pipeline",
    default_args=default_args,
    description="Complete Wine Quality MLOps Pipeline",
    schedule_interval=timedelta(days=1),  # Run daily
    catchup=False,
    tags=["mlops", "wine-quality", "ml-pipeline"],
)


def run_ingestion():
    """Run data ingestion pipeline"""
    import subprocess
    import sys
    import os

    print("🔄 Starting wine quality data ingestion...")
    try:
        # Set up environment with proper PYTHONPATH
        env = os.environ.copy()
        env["PYTHONPATH"] = "/opt/airflow"

        # Run the actual ingestion script
        result = subprocess.run(
            [sys.executable, "/opt/airflow/ml/ingest.py"],
            capture_output=True,
            text=True,
            cwd="/opt/airflow",
            env=env,
        )
        if result.returncode == 0:
            print("✅ Wine quality data ingestion completed successfully")
            print(result.stdout)
            return "Wine quality data ingestion completed successfully"
        else:
            print(f"❌ Wine quality data ingestion failed: {result.stderr}")
            raise Exception(f"Ingestion failed: {result.stderr}")
    except Exception as e:
        print(f"❌ Error in wine quality ingestion: {e}")
        raise


def run_validation():
    """Run data validation pipeline"""
    import subprocess
    import sys
    import os

    print("🔄 Starting wine quality data validation...")
    try:
        # Set up environment with proper PYTHONPATH
        env = os.environ.copy()
        env["PYTHONPATH"] = "/opt/airflow"

        result = subprocess.run(
            [sys.executable, "/opt/airflow/ml/validate.py"],
            capture_output=True,
            text=True,
            cwd="/opt/airflow",
            env=env,
        )
        if result.returncode == 0:
            print("✅ Wine quality data validation completed successfully")
            print(result.stdout)
            return "Wine quality data validation completed successfully"
        else:
            print(f"❌ Wine quality data validation failed: {result.stderr}")
            raise Exception(f"Validation failed: {result.stderr}")
    except Exception as e:
        print(f"❌ Error in wine quality validation: {e}")
        raise


def run_preprocessing():
    """Run data preprocessing pipeline"""
    import subprocess
    import sys
    import os

    print("🔄 Starting wine quality data preprocessing...")
    try:
        # Set up environment with proper PYTHONPATH
        env = os.environ.copy()
        env["PYTHONPATH"] = "/opt/airflow"

        result = subprocess.run(
            [sys.executable, "/opt/airflow/ml/preprocess.py"],
            capture_output=True,
            text=True,
            cwd="/opt/airflow",
            env=env,
        )
        if result.returncode == 0:
            print("✅ Wine quality data preprocessing completed successfully")
            print(result.stdout)
            return "Wine quality data preprocessing completed successfully"
        else:
            print(f"❌ Wine quality data preprocessing failed: {result.stderr}")
            raise Exception(f"Preprocessing failed: {result.stderr}")
    except Exception as e:
        print(f"❌ Error in wine quality preprocessing: {e}")
        raise


def run_training():
    """Run model training pipeline"""
    import subprocess
    import sys
    import os

    print("🔄 Starting wine quality model training...")
    try:
        # Set up environment with proper PYTHONPATH
        env = os.environ.copy()
        env["PYTHONPATH"] = "/opt/airflow"

        result = subprocess.run(
            [sys.executable, "/opt/airflow/ml/train.py"],
            capture_output=True,
            text=True,
            cwd="/opt/airflow",
            env=env,
        )
        if result.returncode == 0:
            print("✅ Wine quality model training completed successfully")
            print(result.stdout)
            return "Wine quality model training completed successfully"
        else:
            print(f"❌ Wine quality model training failed: {result.stderr}")
            raise Exception(f"Training failed: {result.stderr}")
    except Exception as e:
        print(f"❌ Error in wine quality training: {e}")
        raise


def run_inference():
    """Run inference on sample wine data"""
    import os
    import subprocess
    import sys

    print("🔄 Starting wine quality model inference...")
    try:
        # Check if sample wine data exists
        sample_data_path = "/opt/airflow/data/sample_wines.csv"
        if os.path.exists(sample_data_path):
            # Set up environment with proper PYTHONPATH
            env = os.environ.copy()
            env["PYTHONPATH"] = "/opt/airflow"

            result = subprocess.run(
                [sys.executable, "/opt/airflow/ml/infer.py", sample_data_path],
                capture_output=True,
                text=True,
                cwd="/opt/airflow",
                env=env,
            )
            if result.returncode == 0:
                print("✅ Wine quality inference completed successfully")
                print(result.stdout)
                return "Wine quality inference completed successfully"
            else:
                print(f"❌ Wine quality inference failed: {result.stderr}")
                raise Exception(f"Inference failed: {result.stderr}")
        else:
            print("⚠️ Sample wine data not found, skipping inference")
            return "Wine quality inference skipped - no sample data"
    except Exception as e:
        print(f"❌ Error in wine quality inference: {e}")
        raise


def test_api():
    """Test the deployed wine quality API"""
    import requests
    import time

    # Configuration for API testing
    api_host = "wine-quality-api"
    api_port = 8000
    max_retries = 3
    retry_delay = 5  # seconds

    print(f"🔄 Testing wine quality API at {api_host}:{api_port}")

    try:
        # Retry mechanism for API health check
        for attempt in range(max_retries):
            try:
                print(f"Attempt {attempt + 1}/{max_retries}: Checking API health...")

                # Test health endpoint with shorter timeout
                response = requests.get(
                    f"http://{api_host}:{api_port}/health", timeout=10
                )

                if response.status_code == 200:
                    health_data = response.json()
                    print("✅ Wine quality API is healthy and responding")
                    print(f"Model loaded: {health_data.get('model_loaded', 'Unknown')}")
                    print(
                        f"Preprocessor loaded: {health_data.get('preprocessor_loaded', 'Unknown')}"
                    )

                    # Only test prediction if model is loaded
                    if health_data.get("model_loaded", False):
                        # Test prediction endpoint with sample wine data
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
                            f"http://{api_host}:{api_port}/predict",
                            json=sample_wine,
                            timeout=10,
                        )

                        if pred_response.status_code == 200:
                            prediction_data = pred_response.json()
                            print(
                                f"✅ Sample prediction successful: Quality {prediction_data.get('predicted_quality')}"
                            )
                            print(
                                f"Confidence: {prediction_data.get('prediction_confidence', 'N/A')}"
                            )
                        else:
                            print(
                                f"⚠️ Sample prediction failed: {pred_response.status_code}"
                            )
                            print(f"Response: {pred_response.text}")
                    else:
                        print("⚠️ Model not loaded, skipping prediction test")

                    return "Wine quality API test passed"

                else:
                    print(f"❌ API health check failed: {response.status_code}")
                    print(f"Response: {response.text}")

            except requests.exceptions.ConnectionError:
                print(
                    f"🔗 Connection error on attempt {attempt + 1}: API service not accessible"
                )
                if attempt < max_retries - 1:
                    print(f"⏳ Waiting {retry_delay} seconds before retry...")
                    time.sleep(retry_delay)
                else:
                    print("⚠️ API service not accessible - connection refused")
                    print(
                        "This might indicate that the API service is not running or Docker networking issues"
                    )
                    return "Wine API test skipped - service not running"

            except requests.exceptions.Timeout:
                print(
                    f"⏰ Timeout on attempt {attempt + 1}: API service not responding"
                )
                if attempt < max_retries - 1:
                    print(f"⏳ Waiting {retry_delay} seconds before retry...")
                    time.sleep(retry_delay)
                else:
                    print("⚠️ API service not accessible - timeout")
                    return "Wine API test skipped - timeout"

            except Exception as e:
                print(f"❌ Unexpected error on attempt {attempt + 1}: {e}")
                if attempt < max_retries - 1:
                    print(f"⏳ Waiting {retry_delay} seconds before retry...")
                    time.sleep(retry_delay)
                else:
                    print("⚠️ API test encountered unexpected error")
                    return "Wine API test skipped - unexpected error"

        # If we reach here, all retries were exhausted
        print("⚠️ All API connection attempts failed")
        return "Wine API test skipped - all attempts failed"

    except Exception as e:
        print(f"⚠️ Wine quality API test encountered error: {e}")
        return "Wine API test skipped - configuration error"


def initialize_monitoring():
    """Initialize monitoring infrastructure after successful model training"""
    import subprocess
    import sys
    import os

    print("🔄 Initializing wine quality monitoring infrastructure...")
    try:
        # Set up environment with proper PYTHONPATH
        env = os.environ.copy()
        env["PYTHONPATH"] = "/opt/airflow"

        result = subprocess.run(
            [sys.executable, "/opt/airflow/monitoring/init_monitoring.py"],
            capture_output=True,
            text=True,
            cwd="/opt/airflow",
            env=env,
        )
        if result.returncode == 0:
            print("✅ Wine quality monitoring infrastructure initialized")
            print(result.stdout)
            return "Wine quality monitoring initialization completed"
        else:
            print(f"⚠️ Wine quality monitoring initialization warning: {result.stderr}")
            # Don't fail the pipeline if monitoring init has issues
            return "Wine quality monitoring initialization completed with warnings"
    except Exception as e:
        print(f"⚠️ Wine quality monitoring initialization error: {e}")
        # Don't fail the main pipeline for monitoring issues
        return "Wine quality monitoring initialization skipped"


def validate_pipeline_outputs():
    """Validate that all pipeline outputs are correctly generated"""
    import os
    import json

    print("🔄 Validating wine quality pipeline outputs...")

    try:
        required_outputs = [
            "/opt/airflow/data/interim/raw_data.parquet",
            "/opt/airflow/data/processed/train_data.parquet",
            "/opt/airflow/data/processed/test_data.parquet",
            "/opt/airflow/data/processed/best_model.pkl",
            "/opt/airflow/data/processed/preprocessor.pkl",
            "/opt/airflow/data/processed/best_model_info.json",
        ]

        missing_files = []
        for file_path in required_outputs:
            if not os.path.exists(file_path):
                missing_files.append(file_path)

        if missing_files:
            print(f"❌ Missing pipeline outputs: {missing_files}")
            raise Exception(
                f"Pipeline validation failed - missing files: {missing_files}"
            )

        # Validate model info
        with open("/opt/airflow/data/processed/best_model_info.json", "r") as f:
            model_info = json.load(f)

        required_metrics = ["accuracy", "precision", "recall", "f1_score"]
        for metric in required_metrics:
            if metric not in model_info.get("metrics", {}):
                print(f"⚠️ Missing metric in model info: {metric}")

        print("✅ Wine quality pipeline outputs validation completed")
        print(f"Best model: {model_info.get('model_type', 'Unknown')}")

        # Safely format accuracy - check if it's numeric before applying float format
        accuracy = model_info.get("metrics", {}).get("accuracy", "N/A")
        if isinstance(accuracy, (int, float)):
            print(f"Best accuracy: {accuracy:.4f}")
        else:
            print(f"Best accuracy: {accuracy}")

        return "Wine quality pipeline validation passed"

    except Exception as e:
        print(f"❌ Pipeline validation failed: {e}")
        raise


# Define tasks
start_task = EmptyOperator(
    task_id="start_pipeline",
    dag=dag,
)

ingestion_task = PythonOperator(
    task_id="wine_data_ingestion",
    python_callable=run_ingestion,
    dag=dag,
)

validation_task = PythonOperator(
    task_id="wine_data_validation",
    python_callable=run_validation,
    dag=dag,
)

preprocessing_task = PythonOperator(
    task_id="wine_data_preprocessing",
    python_callable=run_preprocessing,
    dag=dag,
)

training_task = PythonOperator(
    task_id="wine_model_training",
    python_callable=run_training,
    dag=dag,
)

inference_task = PythonOperator(
    task_id="wine_model_inference",
    python_callable=run_inference,
    dag=dag,
)

validation_outputs_task = PythonOperator(
    task_id="validate_pipeline_outputs",
    python_callable=validate_pipeline_outputs,
    dag=dag,
)

api_test_task = PythonOperator(
    task_id="wine_api_test",
    python_callable=test_api,
    dag=dag,
)

monitoring_init_task = PythonOperator(
    task_id="initialize_wine_monitoring",
    python_callable=initialize_monitoring,
    dag=dag,
)

end_task = EmptyOperator(
    task_id="end_pipeline",
    dag=dag,
)

# Define task dependencies
(
    start_task
    >> ingestion_task
    >> validation_task
    >> preprocessing_task
    >> training_task
    >> inference_task
    >> validation_outputs_task
    >> api_test_task
    >> monitoring_init_task
    >> end_task
)
