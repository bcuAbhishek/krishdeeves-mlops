# airflow/dags/wine_quick_test_pipeline.py
"""
Quick Wine Quality Test Pipeline
Simple DAG for testing individual components of the wine quality pipeline
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.empty import EmptyOperator
import sys

# Add the ml directory to Python path
sys.path.append("/opt/airflow/ml")

# Default arguments
default_args = {
    "owner": "wine-quality-test-team",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 0,  # No retries for quick tests
    "retry_delay": timedelta(minutes=1),
}

# Create DAG
dag = DAG(
    "wine_quality_quick_test",
    default_args=default_args,
    description="Quick test pipeline for wine quality components",
    schedule_interval=None,  # Manual trigger only
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["testing", "wine-quality", "quick-test"],
)


def test_wine_data_loading():
    """Quick test of wine data loading"""
    print("🧪 Testing wine data loading...")

    try:
        import pandas as pd
        import os

        # Check if raw data exists
        raw_data_path = "/opt/airflow/data/raw/winequality-red.csv"
        if not os.path.exists(raw_data_path):
            print(f"⚠️ Raw wine data not found at {raw_data_path}")
            return "Wine data loading test skipped - no raw data"

        # Try to load the data
        df = pd.read_csv(raw_data_path)
        print(
            f"✅ Successfully loaded wine data: {df.shape} rows x {df.shape[1]} columns"
        )
        print(f"✅ Columns: {list(df.columns)}")
        print(f"✅ Quality range: {df['quality'].min()} - {df['quality'].max()}")

        return "Wine data loading test passed"

    except Exception as e:
        print(f"❌ Wine data loading test failed: {e}")
        raise


def test_wine_preprocessing():
    """Quick test of wine preprocessing"""
    print("🧪 Testing wine preprocessing...")

    try:
        # Import wine preprocessor
        from preprocessor import WineQualityPreprocessor
        import pandas as pd

        # Create sample wine data
        sample_data = pd.DataFrame(
            {
                "fixed_acidity": [7.4, 7.8, 7.8],
                "volatile_acidity": [0.70, 0.88, 0.76],
                "citric_acid": [0.00, 0.00, 0.04],
                "residual_sugar": [1.9, 2.6, 1.9],
                "chlorides": [0.076, 0.098, 0.092],
                "free_sulfur_dioxide": [11.0, 25.0, 15.0],
                "total_sulfur_dioxide": [34.0, 67.0, 54.0],
                "density": [0.9978, 0.9968, 0.9970],
                "pH": [3.51, 3.20, 3.26],
                "sulphates": [0.56, 0.68, 0.65],
                "alcohol": [9.4, 9.8, 9.8],
            }
        )

        # Test preprocessor
        preprocessor = WineQualityPreprocessor()
        preprocessor.fit(sample_data)
        transformed_data = preprocessor.transform(sample_data)

        print("✅ Wine preprocessor test passed")
        print(f"✅ Original shape: {sample_data.shape}")
        print(f"✅ Transformed shape: {transformed_data.shape}")
        print(f"✅ Feature names: {preprocessor.get_feature_names_out()}")

        return "Wine preprocessing test passed"

    except Exception as e:
        print(f"❌ Wine preprocessing test failed: {e}")
        raise


def test_wine_model_loading():
    """Quick test of wine model loading"""
    print("🧪 Testing wine model loading...")

    try:
        import pickle
        import os

        # Check if model files exist
        model_path = "/opt/airflow/data/processed/best_model.pkl"
        preprocessor_path = "/opt/airflow/data/processed/preprocessor.pkl"

        if not os.path.exists(model_path):
            print("⚠️ Model file not found - model loading test skipped")
            return "Wine model loading test skipped - no model file"

        if not os.path.exists(preprocessor_path):
            print("⚠️ Preprocessor file not found - model loading test skipped")
            return "Wine model loading test skipped - no preprocessor file"

        # Load model and preprocessor
        with open(model_path, "rb") as f:
            model = pickle.load(f)

        with open(preprocessor_path, "rb") as f:
            preprocessor = pickle.load(f)

        print(f"✅ Successfully loaded wine model: {type(model).__name__}")
        print(
            f"✅ Successfully loaded wine preprocessor: {type(preprocessor).__name__}"
        )

        # Test prediction with sample data
        import numpy as np

        sample_features = np.array(
            [[7.4, 0.7, 0.0, 1.9, 0.076, 11.0, 34.0, 0.9978, 3.51, 0.56, 9.4]]
        )

        # Transform and predict
        transformed_features = preprocessor.transform(sample_features)
        prediction = model.predict(transformed_features)

        print(f"✅ Sample prediction successful: Quality {prediction[0]}")

        return "Wine model loading test passed"

    except Exception as e:
        print(f"❌ Wine model loading test failed: {e}")
        raise


def test_wine_api_connection():
    """Quick test of wine API connection"""
    print("🧪 Testing wine API connection...")

    try:
        import requests

        # Test health endpoint
        try:
            response = requests.get("http://wine-quality-api:8000/health", timeout=5)
            if response.status_code == 200:
                print("✅ Wine API health endpoint accessible")
                print(f"Response: {response.json()}")
            else:
                print(f"⚠️ Wine API health endpoint returned {response.status_code}")
        except requests.exceptions.ConnectionError:
            print("⚠️ Wine API not accessible - connection refused")
            return "Wine API test skipped - service not running"
        except requests.exceptions.Timeout:
            print("⚠️ Wine API not accessible - timeout")
            return "Wine API test skipped - timeout"

        # Test prediction endpoint if health check passed
        if response.status_code == 200:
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
                "http://wine-quality-api:8000/predict", json=sample_wine, timeout=5
            )

            if pred_response.status_code == 200:
                pred_data = pred_response.json()
                print(
                    f"✅ Wine prediction endpoint working: Quality {pred_data.get('predicted_quality')}"
                )
            else:
                print(f"⚠️ Wine prediction endpoint failed: {pred_response.status_code}")

        return "Wine API connection test completed"

    except Exception as e:
        print(f"❌ Wine API connection test failed: {e}")
        return "Wine API connection test failed"


def test_wine_config():
    """Quick test of wine configuration"""
    print("🧪 Testing wine configuration...")

    try:
        import yaml
        import os

        config_path = "/opt/airflow/ml/config.yaml"
        if not os.path.exists(config_path):
            print("⚠️ Config file not found")
            return "Wine config test skipped - no config file"

        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        # Validate wine-specific config
        required_sections = ["features", "target", "models", "preprocessing"]
        for section in required_sections:
            if section not in config:
                print(f"❌ Missing config section: {section}")
                raise ValueError(f"Missing config section: {section}")

        print("✅ Config file structure valid")
        print(f"✅ Feature count: {len(config['features']['feature_columns'])}")
        print(f"✅ Target variable: {config['target']['column']}")
        print(f"✅ Model count: {len(config['models'])}")

        return "Wine config test passed"

    except Exception as e:
        print(f"❌ Wine config test failed: {e}")
        raise


# Define tasks
start_task = EmptyOperator(
    task_id="start_quick_test",
    dag=dag,
)

config_test_task = PythonOperator(
    task_id="test_wine_config",
    python_callable=test_wine_config,
    dag=dag,
)

data_loading_test_task = PythonOperator(
    task_id="test_wine_data_loading",
    python_callable=test_wine_data_loading,
    dag=dag,
)

preprocessing_test_task = PythonOperator(
    task_id="test_wine_preprocessing",
    python_callable=test_wine_preprocessing,
    dag=dag,
)

model_loading_test_task = PythonOperator(
    task_id="test_wine_model_loading",
    python_callable=test_wine_model_loading,
    dag=dag,
)

api_test_task = PythonOperator(
    task_id="test_wine_api_connection",
    python_callable=test_wine_api_connection,
    dag=dag,
)

end_task = EmptyOperator(
    task_id="end_quick_test",
    dag=dag,
)

# Define task dependencies - run tests in parallel where possible
(
    start_task
    >> config_test_task
    >> [
        data_loading_test_task,
        preprocessing_test_task,
        model_loading_test_task,
        api_test_task,
    ]
    >> end_task
)
