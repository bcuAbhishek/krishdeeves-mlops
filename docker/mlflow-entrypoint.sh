#!/bin/bash
# docker/mlflow-entrypoint.sh
# MLflow server startup script for wine quality MLOps

# Wait for MinIO to be ready
echo "Waiting for MinIO to be ready..."
until python -c "import requests; requests.get('http://minio:9000/minio/health/live', timeout=5)" 2>/dev/null; do
  echo "MinIO is unavailable - sleeping"
  sleep 5
done

echo "MinIO is ready!"

# Create MLflow bucket in MinIO (if it doesn't exist)
python -c "
from minio import Minio
import sys
try:
    client = Minio('minio:9000', access_key='minioadmin', secret_key='minioadmin', secure=False)
    if not client.bucket_exists('mlflow-artifacts'):
        client.make_bucket('mlflow-artifacts')
        print('Created mlflow-artifacts bucket for wine quality models')
    else:
        print('mlflow-artifacts bucket already exists')
except Exception as e:
    print(f'Error creating bucket: {e}')
    sys.exit(1)
"

# Start MLflow server
echo "Starting MLflow server for wine quality MLOps..."
mlflow server \
    --backend-store-uri $MLFLOW_BACKEND_STORE_URI \
    --default-artifact-root $MLFLOW_DEFAULT_ARTIFACT_ROOT \
    --host 0.0.0.0 \
    --port 5000