-- Initialize databases for Wine Quality MLOps pipeline
-- Create MLflow database for experiment tracking
CREATE DATABASE mlflow;

-- Create Airflow database for workflow orchestration  
CREATE DATABASE airflow;

-- Create wine quality specific database for monitoring
CREATE DATABASE wine_quality;

-- Grant permissions
GRANT ALL PRIVILEGES ON DATABASE mlflow TO postgres;
GRANT ALL PRIVILEGES ON DATABASE airflow TO postgres;
GRANT ALL PRIVILEGES ON DATABASE wine_quality TO postgres;