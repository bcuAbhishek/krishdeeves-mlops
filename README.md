# Wine Quality MLOps Pipeline

A comprehensive MLOps pipeline for wine quality prediction using advanced machine learning techniques, containerized services, and real-time monitoring.

## 🍷 Project Overview

This project implements a complete MLOps solution for predicting wine quality based on physicochemical properties. The system provides end-to-end machine learning capabilities including data ingestion, preprocessing, model training, deployment, monitoring, and interactive dashboards.

### Key Features

- **🤖 Machine Learning Pipeline**: Complete ML workflow from data ingestion to model deployment
- **🏭 Production-Ready Infrastructure**: Containerized microservices with Docker Compose
- **📊 Real-Time Monitoring**: Data drift detection and model performance tracking
- **🚀 API-First Design**: RESTful API for model serving with FastAPI
- **📈 Interactive Dashboard**: Streamlit-based monitoring and prediction interface
- **🔄 Automated Orchestration**: Apache Airflow for pipeline automation
- **📦 Model Management**: MLflow for experiment tracking and model versioning
- **🗄️ Scalable Storage**: PostgreSQL, MinIO (S3-compatible), and Redis integration

## 📋 Table of Contents

- [Architecture Overview](#architecture-overview)
- [Dataset Information](#dataset-information)
- [Project Structure](#project-structure)
- [ML Module Components](#ml-module-components)
- [Services and Infrastructure](#services-and-infrastructure)
- [ETL/ELT Processes](#etlelt-processes)
- [API Endpoints](#api-endpoints)
- [Monitoring and Observability](#monitoring-and-observability)
- [Deployment Guide](#deployment-guide)
- [Configuration Management](#configuration-management)
- [Development Workflow](#development-workflow)

## 🏗️ Architecture Overview

The wine quality MLOps pipeline follows a microservices architecture with the following components:

```
┌─────────────────────────────────────────────────────────────────┐
│                     Wine Quality MLOps Pipeline                  │
├─────────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌──────────┐ │
│  │   Data      │  │     ML      │  │    API      │  │Dashboard │ │
│  │ Ingestion   │→ │ Pipeline    │→ │   Serving   │→ │Monitoring│ │
│  └─────────────┘  └─────────────┘  └─────────────┘  └──────────┘ │
├─────────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌──────────┐ │
│  │ PostgreSQL  │  │   MinIO     │  │   Redis     │  │ MLflow   │ │
│  │ Database    │  │ (S3 Store)  │  │  Caching    │  │Tracking  │ │
│  └─────────────┘  └─────────────┘  └─────────────┘  └──────────┘ │
├─────────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────────┐ │
│  │   Airflow   │  │ Monitoring  │  │        Streamlit           │ │
│  │Orchestration│  │   Service   │  │      Dashboard             │ │
│  └─────────────┘  └─────────────┘  └─────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
```

### Technology Stack

- **ML Framework**: scikit-learn, pandas, numpy
- **API Framework**: FastAPI with Pydantic validation
- **Orchestration**: Apache Airflow
- **Containerization**: Docker & Docker Compose
- **Databases**: PostgreSQL (metadata), Redis (caching)
- **Object Storage**: MinIO (S3-compatible)
- **Experiment Tracking**: MLflow
- **Monitoring**: Custom drift detection and performance tracking
- **Dashboard**: Streamlit with Plotly visualizations
- **Task Automation**: Taskfile (modern Make alternative)

## 📊 Dataset Information

### Wine Quality Dataset

The project uses the Wine Quality dataset containing physicochemical properties of red wines and their quality ratings.

**Dataset Source**: `data/raw/winequality-red.csv`

#### Features (11 physicochemical properties):

1. **Fixed Acidity** (g/L): Most acids involved with wine (tartaric, malic, citric, etc.)
2. **Volatile Acidity** (g/L): Amount of acetic acid - high levels lead to vinegar taste
3. **Citric Acid** (g/L): Adds freshness and flavor to wines
4. **Residual Sugar** (g/L): Sugar remaining after fermentation
5. **Chlorides** (g/L): Amount of salt in wine
6. **Free Sulfur Dioxide** (mg/L): Free form of SO2 - prevents microbial growth
7. **Total Sulfur Dioxide** (mg/L): Amount of free and bound forms of SO2
8. **Density** (g/cm³): Wine density - close to water depending on alcohol/sugar
9. **pH**: Acidity level (0 acidic - 14 basic)
10. **Sulphates** (g/L): Wine additive contributing to SO2 levels
11. **Alcohol** (%): Percent alcohol content

#### Target Variable:

- **Quality**: Wine quality rating on a scale of 3-8 (integer)
  - 3-4: Poor quality
  - 5-6: Average quality
  - 7-8: Excellent quality

#### Dataset Statistics:

- **Total Samples**: ~1,600 wine samples
- **Data Type**: All numeric features
- **Missing Values**: Handled during preprocessing
- **Class Distribution**: Imbalanced with most wines rated 5-6

## 📁 Project Structure

```
krishdeeves-mlops/
├── 📄 pyproject.toml              # Project dependencies and configuration
├── 📄 docker-compose.yml          # Multi-service container orchestration
├── 📄 Taskfile.yaml              # Task automation and CLI commands
├── 📄 README.md                  # This comprehensive documentation
├── 📄 main.py                    # Main application entry point
└── 📄 uv.lock                    # Dependency lock file

├── 🗂️ ml/                        # Core ML pipeline modules
│   ├── 📄 __init__.py            # ML module initialization
│   ├── 📄 config.yaml            # ML pipeline configuration
│   ├── 📄 ingest.py              # Data ingestion pipeline
│   ├── 📄 preprocess.py          # Data preprocessing pipeline
│   ├── 📄 preprocessor.py        # Custom preprocessing classes
│   ├── 📄 train.py               # Model training pipeline
│   ├── 📄 validate.py            # Data validation pipeline
│   └── 📄 infer.py               # Model inference pipeline

├── 🗂️ api/                       # FastAPI service
│   ├── 📄 __init__.py            # API module initialization
│   ├── 📄 main.py                # FastAPI application with wine quality endpoints
│   └── 📄 test_client.py         # API testing and validation client

├── 🗂️ airflow/                   # Apache Airflow orchestration
│   ├── 🗂️ config/               # Airflow configuration files
│   ├── 🗂️ dags/                 # DAG definitions
│   │   ├── 📄 wine_quality_pipeline.py      # Main ML pipeline DAG
│   │   ├── 📄 wine_monitoring_pipeline.py   # Monitoring pipeline DAG
│   │   └── 📄 wine_quick_test_pipeline.py   # Testing and validation DAG
│   ├── 🗂️ logs/                 # Airflow execution logs
│   └── 🗂️ plugins/              # Custom Airflow plugins

├── 🗂️ monitoring/               # Monitoring and observability
│   ├── 📄 __init__.py            # Monitoring module initialization
│   ├── 📄 monitoring_service.py  # Main monitoring service
│   ├── 📄 drift_detector.py      # Data drift detection algorithms
│   ├── 📄 init_monitoring.py     # Monitoring system initialization
│   └── 📄 README.md             # Monitoring documentation

├── 🗂️ streamlit_app/            # Interactive dashboard
│   └── 📄 main.py                # Streamlit dashboard with wine quality UI

├── 🗂️ docker/                   # Docker configurations
│   ├── 📄 Dockerfile.airflow     # Airflow service container
│   ├── 📄 Dockerfile.api         # API service container
│   ├── 📄 Dockerfile.mlflow      # MLflow service container
│   ├── 📄 Dockerfile.streamlit   # Streamlit service container
│   ├── 📄 init-db.sql           # Database initialization script
│   └── 📄 mlflow-entrypoint.sh   # MLflow container entry point

├── 🗂️ data/                     # Data storage and artifacts
│   ├── 🗂️ raw/                  # Original wine quality dataset
│   │   ├── 📄 winequality-red.csv    # Raw wine quality data
│   │   └── 📄 information.txt         # Dataset documentation
│   ├── 🗂️ interim/              # Intermediate processed data
│   │   ├── 📄 data_summary.yaml      # Data ingestion summary
│   │   ├── 📄 raw_data.parquet       # Cleaned raw data
│   │   └── 📄 validation_report.yaml # Data validation results
│   ├── 🗂️ processed/            # Final processed data and models
│   │   ├── 📄 train_data.parquet     # Training dataset
│   │   ├── 📄 test_data.parquet      # Test dataset
│   │   ├── 📄 best_model.pkl         # Best trained model
│   │   ├── 📄 preprocessor.pkl       # Fitted preprocessor
│   │   ├── 📄 best_model_info.json   # Model metadata
│   │   └── 📄 training_summary.yaml  # Training results summary
│   └── 🗂️ monitoring/           # Monitoring data and reports
│       ├── 🗂️ alerts/           # Alert notifications
│       ├── 🗂️ backups/          # Data backups
│       └── 🗂️ reports/          # Monitoring reports

├── 🗂️ mlruns/                   # MLflow experiment tracking
│   └── 🗂️ [experiment_ids]/     # Individual experiment runs

└── 🗂️ config/                   # Global configuration files
```

## 🧠 ML Module Components

### 1. Configuration Management (`ml/config.yaml`)

Centralized configuration for the entire ML pipeline:

```yaml
# Key Configuration Sections:
project: # Project metadata
data: # Data paths and target/feature definitions
preprocessing: # Feature engineering and scaling options
models: # Model types and hyperparameters
training: # Cross-validation and MLflow settings
validation: # Data quality thresholds
monitoring: # Drift detection and performance monitoring
infrastructure: # Database and service connections
domain: # Wine quality domain knowledge
```

**Purpose**: Single source of truth for all ML pipeline parameters, enabling easy experimentation and environment-specific configurations.

### 2. Data Ingestion (`ml/ingest.py`)

**Purpose**: Loads raw wine quality data, performs initial validation, and converts to efficient storage format.

**Key Functions**:

- `load_and_clean_data()`: Loads CSV data with basic cleaning
- `validate_raw_data()`: Validates data structure and content
- `generate_data_summary()`: Creates comprehensive data statistics
- `run_ingestion()`: Main pipeline orchestration

**Outputs**:

- `data/interim/raw_data.parquet`: Validated raw data
- `data/interim/data_summary.yaml`: Data profiling report

**Why Important**: Ensures data quality from the start and provides audit trail for all data transformations.

### 3. Data Preprocessing (`ml/preprocess.py`)

**Purpose**: Transforms raw data into ML-ready features with domain-specific engineering.

**Key Functions**:

- `prepare_features_and_target()`: Separates features and target
- `split_data()`: Stratified train/test split
- `create_and_fit_preprocessor()`: Initializes custom preprocessor
- `transform_data()`: Applies preprocessing transformations

**Outputs**:

- `data/processed/train_data.parquet`: Training dataset
- `data/processed/test_data.parquet`: Test dataset
- `data/processed/preprocessor.pkl`: Fitted preprocessor object

### 4. Custom Preprocessor (`ml/preprocessor.py`)

**Purpose**: Scikit-learn compatible preprocessor with wine-specific feature engineering.

**Key Features**:

- **Acidity Balance**: Ratio of fixed to volatile acidity
- **Sulfur Efficiency**: Free vs. bound sulfur dioxide ratios
- **Alcohol-Sugar Interaction**: Fermentation efficiency indicators
- **pH-Acidity Consistency**: Chemical property validations
- **Preservation Index**: Combined preservation factors

**Wine-Specific Engineering**:

```python
# Example engineered features:
acidity_balance = fixed_acidity / (volatile_acidity + 0.001)
sulfur_efficiency = free_sulfur_dioxide / (bound_sulfur_dioxide + 0.001)
alcohol_sugar_ratio = alcohol / (residual_sugar + 0.001)
preservation_index = (free_sulfur_dioxide * alcohol) / (pH + 0.001)
```

**Why Important**: Incorporates domain knowledge about wine chemistry to improve model performance.

### 5. Model Training (`ml/train.py`)

**Purpose**: Trains multiple ML models with cross-validation and selects the best performer.

**Supported Models**:

- **Logistic Regression**: Baseline linear classifier
- **Random Forest**: Ensemble tree-based method
- **Gradient Boosting**: Advanced boosting algorithm
- **Extra Trees**: Randomized ensemble method
- **Support Vector Machine**: Kernel-based classifier

**Key Functions**:

- `create_models()`: Initializes all configured models
- `perform_cross_validation()`: Stratified K-fold validation
- `train_and_evaluate_model()`: Full training and evaluation pipeline
- `select_best_model()`: Model selection based on F1-weighted score

**MLflow Integration**:

- Experiment tracking for all model runs
- Parameter logging and metric comparison
- Model artifact storage and versioning
- Automated model registration

**Outputs**:

- `data/processed/best_model.pkl`: Best performing model
- `data/processed/best_model_info.json`: Model metadata
- `data/processed/training_summary.yaml`: Training results

### 6. Data Validation (`ml/validate.py`)

**Purpose**: Comprehensive data quality validation with wine-specific checks.

**Validation Categories**:

- **Basic Structure**: Row counts, column presence, data types
- **Missing Values**: Acceptable missing value thresholds
- **Target Variable**: Quality score range and distribution validation
- **Feature Ranges**: Wine chemistry property bounds validation
- **Statistical Properties**: Distribution checks and outlier detection
- **Correlations**: Multicollinearity detection

**Wine-Specific Validations**:

```python
# Feature range validations:
alcohol_range: [7.0, 17.0]
pH_range: [2.0, 5.0]
volatile_acidity_range: [0.0, 2.0]
# Quality score validation:
expected_classes: [3, 4, 5, 6, 7, 8]
```

**Outputs**:

- `data/interim/validation_report.yaml`: Comprehensive validation results

### 7. Model Inference (`ml/infer.py`)

**Purpose**: Batch and single prediction inference with comprehensive result analysis.

**Key Functions**:

- `predict_single_sample()`: Individual wine quality prediction
- `predict_batch()`: Efficient batch processing
- `analyze_predictions()`: Statistical analysis of results
- `validate_input_data()`: Input validation and sanity checks

**Features**:

- Input validation with wine property ranges
- Confidence scoring and categorization
- Quality label mapping with domain expertise
- Comprehensive prediction analysis and insights

## 🛠️ Services and Infrastructure

### 1. PostgreSQL Database

**Purpose**: Primary data store for metadata, experiment tracking, and monitoring data.

**Databases**:

- `wine_quality`: Main application database
- `mlflow`: MLflow experiment tracking
- `airflow`: Airflow metadata and DAG state

**Tables** (Auto-created):

- `predictions`: Model prediction logs
- `alerts`: Monitoring alerts and notifications
- `experiments`: MLflow experiment metadata
- `dag_runs`: Airflow execution history

### 2. MinIO (S3-Compatible Storage)

**Purpose**: Object storage for model artifacts, datasets, and reports.

**Buckets**:

- `mlflow-artifacts`: Model files and experiment artifacts
- `wine-data`: Processed datasets and backups
- `monitoring-reports`: Generated monitoring reports

**Access**:

- Console: http://localhost:9001
- Credentials: minioadmin/minioadmin

### 3. Redis Cache

**Purpose**: High-performance caching for API responses and session management.

**Use Cases**:

- API response caching for frequently requested predictions
- Session storage for Streamlit dashboard
- Temporary data storage for pipeline processing

### 4. MLflow Tracking Server

**Purpose**: Experiment tracking, model registry, and artifact management.

**Features**:

- Experiment comparison and visualization
- Model versioning and staging
- Artifact storage with MinIO backend
- Model deployment metadata

**Access**: http://localhost:5000

### 5. Apache Airflow

**Purpose**: Workflow orchestration and pipeline automation.

**DAGs Implemented**:

#### `wine_quality_pipeline` (Main ML Pipeline)

- **Schedule**: Daily execution
- **Tasks**:
  1. `wine_data_ingestion`: Load and validate raw data
  2. `wine_data_preprocessing`: Feature engineering and splitting
  3. `wine_data_validation`: Data quality checks
  4. `wine_model_training`: Train and select best model
  5. `validate_pipeline_outputs`: Final pipeline validation
  6. `test_api`: API health and connectivity checks

#### `wine_monitoring_pipeline` (Monitoring Pipeline)

- **Schedule**: Every 4 hours
- **Tasks**:
  1. `check_wine_model_availability`: Verify model deployment
  2. `check_wine_data_drift`: Data drift detection
  3. `analyze_wine_predictions`: Prediction pattern analysis
  4. `analyze_wine_feature_importance`: Feature importance tracking
  5. `check_wine_api_health`: API health monitoring
  6. `cleanup_old_wine_data`: Data retention management
  7. `generate_wine_report`: Summary report generation

#### `wine_quick_test_pipeline` (Testing Pipeline)

- **Schedule**: Manual trigger
- **Purpose**: Component testing and validation

**Access**: http://localhost:8080 (admin/admin)

### 6. FastAPI Service

**Purpose**: RESTful API for model serving with comprehensive wine quality endpoints.

**Key Features**:

- Pydantic validation for wine property inputs
- Batch and single prediction endpoints
- Model information and health checks
- CORS support for cross-origin requests
- Comprehensive error handling

**Access**: http://localhost:8000

### 7. Streamlit Dashboard

**Purpose**: Interactive web interface for monitoring and prediction.

**Features**:

- Real-time wine quality prediction
- Data drift visualization
- Model performance monitoring
- Alert management interface
- Wine-specific insights and recommendations

**Access**: http://localhost:8501

## 🔄 ETL/ELT Processes

### Extract, Transform, Load (ETL) Pipeline

The wine quality MLOps pipeline implements a robust ETL process optimized for machine learning workflows:

#### Extract Phase

**Data Sources**:

1. **Primary**: Wine Quality CSV dataset (`data/raw/winequality-red.csv`)
2. **Monitoring**: Real-time prediction logs from API
3. **External**: Future integration points for wine databases

**Extraction Process**:

```python
# ml/ingest.py
def load_and_clean_data(file_path: str, config: dict) -> pd.DataFrame:
    # Load CSV with validation
    # Handle missing values and duplicates
    # Optimize data types for memory efficiency
    # Return cleaned DataFrame
```

#### Transform Phase

**Transformation Layers**:

1. **Data Cleaning** (`ml/ingest.py`):

   - Missing value detection and handling
   - Duplicate record removal
   - Data type optimization
   - Basic outlier detection

2. **Feature Engineering** (`ml/preprocessor.py`):

   - Wine-specific feature creation (acidity balance, sulfur efficiency)
   - Chemical property interactions
   - Domain knowledge incorporation
   - Feature scaling and normalization

3. **Data Validation** (`ml/validate.py`):
   - Statistical validation
   - Range checking for wine properties
   - Distribution analysis
   - Quality assurance checks

#### Load Phase

**Storage Destinations**:

1. **Interim Storage**: Parquet format for efficiency

   - `data/interim/raw_data.parquet`
   - `data/interim/validation_report.yaml`

2. **Processed Storage**: ML-ready datasets

   - `data/processed/train_data.parquet`
   - `data/processed/test_data.parquet`

3. **Model Artifacts**: Serialized objects

   - `data/processed/best_model.pkl`
   - `data/processed/preprocessor.pkl`

4. **Database Storage**: Metadata and logs
   - PostgreSQL for structured data
   - MLflow for experiment tracking

### ELT for Real-Time Monitoring

**Extract**: API prediction logs and monitoring metrics
**Load**: Raw data into PostgreSQL and Redis
**Transform**: Analytical processing for drift detection and performance monitoring

```python
# monitoring/monitoring_service.py
async def log_prediction(self, input_features, prediction, confidence):
    # Extract prediction data
    # Load to database immediately
    # Transform for drift analysis asynchronously
```

## 🌐 API Endpoints

### FastAPI Wine Quality Service

Base URL: `http://localhost:8000`

#### Core Endpoints

**GET /** - Service Information

```json
{
	"service": "Wine Quality Prediction API",
	"version": "1.0.0",
	"status": "running",
	"docs": "/docs",
	"health": "/health"
}
```

**GET /health** - Health Check

```json
{
  "status": "healthy",
  "model_loaded": true,
  "preprocessor_loaded": true,
  "model_info": {...},
  "api_version": "1.0.0",
  "uptime_seconds": 3600.0
}
```

**GET /model/info** - Model Information

```json
{
  "model_metadata": {...},
  "model_type": "RandomForestClassifier",
  "feature_count": 23,
  "input_features": ["fixed acidity", "volatile acidity", ...],
  "output_features": ["acidity_balance", "sulfur_efficiency", ...],
  "quality_classes": [3, 4, 5, 6, 7, 8],
  "quality_labels": {"3": "Poor", "4": "Below Average", ...}
}
```

#### Prediction Endpoints

**POST /predict** - Single Wine Prediction

_Request Body_:

```json
{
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
	"alcohol": 9.4
}
```

_Response_:

```json
{
	"predicted_quality": 5,
	"predicted_quality_label": "Average",
	"prediction_confidence": 0.823,
	"confidence_level": "High",
	"quality_probabilities": {
		"3": 0.02,
		"4": 0.15,
		"5": 0.65,
		"6": 0.15,
		"7": 0.03,
		"8": 0.0
	},
	"model_info": {
		"model_name": "random_forest",
		"model_type": "RandomForestClassifier"
	},
	"timestamp": "2025-09-16T10:30:00"
}
```

**POST /predict/batch** - Batch Wine Prediction

_Request Body_:

```json
{
  "wines": [
    {
      "fixed_acidity": 7.4,
      "volatile_acidity": 0.7,
      ...
    },
    {
      "fixed_acidity": 8.1,
      "volatile_acidity": 0.5,
      ...
    }
  ],
  "include_details": true
}
```

_Response_:

```json
{
  "predictions": [...],
  "summary": {
    "total_samples": 2,
    "average_confidence": 0.795,
    "quality_distribution": {"5": 1, "6": 1},
    "processing_time_seconds": 0.045,
    "samples_per_second": 44.4
  },
  "processing_time_seconds": 0.045
}
```

#### Utility Endpoints

**POST /model/reload** - Reload Model
**GET /metrics** - API Metrics

### Input Validation

All wine property inputs are validated using Pydantic models:

```python
class WineFeatures(BaseModel):
    fixed_acidity: float = Field(..., ge=0, le=20)
    volatile_acidity: float = Field(..., ge=0, le=2)
    citric_acid: float = Field(..., ge=0, le=2)
    residual_sugar: float = Field(..., ge=0, le=20)
    chlorides: float = Field(..., ge=0, le=1)
    free_sulfur_dioxide: float = Field(..., ge=0, le=100)
    total_sulfur_dioxide: float = Field(..., ge=0, le=300)
    density: float = Field(..., ge=0.98, le=1.05)
    pH: float = Field(..., ge=2.0, le=5.0)
    sulphates: float = Field(..., ge=0, le=3)
    alcohol: float = Field(..., ge=7, le=17)
```

## 📊 Monitoring and Observability

### Data Drift Detection

**Purpose**: Monitor changes in wine data distribution that could affect model performance.

**Implementation**: `monitoring/drift_detector.py`

**Algorithms Used**:

1. **Kolmogorov-Smirnov Test**: Statistical hypothesis testing for distribution changes
2. **Jensen-Shannon Divergence**: Measure of similarity between probability distributions
3. **Population Stability Index (PSI)**: Industry-standard drift metric

**Wine-Specific Monitoring**:

- **Critical Features**: alcohol, volatile_acidity, pH, sulphates
- **Thresholds**: Configurable per feature based on domain expertise
- **Alerts**: Automated notifications for significant drift

```python
# Example drift detection
drift_result = await monitoring_service.check_data_drift(batch_size=100)
if drift_result["drift_detected"]:
    # Alert for model retraining
    create_alert("data_drift", "warning", f"Drift detected in {len(drift_result['alerts'])} features")
```

### Model Performance Monitoring

**Metrics Tracked**:

- **Accuracy**: Overall prediction correctness
- **Precision/Recall**: Per-class performance metrics
- **F1-Score**: Balanced performance measure
- **Confidence Distribution**: Prediction confidence analysis
- **Quality Range Performance**: Performance across wine quality levels

**Automated Performance Evaluation**:

```python
async def evaluate_model_performance(self, ground_truth_df):
    # Compare current performance vs baseline
    # Detect degradation beyond threshold
    # Generate performance reports
    # Trigger retraining alerts if needed
```

### Alert Management

**Alert Types**:

1. **Data Drift Alerts**: Significant distribution changes
2. **Performance Degradation**: Model accuracy decline
3. **System Health**: Infrastructure issues
4. **Prediction Anomalies**: Unusual prediction patterns

**Alert Workflow**:

```python
def create_alert(alert_type, severity, message, details=None):
    # Store alert in database
    # Send notifications (email, Slack, etc.)
    # Update dashboard
    # Track resolution status
```

### Comprehensive Monitoring Dashboard

**Streamlit Dashboard Features**:

1. **Real-Time Metrics**:

   - Wine predictions (24h)
   - Drift detections (7d)
   - Performance evaluations (30d)
   - Unresolved alerts

2. **Wine Quality Analysis**:

   - Quality distribution visualization
   - Confidence score analysis
   - Feature importance tracking
   - Prediction pattern insights

3. **Interactive Prediction**:

   - Single wine quality prediction
   - Batch processing interface
   - Wine characteristic insights
   - Feature impact visualization

4. **Data Drift Visualization**:
   - Feature-level drift scores
   - Historical drift trends
   - Wine-specific impact assessment
   - Retraining recommendations

## 🚀 Deployment Guide

### Quick Start

1. **Clone Repository**:

```bash
git clone <repository-url>
cd krishdeeves-mlops
```

2. **Start All Services**:

```bash
# Using Taskfile (recommended)
task up

# Or using Docker Compose directly
docker compose up -d
```

3. **Access Services**:

- **API**: http://localhost:8000
- **MLflow**: http://localhost:5000
- **Airflow**: http://localhost:8080 (admin/admin)
- **Streamlit**: http://localhost:8501
- **MinIO Console**: http://localhost:9001 (minioadmin/minioadmin)

### Service Management

**Individual Service Control**:

```bash
# Start specific services
task mlflow        # MLflow + dependencies
task airflow       # Airflow + dependencies
task api           # API service only
task streamlit     # Dashboard only

# View logs
task logs

# Restart services
task restart

# Stop and cleanup
task down
task clean
```

### Environment Configuration

**Environment Variables**:

```bash
# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
API_RELOAD=false

# Database Configuration
POSTGRES_HOST=postgres
POSTGRES_PORT=5432
POSTGRES_DB=wine_quality
POSTGRES_USER=postgres
POSTGRES_PASSWORD=postgres

# Redis Configuration
REDIS_HOST=redis
REDIS_PORT=6379

# MLflow Configuration
MLFLOW_TRACKING_URI=http://mlflow:5000
MLFLOW_BACKEND_STORE_URI=postgresql://postgres:postgres@postgres:5432/mlflow
MLFLOW_DEFAULT_ARTIFACT_ROOT=s3://mlflow-artifacts/

# MinIO Configuration
AWS_ACCESS_KEY_ID=minioadmin
AWS_SECRET_ACCESS_KEY=minioadmin
MLFLOW_S3_ENDPOINT_URL=http://minio:9000
```

### Production Deployment Considerations

1. **Security**:

   - Change default passwords
   - Configure SSL/TLS certificates
   - Implement authentication and authorization
   - Network security and firewall rules

2. **Scalability**:

   - Container resource limits
   - Database connection pooling
   - Load balancing for API services
   - Horizontal scaling for compute-intensive tasks

3. **Monitoring**:

   - Infrastructure monitoring (Prometheus/Grafana)
   - Application performance monitoring
   - Log aggregation and analysis
   - Alert notification systems

4. **Data Management**:
   - Backup strategies for databases
   - Data retention policies
   - GDPR compliance considerations
   - Model versioning and rollback procedures

## ⚙️ Configuration Management

### ML Pipeline Configuration (`ml/config.yaml`)

**Project Settings**:

```yaml
project:
  name: 'wine-quality-mlops'
  description: 'Wine Quality Prediction MLOps Pipeline'
  version: '1.0.0'
```

**Data Configuration**:

```yaml
data:
  raw_file: 'data/raw/winequality-red.csv'
  target_column: 'quality'
  feature_columns:
    [
      'fixed acidity',
      'volatile acidity',
      'citric acid',
      'residual sugar',
      'chlorides',
      'free sulfur dioxide',
      'total sulfur dioxide',
      'density',
      'pH',
      'sulphates',
      'alcohol',
    ]
  test_size: 0.2
  random_state: 42
  stratify: true
```

**Model Configuration**:

```yaml
models:
  enabled_models:
    [
      'logistic_regression',
      'random_forest',
      'gradient_boosting',
      'extra_trees',
      'support_vector',
    ]
  # Individual model hyperparameters
  random_forest:
    n_estimators: 100
    max_depth: 10
    min_samples_split: 5
    class_weight: 'balanced'
```

**Validation Thresholds**:

```yaml
validation:
  data_quality:
    max_missing_percentage: 0.05
    min_rows: 1000
    expected_columns: 12

  feature_validation:
    alcohol_range: [7.0, 17.0]
    pH_range: [2.0, 5.0]
    volatile_acidity_range: [0.0, 2.0]
```

### Docker Configuration

**Service Definitions** (`docker-compose.yml`):

- **postgres**: PostgreSQL 16 with custom initialization
- **minio**: MinIO S3-compatible storage
- **redis**: Redis cache with persistence
- **mlflow**: MLflow tracking server
- **wine-quality-api**: FastAPI service
- **airflow-webserver**: Airflow web interface
- **airflow-scheduler**: Airflow task scheduler
- **streamlit-dashboard**: Streamlit monitoring dashboard

**Network Configuration**:
All services run on a custom Docker network (`wine-quality-network`) enabling secure inter-service communication.

### Task Automation (`Taskfile.yaml`)

**Infrastructure Management**:

```bash
task up          # Start all services
task down        # Stop all services
task restart     # Restart services
task logs        # View service logs
task clean       # Clean containers and volumes
```

**ML Pipeline Tasks**:

```bash
task train       # Run model training
task infer       # Run inference pipeline
task validate    # Run data validation
task preprocess  # Run preprocessing
task ingest      # Run data ingestion
```

**Testing and Health Checks**:

```bash
task test-api    # Test API endpoints
task health      # Check service health
task predict     # Make sample prediction
task model-info  # Get model information
```

## 🔧 Development Workflow

### Local Development Setup

1. **Prerequisites**:

   - Docker and Docker Compose
   - Python 3.11+
   - UV package manager (recommended)

2. **Development Environment**:

```bash
# Install dependencies
uv sync

# Activate virtual environment
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows

# Install development tools
uv sync --group dev
```

3. **Code Quality Tools**:

```bash
# Format code
black ml/ api/ monitoring/

# Sort imports
isort ml/ api/ monitoring/

# Lint code
flake8 ml/ api/ monitoring/

# Run tests
pytest tests/
```

### Development Guidelines

1. **Code Structure**:

   - Follow PEP 8 style guidelines
   - Use type hints for function signatures
   - Implement comprehensive error handling
   - Add docstrings for all public functions

2. **Testing Strategy**:

   - Unit tests for individual components
   - Integration tests for pipeline flows
   - API endpoint testing
   - Performance and load testing

3. **Version Control**:
   - Feature branch workflow
   - Conventional commit messages
   - Code review requirements
   - Automated CI/CD pipelines

### Contributing Guidelines

1. **Feature Development**:

   - Create feature branch from main
   - Implement changes with tests
   - Update documentation
   - Submit pull request

2. **Bug Fixes**:

   - Reproduce issue with test case
   - Implement fix with regression test
   - Verify fix doesn't break existing functionality

3. **Documentation**:
   - Update README for significant changes
   - Add docstrings for new functions
   - Update configuration documentation
   - Maintain API documentation

## 🎯 Project Benefits and Value Proposition

### Why This Wine Quality MLOps Pipeline Matters

#### 1. **Industry-Relevant Domain Application**

- **Real-World Problem**: Wine quality assessment is crucial for wineries, distributors, and quality control
- **Economic Impact**: Accurate quality prediction can reduce waste and improve customer satisfaction
- **Scientific Basis**: Uses actual physicochemical properties that affect wine quality

#### 2. **Complete MLOps Implementation**

- **End-to-End Pipeline**: From data ingestion to model deployment and monitoring
- **Production-Ready**: Containerized services with proper error handling and logging
- **Scalable Architecture**: Microservices design allows independent scaling of components
- **Monitoring & Observability**: Comprehensive drift detection and performance tracking

#### 3. **Advanced ML Techniques**

- **Domain-Specific Feature Engineering**: Wine chemistry knowledge incorporated into features
- **Model Ensemble Approach**: Multiple algorithms compared for optimal performance
- **Automated Model Selection**: Best model chosen based on validation metrics
- **Cross-Validation**: Robust model evaluation with stratified sampling

#### 4. **Modern Technology Stack**

- **Container Orchestration**: Docker Compose for easy deployment and scaling
- **API-First Design**: RESTful services with proper validation and documentation
- **Interactive Monitoring**: Real-time dashboards for business users
- **Workflow Automation**: Apache Airflow for reliable pipeline orchestration

#### 5. **Practical Business Applications**

**For Wineries**:

- Quality prediction before final bottling
- Process optimization based on chemical analysis
- Consistency monitoring across production batches
- Cost reduction through early quality detection

**For Distributors**:

- Inventory management based on predicted quality
- Pricing strategies aligned with quality predictions
- Customer satisfaction improvement
- Brand reputation protection

**For Researchers**:

- Understanding wine chemistry relationships
- Optimization of fermentation processes
- Development of new wine varieties
- Quality control standardization

#### 6. **Technical Excellence Demonstrated**

**Data Engineering**:

- Robust ETL pipelines with error handling
- Data validation and quality assurance
- Efficient data storage and retrieval
- Automated data processing workflows

**Machine Learning**:

- Multiple model comparison and selection
- Hyperparameter optimization
- Cross-validation and model evaluation
- Feature importance analysis

**MLOps Best Practices**:

- Experiment tracking with MLflow
- Model versioning and registry
- Automated testing and validation
- Continuous monitoring and alerting

**Software Engineering**:

- Clean, maintainable code architecture
- Comprehensive testing strategy
- Documentation and API specifications
- Configuration management

#### 7. **Educational Value**

**Learning Outcomes**:

- Complete MLOps pipeline implementation
- Docker containerization and orchestration
- API development with FastAPI
- Interactive dashboard creation
- Monitoring and observability systems
- Data science project management

**Skills Demonstrated**:

- Python programming and ML libraries
- Database design and management
- Cloud-native application development
- DevOps practices and automation
- Data visualization and storytelling

### Impact on Wine Industry

This MLOps pipeline addresses real challenges in the wine industry:

1. **Quality Consistency**: Helps maintain consistent quality across production batches
2. **Cost Optimization**: Early quality detection reduces waste and rework
3. **Process Improvement**: Insights into which factors most affect quality
4. **Scalability**: Automated quality assessment for large-scale production
5. **Decision Support**: Data-driven quality decisions rather than subjective assessment

The combination of domain expertise, technical excellence, and practical applicability makes this wine quality MLOps pipeline a valuable demonstration of modern machine learning engineering capabilities.

---

## 📞 Contact & Support

For questions, issues, or contributions, please reach out through the project repository or contact the development team.

**Project Maintainer**: Abhishek Shrestha  
**Email**: learnobusek@example.com  
**Project Version**: 1.0.0  
**Last Updated**: September 16, 2025
