# Wine Quality Monitoring System

This monitoring system provides comprehensive oversight of the wine quality MLOps pipeline, including data drift detection, model performance tracking, and automated alerting.

## Components

### 1. Drift Detector (`drift_detector.py`)

- Detects data drift in wine quality features using statistical tests
- Monitors distribution changes between training and production data
- Stores drift detection results and generates alerts

### 2. Monitoring Service (`monitoring_service.py`)

- Orchestrates all monitoring activities
- Provides comprehensive data quality assessment
- Tracks model performance metrics
- Manages alert generation and recommendations

### 3. Initialization (`init_monitoring.py`)

- Sets up the monitoring infrastructure
- Creates sample reference data for testing
- Initializes databases and configuration files
- Performs system health checks

## Features

- **Real-time Data Drift Detection**: Statistical tests to identify when input data deviates from training distribution
- **Data Quality Monitoring**: Comprehensive checks for missing values, outliers, and correlation changes
- **Model Performance Tracking**: Continuous monitoring of prediction accuracy and model degradation
- **Automated Alerting**: Intelligent alert system with severity levels and recommendations
- **Dashboard Integration**: Provides data for monitoring visualizations

## Configuration

The monitoring system uses the configuration file at `data/monitoring/monitoring_config.json`:

```json
{
	"wine_quality_monitoring": {
		"drift_detection": {
			"enabled": true,
			"significance_threshold": 0.05,
			"warning_threshold": 0.1
		},
		"data_quality": {
			"enabled": true,
			"missing_value_threshold": 0.1,
			"outlier_threshold": 0.1
		},
		"alerts": {
			"enabled": true,
			"notification_channels": ["database", "log_file"]
		}
	}
}
```

## Database Schema

The monitoring system uses SQLite with the following tables:

- `drift_results`: Data drift detection results
- `feature_statistics`: Feature distribution statistics
- `drift_alerts`: Alert history and metadata
- `model_performance`: Model performance metrics over time
- `prediction_logs`: Individual prediction tracking
- `data_quality_metrics`: Data quality assessment results

## Usage

### Initialize Monitoring System

```python
from monitoring.init_monitoring import initialize_monitoring_infrastructure

# Initialize all monitoring components
results = initialize_monitoring_infrastructure()
```

### Run Data Drift Detection

```python
from monitoring.drift_detector import WineQualityDriftDetector

detector = WineQualityDriftDetector()
drift_results = detector.detect_drift(current_data)
```

### Comprehensive Monitoring

```python
from monitoring.monitoring_service import WineQualityMonitoringService

service = WineQualityMonitoringService()
report = service.run_comprehensive_monitoring(
    current_data,
    model_version="wine_quality_v1.0"
)
```

## Alerts and Notifications

The system generates alerts for:

- **Data Drift**: When feature distributions change significantly
- **Data Quality Issues**: Missing values, outliers, correlation changes
- **Model Performance Degradation**: When accuracy drops below threshold
- **System Health**: API response times, error rates

Alert severity levels:

- **LOW**: Minor issues that should be monitored
- **MEDIUM**: Issues that may require attention
- **HIGH**: Issues that require immediate investigation
- **CRITICAL**: Issues that require immediate action

## Integration with Streamlit Dashboard

The monitoring system provides data endpoints for the Streamlit dashboard:

```python
# Get dashboard data
dashboard_data = service.get_monitoring_dashboard_data(days=7)

# Get recent alerts
recent_alerts = detector.get_alerts(days=7, severity="high")

# Get drift history
drift_history = detector.get_drift_history(days=30)
```

## Maintenance

### Data Cleanup

```python
# Clean old monitoring data (older than 90 days)
service.cleanup_old_data(days=90)
```

### Database Backup

```python
# Backup monitoring database
import shutil
shutil.copy("data/monitoring/monitoring.db", "data/monitoring/backups/")
```

## Wine Quality Specific Features

The monitoring system is specifically designed for wine quality prediction:

- **Wine Feature Monitoring**: Tracks all 11 physicochemical wine features
- **Quality Range Validation**: Ensures predicted quality scores are in valid range (3-9)
- **Wine-Specific Thresholds**: Uses domain knowledge for realistic feature ranges
- **Correlation Monitoring**: Tracks relationships between wine features (e.g., acidity balance)

## Troubleshooting

Common issues and solutions:

1. **Database Lock Errors**: Ensure only one monitoring process runs at a time
2. **Missing Reference Data**: Run initialization to create sample reference data
3. **Permission Errors**: Ensure write permissions for `data/monitoring/` directory
4. **Memory Issues**: Adjust sample sizes for large datasets

For more detailed information, see the individual module documentation in each Python file.
