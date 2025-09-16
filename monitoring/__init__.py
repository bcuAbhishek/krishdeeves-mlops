# monitoring/__init__.py
"""
Wine Quality Monitoring Module

This module provides comprehensive monitoring capabilities for the wine quality MLOps pipeline.
Includes data drift detection, model performance monitoring, and alert management.
"""

__version__ = "0.1.0"
__author__ = "Abhishek Shrestha"

# Use absolute imports to avoid package issues in Airflow
try:
    from drift_detector import WineQualityDriftDetector
    from monitoring_service import WineQualityMonitoringService
except ImportError:
    # Fallback for when module is imported as package
    from .drift_detector import WineQualityDriftDetector
    from .monitoring_service import WineQualityMonitoringService

__all__ = [
    "WineQualityDriftDetector",
    "WineQualityMonitoringService",
]
