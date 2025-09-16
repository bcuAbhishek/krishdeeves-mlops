# streamlit_app/main.py
"""
Wine Quality MLOps Monitoring Dashboard
Interactive Streamlit dashboard for wine quality model monitoring and inference
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import requests
import json
import sys
import os
from pathlib import Path

# Add monitoring module to path
sys.path.append(str(Path(__file__).parent.parent))
sys.path.append("/app/monitoring")  # Container path
try:
    from monitoring.monitoring_service import ModelMonitoringService
except ImportError:
    # Fallback for container environment
    sys.path.append("/app")
    try:
        from monitoring.monitoring_service import ModelMonitoringService
    except ImportError:
        ModelMonitoringService = None

# Page configuration
st.set_page_config(
    page_title="Wine Quality MLOps Dashboard",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for wine theme
st.markdown(
    """
<style>
    .metric-card {
        background-color: #f8f4f0;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #722f37;
    }
    .alert-critical {
        background-color: #ffebee;
        border-left: 5px solid #c62828;
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .alert-warning {
        background-color: #fff8e1;
        border-left: 5px solid #f57c00;
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .healthy {
        background-color: #e8f5e8;
        border-left: 5px solid #2e7d32;
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .wine-quality-high {
        background-color: #e8f5e8;
        color: #1b5e20;
        padding: 0.2rem 0.5rem;
        border-radius: 0.3rem;
        font-weight: bold;
    }
    .wine-quality-medium {
        background-color: #fff3e0;
        color: #e65100;
        padding: 0.2rem 0.5rem;
        border-radius: 0.3rem;
        font-weight: bold;
    }
    .wine-quality-low {
        background-color: #ffebee;
        color: #c62828;
        padding: 0.2rem 0.5rem;
        border-radius: 0.3rem;
        font-weight: bold;
    }
    .wine-feature {
        background-color: #f3e5f5;
        padding: 0.5rem;
        border-radius: 0.3rem;
        margin: 0.2rem 0;
    }
</style>
""",
    unsafe_allow_html=True,
)

# Initialize session state
if "monitoring_service" not in st.session_state:
    try:
        if ModelMonitoringService:
            # Wine quality specific baseline metrics
            baseline_metrics = {
                "accuracy": 0.88,
                "precision": 0.85,
                "recall": 0.82,
                "f1_score": 0.83,
                "roc_auc": 0.90,
            }
            st.session_state.monitoring_service = ModelMonitoringService(
                reference_data_path="data/processed/train_data.parquet",
                baseline_metrics=baseline_metrics,
            )
        else:
            st.session_state.monitoring_service = None
    except Exception as e:
        st.error(f"Failed to initialize wine quality monitoring service: {e}")
        st.session_state.monitoring_service = None

# Sidebar navigation
st.sidebar.title("🍷 Wine Quality MLOps")
st.sidebar.markdown("*Predicting wine excellence with ML*")

page = st.sidebar.selectbox(
    "Choose a page",
    [
        "🏠 Dashboard",
        "🧪 Wine Predictor",
        "📊 Data Drift",
        "📈 Performance",
        "🚨 Alerts",
        "⚙️ Settings",
    ],
)


# Wine quality helper functions
def get_wine_quality_label(quality_score):
    """Get wine quality label with color coding"""
    if quality_score >= 7:
        return f'<span class="wine-quality-high">Excellent ({quality_score})</span>'
    elif quality_score >= 5:
        return f'<span class="wine-quality-medium">Good ({quality_score})</span>'
    else:
        return f'<span class="wine-quality-low">Poor ({quality_score})</span>'


def get_wine_feature_insights(features):
    """Get insights about wine features"""
    insights = []

    if features.get("alcohol", 0) > 12:
        insights.append("🍷 High alcohol content - may indicate full-bodied wine")
    if features.get("volatile_acidity", 0) > 0.8:
        insights.append("⚠️ High volatile acidity - may affect taste quality")
    if features.get("pH", 0) < 3.2:
        insights.append("🍋 Low pH - wine has high acidity")
    if features.get("sulphates", 0) > 0.8:
        insights.append("🧪 High sulphates - good preservative quality")
    if features.get("residual_sugar", 0) > 5:
        insights.append("🍯 High residual sugar - sweeter wine")

    return insights


def make_api_request(endpoint, data=None, method="GET"):
    """Make API request to the wine quality service"""
    base_url = os.getenv("API_BASE_URL", "http://localhost:8000")

    try:
        if method == "GET":
            response = requests.get(f"{base_url}/{endpoint}")
        elif method == "POST":
            response = requests.post(f"{base_url}/{endpoint}", json=data)

        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API Error: {response.status_code} - {response.text}")
            return None
    except requests.exceptions.ConnectionError:
        st.warning(
            "Could not connect to Wine Quality API. Make sure the service is running."
        )
        return None
    except Exception as e:
        st.error(f"Request failed: {e}")
        return None


def dashboard_page():
    """Main wine quality dashboard page"""
    st.title("🍷 Wine Quality ML Monitoring Dashboard")
    st.markdown("*Real-time monitoring for wine quality prediction models*")

    if st.session_state.monitoring_service is None:
        st.error("Wine quality monitoring service not available")
        st.info(
            "💡 The monitoring service will be available after running the ML pipeline"
        )

        # Show basic API status instead
        st.subheader("🔗 API Status")
        health_response = make_api_request("health")
        if health_response:
            if health_response["status"] == "healthy":
                st.success("✅ Wine Quality API is healthy and ready")
                if "model_loaded" in health_response:
                    model_status = (
                        "🍷 Model loaded"
                        if health_response["model_loaded"]
                        else "⚠️ Model not loaded"
                    )
                    st.info(model_status)
            else:
                st.error("❌ Wine Quality API is unhealthy")
        else:
            st.error("❌ Cannot connect to Wine Quality API")
        return

    # Get monitoring summary
    try:
        summary = st.session_state.monitoring_service.get_monitoring_summary()
    except Exception as e:
        st.error(f"Failed to get wine quality monitoring summary: {e}")
        return

    # Key metrics row
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="🍷 Wine Predictions (24h)",
            value=summary["predictions_24h"],
            delta=None,
        )

    with col2:
        st.metric(
            label="📊 Drift Detections (7d)",
            value=summary["drift_detections_7d"],
            delta=None,
        )

    with col3:
        st.metric(
            label="📈 Performance Evals (30d)",
            value=summary["performance_evaluations_30d"],
            delta=None,
        )

    with col4:
        st.metric(
            label="🚨 Unresolved Alerts", value=summary["unresolved_alerts"], delta=None
        )

    # System health
    st.subheader("🏥 Wine Quality System Health")
    health_status = summary["system_health"]

    if "healthy" in health_status:
        st.markdown(
            f'<div class="healthy">✅ {health_status.title()}</div>',
            unsafe_allow_html=True,
        )
    elif "warning" in health_status:
        st.markdown(
            f'<div class="alert-warning">⚠️ {health_status.title()}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="alert-critical">🚨 {health_status.title()}</div>',
            unsafe_allow_html=True,
        )

    # Wine quality prediction distribution
    if (
        "prediction_distribution" in summary
        and "error" not in summary["prediction_distribution"]
    ):
        st.subheader("🍷 Wine Quality Distribution (24h)")

        dist_data = summary["prediction_distribution"]

        col1, col2 = st.columns(2)

        with col1:
            # Wine quality distribution pie chart
            quality_ranges = ["High (7-9)", "Medium (5-6)", "Low (3-4)"]
            quality_values = [
                dist_data.get("high_quality_predictions", 0),
                dist_data.get("medium_quality_predictions", 0),
                dist_data.get("low_quality_predictions", 0),
            ]

            fig_pie = px.pie(
                values=quality_values,
                names=quality_ranges,
                title="Wine Quality Distribution",
                color_discrete_map={
                    "High (7-9)": "#2e7d32",
                    "Medium (5-6)": "#f57c00",
                    "Low (3-4)": "#c62828",
                },
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with col2:
            # Wine prediction confidence metrics
            st.metric("📊 Average Confidence", f"{dist_data['average_confidence']:.3f}")
            st.metric("⚠️ Low Confidence Count", dist_data["low_confidence_count"])
            st.metric(
                "✅ High Confidence Count", dist_data.get("high_confidence_count", 0)
            )

            # Wine-specific insights
            total_preds = sum(quality_values)
            if total_preds > 0:
                high_quality_ratio = quality_values[0] / total_preds
                if high_quality_ratio > 0.6:
                    st.success("🍷 High ratio of excellent wines predicted!")
                elif high_quality_ratio < 0.2:
                    st.warning("⚠️ Low ratio of excellent wines - check data quality")

    # Recent alerts with wine context
    if summary["latest_alerts"]:
        st.subheader("🚨 Recent Wine Quality Alerts")
        alerts_df = pd.DataFrame(summary["latest_alerts"])

        for _, alert in alerts_df.iterrows():
            alert_class = (
                "alert-critical" if alert["severity"] == "critical" else "alert-warning"
            )

            # Add wine-specific context to alerts
            alert_message = alert["message"]
            if "alcohol" in alert_message.lower():
                alert_icon = "🍷"
            elif "acidity" in alert_message.lower():
                alert_icon = "🍋"
            elif "ph" in alert_message.lower():
                alert_icon = "⚗️"
            else:
                alert_icon = "📊"

            st.markdown(
                f'<div class="{alert_class}">'
                f'{alert_icon} <strong>{alert["alert_type"].title()}</strong>: {alert_message}<br>'
                f'<small>🕒 {alert["timestamp"]}</small>'
                f"</div>",
                unsafe_allow_html=True,
            )
    else:
        st.success("No recent wine quality alerts 🎉")

    # Model performance summary
    st.subheader("🎯 Wine Quality Model Performance")

    # Get model info from API
    model_info = make_api_request("model/info")
    if model_info:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Model Type", model_info.get("model_type", "Unknown"))

        with col2:
            accuracy = model_info.get("metrics", {}).get("accuracy", 0)
            st.metric("Model Accuracy", f"{accuracy:.3f}")

        with col3:
            st.metric("Features", len(model_info.get("feature_names", [])))


def wine_predictor_page():
    """Wine quality prediction page"""
    st.title("🧪 Wine Quality Predictor")
    st.markdown("*Predict wine quality based on physicochemical properties*")

    # API health check
    health_response = make_api_request("health")
    if health_response:
        if health_response["status"] == "healthy":
            st.success("✅ Wine Quality Model API is ready")
        else:
            st.error("❌ Wine Quality Model API is unhealthy")
    else:
        st.error("❌ Cannot connect to Wine Quality API")
        return

    # Wine feature input form
    st.subheader("🍷 Wine Characteristics Input")

    with st.form("wine_prediction"):
        st.markdown("**Acidity & pH Properties**")
        col1, col2 = st.columns(2)

        with col1:
            fixed_acidity = st.number_input(
                "Fixed Acidity (g/L)",
                value=7.4,
                min_value=0.0,
                max_value=20.0,
                help="Most acids involved with wine - tartaric, malic, citric, etc.",
            )
            volatile_acidity = st.number_input(
                "Volatile Acidity (g/L)",
                value=0.7,
                min_value=0.0,
                max_value=2.0,
                help="Amount of acetic acid in wine - high levels can lead to vinegar taste",
            )
            citric_acid = st.number_input(
                "Citric Acid (g/L)",
                value=0.0,
                min_value=0.0,
                max_value=1.0,
                help="Adds freshness and flavor to wines",
            )

        with col2:
            ph = st.number_input(
                "pH Level",
                value=3.51,
                min_value=2.5,
                max_value=4.5,
                help="Describes how acidic or basic wine is (0 acidic - 14 basic)",
            )
            residual_sugar = st.number_input(
                "Residual Sugar (g/L)",
                value=1.9,
                min_value=0.0,
                max_value=20.0,
                help="Amount of sugar remaining after fermentation",
            )
            chlorides = st.number_input(
                "Chlorides (g/L)",
                value=0.076,
                min_value=0.0,
                max_value=1.0,
                help="Amount of salt in wine",
            )

        st.markdown("**Sulfur Dioxide & Preservation**")
        col3, col4 = st.columns(2)

        with col3:
            free_sulfur_dioxide = st.number_input(
                "Free Sulfur Dioxide (mg/L)",
                value=11.0,
                min_value=0.0,
                max_value=100.0,
                help="Free form of SO2 - prevents microbial growth and wine oxidation",
            )
            total_sulfur_dioxide = st.number_input(
                "Total Sulfur Dioxide (mg/L)",
                value=34.0,
                min_value=0.0,
                max_value=300.0,
                help="Amount of free and bound forms of SO2",
            )

        with col4:
            sulphates = st.number_input(
                "Sulphates (g/L)",
                value=0.56,
                min_value=0.0,
                max_value=2.0,
                help="Wine additive which can contribute to SO2 levels",
            )
            density = st.number_input(
                "Density (g/cm³)",
                value=0.9978,
                min_value=0.99,
                max_value=1.01,
                help="Density of wine - close to water depending on alcohol and sugar",
            )

        st.markdown("**Alcohol Content**")
        alcohol = st.number_input(
            "Alcohol (%)",
            value=9.4,
            min_value=8.0,
            max_value=15.0,
            help="Percent alcohol content of wine",
        )

        # Prediction controls
        col5, col6 = st.columns([2, 1])
        with col5:
            submitted = st.form_submit_button(
                "🍷 Predict Wine Quality", use_container_width=True
            )
        with col6:
            use_sample = st.form_submit_button(
                "📋 Load Sample Wine", use_container_width=True
            )

    # Load sample wine data
    if use_sample:
        st.info("Sample wine data loaded! Modify values and predict quality.")

    if submitted:
        # Prepare wine data
        wine_data = {
            "fixed_acidity": fixed_acidity,
            "volatile_acidity": volatile_acidity,
            "citric_acid": citric_acid,
            "residual_sugar": residual_sugar,
            "chlorides": chlorides,
            "free_sulfur_dioxide": free_sulfur_dioxide,
            "total_sulfur_dioxide": total_sulfur_dioxide,
            "density": density,
            "pH": ph,
            "sulphates": sulphates,
            "alcohol": alcohol,
        }

        # Make prediction
        with st.spinner("🔮 Analyzing wine characteristics..."):
            prediction_response = make_api_request("predict", wine_data, method="POST")

        if prediction_response:
            # Display results
            st.subheader("🎯 Wine Quality Prediction Results")

            # Main prediction result
            predicted_quality = prediction_response.get("predicted_quality", 0)
            confidence = prediction_response.get("confidence", 0.0)

            col1, col2, col3 = st.columns(3)

            with col1:
                quality_html = get_wine_quality_label(predicted_quality)
                st.markdown(
                    f"**Predicted Quality:** {quality_html}",
                    unsafe_allow_html=True,
                )

            with col2:
                st.metric("🎯 Confidence Score", f"{confidence:.3f}")

            with col3:
                quality_range = (
                    "Excellent"
                    if predicted_quality >= 7
                    else "Good" if predicted_quality >= 5 else "Poor"
                )
                st.metric("🏆 Quality Category", quality_range)

            # Wine insights
            st.subheader("🍷 Wine Characteristics Analysis")
            insights = get_wine_feature_insights(wine_data)

            if insights:
                for insight in insights:
                    st.markdown(
                        f'<div class="wine-feature">{insight}</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.info("This wine has balanced characteristics across all features.")

            # Feature importance visualization
            if "feature_importance" in prediction_response:
                st.subheader("📊 Feature Importance for This Prediction")

                feature_names = list(prediction_response["feature_importance"].keys())
                importance_values = list(
                    prediction_response["feature_importance"].values()
                )

                fig = px.bar(
                    x=importance_values,
                    y=feature_names,
                    orientation="h",
                    title="Features Contributing to Wine Quality Prediction",
                    labels={"x": "Importance Score", "y": "Wine Features"},
                    color=importance_values,
                    color_continuous_scale="viridis",
                )
                fig.update_layout(height=500)
                st.plotly_chart(fig, use_container_width=True)

            # Detailed breakdown
            with st.expander("🔍 Detailed Prediction Breakdown"):
                st.json(prediction_response)

            # Log to monitoring service
            if st.session_state.monitoring_service:
                try:
                    import asyncio

                    prediction_id = asyncio.run(
                        st.session_state.monitoring_service.log_prediction(
                            input_features=wine_data,
                            prediction=predicted_quality,
                            probability=confidence,
                            confidence=confidence,
                            endpoint="streamlit_wine_predictor",
                        )
                    )
                    st.success(f"🍷 Prediction logged with ID: {prediction_id}")
                except Exception as e:
                    st.warning(f"Could not log wine prediction: {e}")

    # Batch prediction section
    st.subheader("📋 Batch Wine Quality Prediction")

    uploaded_file = st.file_uploader(
        "Upload CSV file with wine characteristics",
        type=["csv"],
        help="CSV should contain columns: fixed_acidity, volatile_acidity, citric_acid, residual_sugar, chlorides, free_sulfur_dioxide, total_sulfur_dioxide, density, pH, sulphates, alcohol",
    )

    if uploaded_file is not None:
        try:
            wines_df = pd.read_csv(uploaded_file)
            st.success(f"📊 Loaded {len(wines_df)} wine samples")

            # Show data preview
            st.subheader("📝 Data Preview")
            st.dataframe(wines_df.head(), use_container_width=True)

            if st.button("🍷 Predict Quality for All Wines"):
                with st.spinner("🔮 Analyzing all wine samples..."):
                    batch_response = make_api_request(
                        "predict/batch",
                        {"wines": wines_df.to_dict("records")},
                        method="POST",
                    )

                if batch_response and "predictions" in batch_response:
                    predictions = batch_response["predictions"]

                    # Add predictions to dataframe
                    wines_df["predicted_quality"] = [
                        p["predicted_quality"] for p in predictions
                    ]
                    wines_df["confidence"] = [p["confidence"] for p in predictions]

                    # Display results
                    st.subheader("🎯 Batch Prediction Results")
                    st.dataframe(wines_df, use_container_width=True)

                    # Summary statistics
                    col1, col2, col3 = st.columns(3)

                    with col1:
                        avg_quality = wines_df["predicted_quality"].mean()
                        st.metric("Average Quality", f"{avg_quality:.2f}")

                    with col2:
                        excellent_count = len(
                            wines_df[wines_df["predicted_quality"] >= 7]
                        )
                        st.metric("Excellent Wines", excellent_count)

                    with col3:
                        avg_confidence = wines_df["confidence"].mean()
                        st.metric("Average Confidence", f"{avg_confidence:.3f}")

                    # Quality distribution
                    fig = px.histogram(
                        wines_df,
                        x="predicted_quality",
                        nbins=7,
                        title="Wine Quality Distribution",
                        labels={"predicted_quality": "Predicted Quality Score"},
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    # Download results
                    csv = wines_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results as CSV",
                        data=csv,
                        file_name=f"wine_quality_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                    )

        except Exception as e:
            st.error(f"Error processing file: {e}")


def drift_page():
    """Wine quality data drift monitoring page"""
    st.title("📊 Wine Quality Data Drift Monitoring")
    st.markdown("*Monitor changes in wine data distribution over time*")

    if st.session_state.monitoring_service is None:
        st.error("Wine quality monitoring service not available")
        st.info("💡 Run the wine quality training pipeline to enable drift monitoring")
        return

    # Wine-specific drift information
    st.info(
        "🍷 **Wine Quality Drift Monitoring**: Critical features to monitor include "
        "alcohol content, volatile acidity, pH levels, and sulphates as these "
        "significantly impact wine quality predictions."
    )

    # Drift check controls
    col1, col2 = st.columns([3, 1])

    with col1:
        st.subheader("🔍 Check for Wine Data Drift")

    with col2:
        if st.button("🔍 Check Drift Now"):
            with st.spinner("🍷 Analyzing wine data drift..."):
                try:
                    import asyncio

                    drift_result = asyncio.run(
                        st.session_state.monitoring_service.check_data_drift(
                            batch_size=100
                        )
                    )

                    if "error" not in drift_result:
                        st.session_state.latest_drift_result = drift_result
                        st.success("Wine data drift analysis completed!")
                    else:
                        st.warning(drift_result["error"])
                except Exception as e:
                    st.error(f"Wine data drift analysis failed: {e}")

    # Display latest drift results
    if hasattr(st.session_state, "latest_drift_result"):
        drift_data = st.session_state.latest_drift_result

        # Overall drift status
        if drift_data["drift_detected"]:
            st.error(
                f"🚨 Wine data drift detected in {len(drift_data['alerts'])} features!"
            )
            st.warning("Consider retraining the wine quality model with recent data.")
        else:
            st.success("✅ No significant wine data drift detected")

        # Drift metrics
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "🎯 Overall Drift Score", f"{drift_data['overall_drift_score']:.3f}"
            )

        with col2:
            st.metric("🍷 Wine Features Analyzed", drift_data["features_analyzed"])

        with col3:
            st.metric("📊 Wine Samples Analyzed", drift_data["total_samples"])

        # Wine-specific feature drift analysis
        st.subheader("🍷 Wine Feature-Level Drift Analysis")

        if drift_data["feature_drifts"]:
            drift_features = []
            wine_feature_names = {
                "alcohol": "🍷 Alcohol Content",
                "volatile_acidity": "🍋 Volatile Acidity",
                "pH": "⚗️ pH Level",
                "sulphates": "🧪 Sulphates",
                "fixed_acidity": "🍇 Fixed Acidity",
                "citric_acid": "🍊 Citric Acid",
                "residual_sugar": "🍯 Residual Sugar",
                "chlorides": "🧂 Chlorides",
                "free_sulfur_dioxide": "💨 Free SO2",
                "total_sulfur_dioxide": "☁️ Total SO2",
                "density": "⚖️ Density",
            }

            for feature_name, feature_data in drift_data["feature_drifts"].items():
                display_name = wine_feature_names.get(feature_name, feature_name)
                drift_features.append(
                    {
                        "Wine Feature": display_name,
                        "Drift Detected": (
                            "🚨 Yes" if feature_data["drift_detected"] else "✅ No"
                        ),
                        "Drift Score": f"{feature_data['drift_score']:.4f}",
                        "KS Statistic": f"{feature_data['ks_statistic']:.4f}",
                        "P-Value": f"{feature_data['ks_p_value']:.4f}",
                        "JS Divergence": f"{feature_data['js_divergence']:.4f}",
                    }
                )

            drift_df = pd.DataFrame(drift_features)
            st.dataframe(drift_df, use_container_width=True)

            # Wine feature drift visualization
            fig = px.bar(
                x=[f["Wine Feature"] for f in drift_features],
                y=[float(f["Drift Score"]) for f in drift_features],
                color=[f["Drift Detected"] for f in drift_features],
                title="Wine Feature Drift Scores",
                labels={"x": "Wine Features", "y": "Drift Score"},
                color_discrete_map={"🚨 Yes": "#c62828", "✅ No": "#2e7d32"},
            )
            fig.update_xaxis(tickangle=45)
            st.plotly_chart(fig, use_container_width=True)

            # Wine-specific drift insights
            high_drift_features = [
                f for f in drift_features if "🚨 Yes" in f["Drift Detected"]
            ]
            if high_drift_features:
                st.subheader("🍷 Wine Quality Impact Assessment")
                st.warning("The following wine characteristics show significant drift:")

                for feature in high_drift_features:
                    feature_name = feature["Wine Feature"]
                    if "Alcohol" in feature_name:
                        st.markdown(
                            "- 🍷 **Alcohol drift**: May indicate changes in wine style or fermentation process"
                        )
                    elif "Acidity" in feature_name:
                        st.markdown(
                            "- 🍋 **Acidity drift**: Could affect wine taste profile and preservation"
                        )
                    elif "pH" in feature_name:
                        st.markdown(
                            "- ⚗️ **pH drift**: Critical for wine stability and microbial safety"
                        )
                    elif "Sulphates" in feature_name:
                        st.markdown(
                            "- 🧪 **Sulphates drift**: May impact wine preservation and aging potential"
                        )


def performance_page():
    """Wine quality model performance monitoring page"""
    st.title("📈 Wine Quality Model Performance")
    st.markdown("*Monitor wine quality prediction accuracy and model health*")

    if st.session_state.monitoring_service is None:
        st.error("Wine quality monitoring service not available")
        st.info(
            "💡 Run the wine quality training pipeline to enable performance monitoring"
        )
        return

    st.subheader("🍷 Wine Quality Model Evaluation")

    # Wine quality specific information
    st.info(
        "🎯 **Wine Quality Metrics**: For wine quality prediction, focus on accuracy "
        "across quality ranges (3-9), with special attention to distinguishing between "
        "excellent (7-9), good (5-6), and poor (3-4) wines."
    )

    # File upload for ground truth wine data
    uploaded_file = st.file_uploader(
        "Upload wine quality ground truth data (CSV)",
        type=["csv"],
        help="CSV should contain columns: prediction_id, true_quality, predicted_quality, confidence",
    )

    if uploaded_file is not None:
        try:
            ground_truth_df = pd.read_csv(uploaded_file)

            # Validate columns
            required_columns = [
                "prediction_id",
                "true_quality",
                "predicted_quality",
                "confidence",
            ]

            if all(col in ground_truth_df.columns for col in required_columns):
                st.success(f"📊 Loaded {len(ground_truth_df)} wine quality records")

                # Show data preview
                st.subheader("📝 Ground Truth Data Preview")
                st.dataframe(ground_truth_df.head(), use_container_width=True)

                if st.button("📈 Evaluate Wine Quality Model Performance"):
                    with st.spinner("🍷 Evaluating wine quality model performance..."):
                        try:
                            import asyncio

                            performance_result = asyncio.run(
                                st.session_state.monitoring_service.evaluate_model_performance(
                                    ground_truth_df
                                )
                            )

                            if "error" not in performance_result:
                                st.session_state.latest_performance_result = (
                                    performance_result
                                )
                                st.success(
                                    "Wine quality performance evaluation completed!"
                                )
                            else:
                                st.error(performance_result["error"])
                        except Exception as e:
                            st.error(f"Wine quality performance evaluation failed: {e}")
            else:
                st.error(f"CSV must contain columns: {required_columns}")

        except Exception as e:
            st.error(f"Failed to read CSV: {e}")

    # Display latest performance results
    if hasattr(st.session_state, "latest_performance_result"):
        perf_data = st.session_state.latest_performance_result

        # Performance status
        if perf_data["degradation_detected"]:
            st.error("🚨 Wine quality model performance degradation detected!")
            st.warning(
                "Consider retraining with recent wine data or adjusting model parameters."
            )
        else:
            st.success("✅ Wine quality model performance is stable")

        # Current vs baseline metrics
        st.subheader("📊 Wine Quality Model Metrics Comparison")

        metrics_data = []
        for metric_name, comparison in perf_data["comparison"].items():
            metrics_data.append(
                {
                    "Wine Quality Metric": metric_name.title(),
                    "Current": f"{comparison['current']:.4f}",
                    "Baseline": f"{comparison['baseline']:.4f}",
                    "Change": f"{comparison['change']:+.4f}",
                    "Change %": f"{comparison['change_percent']:+.2f}%",
                    "Status": "🚨 Degraded" if comparison["degraded"] else "✅ Stable",
                }
            )

        metrics_df = pd.DataFrame(metrics_data)
        st.dataframe(metrics_df, use_container_width=True)

        # Wine quality metrics visualization
        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                name="Baseline",
                x=metrics_df["Wine Quality Metric"],
                y=[float(m.replace("+", "")) for m in metrics_df["Baseline"]],
                marker_color="#722f37",
            )
        )

        fig.add_trace(
            go.Bar(
                name="Current",
                x=metrics_df["Wine Quality Metric"],
                y=[float(m.replace("+", "")) for m in metrics_df["Current"]],
                marker_color="#c62828",
            )
        )

        fig.update_layout(
            title="Wine Quality Model: Current vs Baseline Performance",
            xaxis_title="Performance Metrics",
            yaxis_title="Score",
            barmode="group",
        )

        st.plotly_chart(fig, use_container_width=True)

        # Wine quality distribution analysis
        if hasattr(st.session_state, "latest_performance_result"):
            st.subheader("🍷 Wine Quality Range Analysis")

            # This would require additional analysis of performance by quality range
            st.info(
                "💡 **Wine Quality Insights**: Monitor performance across quality ranges "
                "to ensure the model performs well for excellent wines (7-9) as well as "
                "average quality wines (5-6)."
            )


def alerts_page():
    """Wine quality alerts and notifications page"""
    st.title("🚨 Wine Quality Alerts & Notifications")
    st.markdown("*Monitor critical issues in wine quality prediction system*")

    if st.session_state.monitoring_service is None:
        st.error("Wine quality monitoring service not available")
        st.info("💡 Alerts will be available after setting up the monitoring system")
        return

    # Wine-specific alert information
    st.info(
        "🍷 **Wine Quality Alerts**: Monitor for data drift in critical wine features, "
        "performance degradation in quality predictions, and unusual prediction patterns."
    )

    # Get unresolved alerts
    try:
        unresolved_alerts = (
            st.session_state.monitoring_service.db.get_unresolved_alerts()
        )

        if not unresolved_alerts.empty:
            st.subheader(
                f"🚨 Unresolved Wine Quality Alerts ({len(unresolved_alerts)})"
            )

            for _, alert in unresolved_alerts.iterrows():
                # Wine-specific alert styling
                alert_icon = "🍷" if "wine" in alert["alert_type"].lower() else "📊"

                with st.expander(
                    f"{alert_icon} {alert['alert_type'].title()} - {alert['severity'].title()}"
                ):
                    st.markdown(f"**Message:** {alert['message']}")
                    st.markdown(f"**Timestamp:** {alert['timestamp']}")

                    if alert["details"]:
                        st.markdown("**Details:**")
                        try:
                            details = json.loads(alert["details"])
                            st.json(details)
                        except Exception:
                            st.text(alert["details"])

                    if st.button(
                        f"✅ Resolve Alert {alert['id']}", key=f"resolve_{alert['id']}"
                    ):
                        # Mark alert as resolved
                        st.success("Wine quality alert marked as resolved!")
        else:
            st.success("No unresolved wine quality alerts! 🎉")

        # Alert history
        st.subheader("📋 Recent Wine Quality Alert History")

        # Get all alerts from last 7 days
        cutoff_date = datetime.now() - timedelta(days=7)
        with st.session_state.monitoring_service.db.db_path.open() as conn:
            all_alerts = pd.read_sql_query(
                """
                SELECT * FROM alerts 
                WHERE timestamp > ? 
                ORDER BY timestamp DESC
                LIMIT 50
            """,
                conn,
                params=[cutoff_date.isoformat()],
            )

        if not all_alerts.empty:
            # Add wine-specific alert categorization
            alert_categories = {
                "wine_drift": "🍷 Wine Data Drift",
                "wine_performance": "📈 Model Performance",
                "wine_prediction": "🎯 Prediction Issues",
                "system": "🔧 System Issues",
            }

            # Categorize alerts
            all_alerts["category"] = all_alerts["alert_type"].apply(
                lambda x: next(
                    (cat for key, cat in alert_categories.items() if key in x.lower()),
                    "📊 General",
                )
            )

            st.dataframe(all_alerts, use_container_width=True)

            # Alert statistics
            col1, col2, col3 = st.columns(3)

            with col1:
                critical_count = len(all_alerts[all_alerts["severity"] == "critical"])
                st.metric("🚨 Critical Alerts (7d)", critical_count)

            with col2:
                warning_count = len(all_alerts[all_alerts["severity"] == "warning"])
                st.metric("⚠️ Warning Alerts (7d)", warning_count)

            with col3:
                resolved_count = len(all_alerts[all_alerts["resolved"]])
                st.metric("✅ Resolved Alerts (7d)", resolved_count)

        else:
            st.info("No recent wine quality alerts found")

    except Exception as e:
        st.error(f"Failed to load wine quality alerts: {e}")


def settings_page():
    """Wine quality settings and configuration page"""
    st.title("⚙️ Wine Quality Settings & Configuration")
    st.markdown("*Configure wine quality monitoring and prediction parameters*")

    st.subheader("🔗 Wine Quality API Configuration")
    api_url = st.text_input(
        "Wine Quality API Base URL",
        value=os.getenv("API_BASE_URL", "http://localhost:8000"),
        help="URL of the wine quality prediction API service",
    )

    # Test API connection
    if st.button("🧪 Test Wine Quality API Connection"):
        health_response = make_api_request("health")
        if health_response:
            st.success("✅ Wine Quality API connection successful!")
            st.json(health_response)
        else:
            st.error("❌ Failed to connect to Wine Quality API")

    st.subheader("🍷 Wine Quality Monitoring Thresholds")

    col1, col2 = st.columns(2)

    with col1:
        drift_threshold = st.slider(
            "Wine Data Drift Significance Level",
            0.01,
            0.10,
            0.05,
            0.01,
            help="Statistical significance threshold for detecting wine data drift",
        )
        performance_threshold = st.slider(
            "Wine Model Performance Degradation Threshold (%)",
            1,
            20,
            5,
            help="Percentage drop in performance metrics to trigger alerts",
        )

    with col2:
        confidence_threshold = st.slider(
            "Wine Prediction Low Confidence Threshold",
            0.1,
            0.9,
            0.7,
            0.1,
            help="Confidence score below which wine predictions are flagged",
        )
        quality_threshold = st.slider(
            "Wine Quality Outlier Threshold",
            3,
            9,
            6,
            help="Wine quality score range for outlier detection",
        )

    # Wine-specific settings
    st.subheader("🍷 Wine Quality Specific Settings")

    col3, col4 = st.columns(2)

    with col3:
        critical_features = st.multiselect(
            "Critical Wine Features to Monitor",
            ["alcohol", "volatile_acidity", "pH", "sulphates", "fixed_acidity"],
            default=["alcohol", "volatile_acidity", "pH", "sulphates"],
            help="Wine features that require special monitoring for drift",
        )

    with col4:
        quality_ranges = st.selectbox(
            "Wine Quality Classification",
            [
                "3-class (Poor/Good/Excellent)",
                "7-class (3-9 scale)",
                "Binary (Good/Bad)",
            ],
            index=0,
            help="How to classify wine quality for monitoring",
        )

    if st.button("💾 Save Wine Quality Settings"):
        # Save settings to session state
        st.session_state.wine_quality_settings = {
            "api_url": api_url,
            "drift_threshold": drift_threshold,
            "performance_threshold": performance_threshold,
            "confidence_threshold": confidence_threshold,
            "quality_threshold": quality_threshold,
            "critical_features": critical_features,
            "quality_ranges": quality_ranges,
        }
        st.success("🍷 Wine Quality settings saved!")

    st.subheader("🔍 Wine Quality Model Information")

    # Get model info from API
    model_info = make_api_request("model/info")
    if model_info:
        col1, col2 = st.columns(2)

        with col1:
            st.metric("🤖 Model Type", model_info.get("model_type", "Unknown"))
            st.metric(
                "🎯 Model Accuracy",
                f"{model_info.get('metrics', {}).get('accuracy', 0):.3f}",
            )

        with col2:
            st.metric("🍷 Wine Features", len(model_info.get("feature_names", [])))
            st.metric(
                "📊 Training Samples", model_info.get("training_samples", "Unknown")
            )

        # Model details
        st.subheader("📋 Detailed Model Information")
        st.json(model_info)
    else:
        st.warning("Could not retrieve wine quality model information")

    # System diagnostics
    st.subheader("🔧 System Diagnostics")

    if st.button("🔍 Run Wine Quality System Diagnostics"):
        with st.spinner("Running wine quality system diagnostics..."):
            diagnostics = {}

            # Check API health
            health_response = make_api_request("health")
            diagnostics["API Health"] = (
                "✅ Healthy" if health_response else "❌ Unhealthy"
            )

            # Check monitoring service
            diagnostics["Monitoring Service"] = (
                "✅ Available"
                if st.session_state.monitoring_service
                else "❌ Unavailable"
            )

            # Check model metrics
            metrics_response = make_api_request("model/metrics")
            diagnostics["Model Metrics"] = (
                "✅ Available" if metrics_response else "❌ Unavailable"
            )

            # Display diagnostics
            for check, status in diagnostics.items():
                if "✅" in status:
                    st.success(f"{check}: {status}")
                else:
                    st.error(f"{check}: {status}")


# Main app logic
if page == "🏠 Dashboard":
    dashboard_page()
elif page == "🧪 Wine Predictor":
    wine_predictor_page()
elif page == "📊 Data Drift":
    drift_page()
elif page == "📈 Performance":
    performance_page()
elif page == "🚨 Alerts":
    alerts_page()
elif page == "⚙️ Settings":
    settings_page()

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("**🍷 Wine Quality MLOps Pipeline**")
st.sidebar.markdown("*Comprehensive ML monitoring dashboard*")
st.sidebar.markdown("📊 Real-time model monitoring")
st.sidebar.markdown("🎯 Interactive wine quality prediction")
st.sidebar.markdown("📈 Performance tracking & alerts")
