"""
Wine Quality Prediction API Test Client

This script tests the Wine Quality Prediction API endpoints
to ensure proper functionality and performance.
"""

import requests
import time
import logging
import random
import sys

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class WineQualityAPITester:
    """Test client for Wine Quality Prediction API."""

    def __init__(self, base_url: str = "http://localhost:8000"):
        """Initialize the API tester."""
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update(
            {"Content-Type": "application/json", "Accept": "application/json"}
        )

    def wait_for_api(self, max_attempts: int = 30, delay: int = 2) -> bool:
        """Wait for API to become available."""
        logger.info(f"Waiting for API at {self.base_url}")

        for attempt in range(max_attempts):
            try:
                response = self.session.get(f"{self.base_url}/health", timeout=5)
                if response.status_code == 200:
                    logger.info("API is available")
                    return True
            except requests.exceptions.RequestException:
                pass

            if attempt < max_attempts - 1:
                logger.info(
                    f"Attempt {attempt + 1}/{max_attempts} failed, retrying in {delay}s..."
                )
                time.sleep(delay)

        logger.error("API is not available after maximum attempts")
        return False

    def test_root_endpoint(self) -> bool:
        """Test the root endpoint."""
        logger.info("Testing root endpoint...")

        try:
            response = self.session.get(f"{self.base_url}/")

            if response.status_code == 200:
                data = response.json()
                logger.info(f"Root endpoint response: {data}")
                return True
            else:
                logger.error(f"Root endpoint failed: {response.status_code}")
                return False

        except Exception as e:
            logger.error(f"Root endpoint test failed: {e}")
            return False

    def test_health_endpoint(self) -> bool:
        """Test the health endpoint."""
        logger.info("Testing health endpoint...")

        try:
            response = self.session.get(f"{self.base_url}/health")

            if response.status_code == 200:
                data = response.json()
                logger.info(f"Health status: {data['status']}")
                logger.info(f"Model loaded: {data['model_loaded']}")
                logger.info(f"Preprocessor loaded: {data['preprocessor_loaded']}")
                logger.info(f"Uptime: {data['uptime_seconds']:.1f}s")

                # Check if service is healthy
                if (
                    data["status"] == "healthy"
                    and data["model_loaded"]
                    and data["preprocessor_loaded"]
                ):
                    logger.info("✅ Service is healthy")
                    return True
                else:
                    logger.warning("⚠️ Service is not fully healthy")
                    return False
            else:
                logger.error(f"Health check failed: {response.status_code}")
                return False

        except Exception as e:
            logger.error(f"Health endpoint test failed: {e}")
            return False

    def test_model_info_endpoint(self) -> bool:
        """Test the model info endpoint."""
        logger.info("Testing model info endpoint...")

        try:
            response = self.session.get(f"{self.base_url}/model/info")

            if response.status_code == 200:
                data = response.json()
                logger.info(f"Model type: {data.get('model_type', 'unknown')}")
                logger.info(f"Feature count: {data.get('feature_count', 0)}")
                logger.info(f"Quality classes: {data.get('quality_classes', [])}")
                return True
            else:
                logger.error(f"Model info endpoint failed: {response.status_code}")
                return False

        except Exception as e:
            logger.error(f"Model info endpoint test failed: {e}")
            return False

    def test_single_prediction(self) -> bool:
        """Test single wine quality prediction."""
        logger.info("Testing single prediction endpoint...")

        # Sample wine data (representative red wine)
        sample_wine = {
            "fixed_acidity": 7.8,
            "volatile_acidity": 0.6,
            "citric_acid": 0.04,
            "residual_sugar": 2.3,
            "chlorides": 0.092,
            "free_sulfur_dioxide": 15.0,
            "total_sulfur_dioxide": 54.0,
            "density": 0.997,
            "pH": 3.26,
            "sulphates": 0.65,
            "alcohol": 9.8,
        }

        try:
            response = self.session.post(f"{self.base_url}/predict", json=sample_wine)

            if response.status_code == 200:
                data = response.json()
                logger.info(f"Predicted quality: {data['predicted_quality']}")
                logger.info(f"Quality label: {data['predicted_quality_label']}")
                logger.info(f"Confidence: {data['prediction_confidence']:.3f}")
                logger.info(f"Confidence level: {data['confidence_level']}")

                # Validate response structure
                required_fields = [
                    "predicted_quality",
                    "predicted_quality_label",
                    "prediction_confidence",
                    "confidence_level",
                    "quality_probabilities",
                    "model_info",
                    "timestamp",
                ]

                missing_fields = [
                    field for field in required_fields if field not in data
                ]
                if missing_fields:
                    logger.error(f"Missing response fields: {missing_fields}")
                    return False

                # Validate prediction range
                if not (3 <= data["predicted_quality"] <= 8):
                    logger.error(
                        f"Predicted quality out of range: {data['predicted_quality']}"
                    )
                    return False

                # Validate confidence range
                if not (0 <= data["prediction_confidence"] <= 1):
                    logger.error(
                        f"Confidence out of range: {data['prediction_confidence']}"
                    )
                    return False

                logger.info("✅ Single prediction test passed")
                return True
            else:
                logger.error(f"Single prediction failed: {response.status_code}")
                logger.error(f"Response: {response.text}")
                return False

        except Exception as e:
            logger.error(f"Single prediction test failed: {e}")
            return False

    def test_batch_prediction(self, batch_size: int = 5) -> bool:
        """Test batch wine quality prediction."""
        logger.info(f"Testing batch prediction with {batch_size} samples...")

        # Generate sample wine data
        wines = []
        for i in range(batch_size):
            wine = {
                "fixed_acidity": round(random.uniform(6.0, 12.0), 2),
                "volatile_acidity": round(random.uniform(0.2, 0.8), 3),
                "citric_acid": round(random.uniform(0.0, 0.6), 3),
                "residual_sugar": round(random.uniform(1.0, 8.0), 2),
                "chlorides": round(random.uniform(0.04, 0.15), 4),
                "free_sulfur_dioxide": round(random.uniform(5.0, 40.0), 1),
                "total_sulfur_dioxide": round(random.uniform(20.0, 150.0), 1),
                "density": round(random.uniform(0.992, 1.002), 6),
                "pH": round(random.uniform(2.9, 3.8), 2),
                "sulphates": round(random.uniform(0.4, 1.2), 3),
                "alcohol": round(random.uniform(8.5, 14.0), 1),
            }
            wines.append(wine)

        batch_request = {"wines": wines, "include_details": True}

        try:
            start_time = time.time()
            response = self.session.post(
                f"{self.base_url}/predict/batch", json=batch_request
            )
            end_time = time.time()

            if response.status_code == 200:
                data = response.json()
                processing_time = end_time - start_time

                logger.info(f"Batch processing time: {processing_time:.2f}s")
                logger.info(
                    f"Server processing time: {data['processing_time_seconds']:.2f}s"
                )
                logger.info(f"Predictions count: {len(data['predictions'])}")
                logger.info(
                    f"Average confidence: {data['summary']['average_confidence']:.3f}"
                )
                logger.info(
                    f"Quality distribution: {data['summary']['quality_distribution']}"
                )

                # Validate response
                if len(data["predictions"]) != batch_size:
                    logger.error(
                        f"Expected {batch_size} predictions, got {len(data['predictions'])}"
                    )
                    return False

                # Validate each prediction
                for i, pred in enumerate(data["predictions"]):
                    if not (3 <= pred["predicted_quality"] <= 8):
                        logger.error(f"Prediction {i}: quality out of range")
                        return False

                    if not (0 <= pred["prediction_confidence"] <= 1):
                        logger.error(f"Prediction {i}: confidence out of range")
                        return False

                logger.info("✅ Batch prediction test passed")
                return True
            else:
                logger.error(f"Batch prediction failed: {response.status_code}")
                logger.error(f"Response: {response.text}")
                return False

        except Exception as e:
            logger.error(f"Batch prediction test failed: {e}")
            return False

    def test_invalid_input(self) -> bool:
        """Test API behavior with invalid input."""
        logger.info("Testing invalid input handling...")

        # Test with missing fields
        invalid_wine = {
            "fixed_acidity": 7.8,
            "volatile_acidity": 0.6,
            # Missing other required fields
        }

        try:
            response = self.session.post(f"{self.base_url}/predict", json=invalid_wine)

            if response.status_code == 422:  # Validation error
                logger.info("✅ Invalid input correctly rejected")
                return True
            else:
                logger.error(f"Expected validation error, got: {response.status_code}")
                return False

        except Exception as e:
            logger.error(f"Invalid input test failed: {e}")
            return False

    def test_performance(self, num_requests: int = 10) -> bool:
        """Test API performance with multiple requests."""
        logger.info(f"Testing performance with {num_requests} requests...")

        sample_wine = {
            "fixed_acidity": 7.8,
            "volatile_acidity": 0.6,
            "citric_acid": 0.04,
            "residual_sugar": 2.3,
            "chlorides": 0.092,
            "free_sulfur_dioxide": 15.0,
            "total_sulfur_dioxide": 54.0,
            "density": 0.997,
            "pH": 3.26,
            "sulphates": 0.65,
            "alcohol": 9.8,
        }

        response_times = []
        successful_requests = 0

        try:
            for i in range(num_requests):
                start_time = time.time()
                response = self.session.post(
                    f"{self.base_url}/predict", json=sample_wine
                )
                end_time = time.time()

                response_time = end_time - start_time
                response_times.append(response_time)

                if response.status_code == 200:
                    successful_requests += 1

                if i % 5 == 0:
                    logger.info(f"Completed {i + 1}/{num_requests} requests")

            # Calculate statistics
            avg_response_time = sum(response_times) / len(response_times)
            max_response_time = max(response_times)
            min_response_time = min(response_times)
            success_rate = successful_requests / num_requests * 100

            logger.info("Performance test results:")
            logger.info(f"  Success rate: {success_rate:.1f}%")
            logger.info(f"  Average response time: {avg_response_time:.3f}s")
            logger.info(f"  Min response time: {min_response_time:.3f}s")
            logger.info(f"  Max response time: {max_response_time:.3f}s")
            logger.info(
                f"  Requests per second: {num_requests / sum(response_times):.1f}"
            )

            if success_rate >= 95 and avg_response_time < 1.0:
                logger.info("✅ Performance test passed")
                return True
            else:
                logger.warning("⚠️ Performance test had issues")
                return False

        except Exception as e:
            logger.error(f"Performance test failed: {e}")
            return False

    def run_all_tests(self) -> bool:
        """Run all API tests."""
        logger.info("=" * 50)
        logger.info("Starting Wine Quality API Tests")
        logger.info("=" * 50)

        # Wait for API to be available
        if not self.wait_for_api():
            logger.error("❌ API is not available")
            return False

        tests = [
            ("Root Endpoint", self.test_root_endpoint),
            ("Health Check", self.test_health_endpoint),
            ("Model Info", self.test_model_info_endpoint),
            ("Single Prediction", self.test_single_prediction),
            ("Batch Prediction", self.test_batch_prediction),
            ("Invalid Input", self.test_invalid_input),
            ("Performance", self.test_performance),
        ]

        passed_tests = 0
        total_tests = len(tests)

        for test_name, test_func in tests:
            logger.info(f"\n--- Testing: {test_name} ---")
            try:
                if test_func():
                    passed_tests += 1
                    logger.info(f"✅ {test_name} PASSED")
                else:
                    logger.error(f"❌ {test_name} FAILED")
            except Exception as e:
                logger.error(f"❌ {test_name} FAILED with exception: {e}")

        logger.info("\n" + "=" * 50)
        logger.info(f"TEST RESULTS: {passed_tests}/{total_tests} tests passed")
        logger.info("=" * 50)

        if passed_tests == total_tests:
            logger.info("🎉 All tests passed!")
            return True
        else:
            logger.error(f"💥 {total_tests - passed_tests} tests failed")
            return False


def main():
    """Main function to run API tests."""
    import argparse

    parser = argparse.ArgumentParser(description="Wine Quality API Test Client")
    parser.add_argument(
        "--url",
        default="http://localhost:8000",
        help="API base URL (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Wait for API to become available before testing",
    )

    args = parser.parse_args()

    # Create tester
    tester = WineQualityAPITester(args.url)

    # Run tests
    success = tester.run_all_tests()

    # Exit with appropriate code
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
