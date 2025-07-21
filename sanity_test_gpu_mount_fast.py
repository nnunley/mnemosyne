import logging
import os
import tempfile
from datetime import datetime

import boto3
import ray
import torch

# Configure logging to both console and file
log_file_path = "sanity_test_gpu_mount_fast.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler(log_file_path), logging.StreamHandler()],
)


def upload_log_to_s3(log_file_path, bucket_name, object_name):
    """Uploads a file to an S3 bucket."""
    s3_client = boto3.client("s3")
    try:
        logging.info(f"Attempting to upload {log_file_path} to s3://{bucket_name}/{object_name}")
        s3_client.upload_file(log_file_path, bucket_name, object_name)
        logging.info(f"Successfully uploaded {log_file_path} to S3.")
    except Exception as e:
        logging.error(f"Failed to upload log file to S3: {e}")


@ray.remote(num_gpus=1)
def run_gpu_and_mount_test():
    results = {}

    logging.info("Starting GPU availability test...")
    # 1. GPU availability test
    results["gpu_available"] = torch.cuda.is_available()
    if results["gpu_available"]:
        results["gpu_name"] = torch.cuda.get_device_name(0)
        results["gpu_count"] = torch.cuda.device_count()
        logging.info(f"GPU test complete. Found {results['gpu_count']} GPUs: {results['gpu_name']}")
    else:
        results["gpu_name"] = "N/A"
        results["gpu_count"] = 0
        logging.warning("GPU test complete. No GPUs found.")

    logging.info("Starting /fast directory access test...")
    # 2. /fast directory access test
    fast_path = "/fast"
    results["fast_path_exists"] = os.path.exists(fast_path)
    results["fast_path_writable"] = False
    if results["fast_path_exists"]:
        try:
            # Create a temporary file in /fast to test writeability
            with tempfile.NamedTemporaryFile(dir=fast_path, delete=True) as tmpfile:
                tmpfile.write(b"test_data")
                tmpfile.flush()
            results["fast_path_writable"] = True
            logging.info(f"/fast directory test complete. /fast exists and is writable.")
        except Exception as e:
            results["fast_path_writable"] = False
            results["fast_path_write_error"] = str(e)
            logging.error(f"/fast directory test complete. /fast exists but is not writable: {e}")
    else:
        logging.warning("/fast directory test complete. /fast does not exist.")

    logging.info("Starting code mounting check (current working directory)...")
    # 3. Code mounting check (current working directory)
    results["current_working_directory"] = os.getcwd()
    results["script_path"] = os.path.abspath(__file__)
    logging.info(
        f"Code mounting check complete. Current working directory: {results['current_working_directory']}"
    )

    return results


if __name__ == "__main__":
    s3_bucket_name = os.environ.get("S3_BUCKET_NAME")
    s3_object_key = os.environ.get("S3_OBJECT_KEY")

    logging.info(f"Starting sanity test. Output will be logged to {log_file_path}")
    try:
        ray.init(address="auto")
        logging.info("Ray initialized successfully.")
    except Exception as e:
        logging.error(f"Failed to initialize Ray: {e}")
        logging.error("Please ensure Ray cluster is running and accessible.")
        exit(1)

    logging.info("Running GPU and mount tests on a Ray remote worker...")
    future = run_gpu_and_mount_test.remote()
    test_results = ray.get(future)

    logging.info("\n--- Sanity Test Results ---")
    for key, value in test_results.items():
        logging.info(f"{key}: {value}")

    # Summarize
    logging.info("\n--- Summary ---")
    if (
        test_results["gpu_available"]
        and test_results["fast_path_writable"]
        and "/diffusion_model" in test_results["current_working_directory"]
    ):
        logging.info(
            "All sanity checks passed! GPUs are accessible, /fast is writable, and code is mounted correctly."
        )
    else:
        logging.warning("Some sanity checks failed. Please review the results above.")

    if s3_bucket_name and s3_object_key:
        upload_log_to_s3(log_file_path, s3_bucket_name, s3_object_key)

    ray.shutdown()
    logging.info("Ray shut down.")
