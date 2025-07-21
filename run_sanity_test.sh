#!/bin/bash

S3_BUCKET_NAME="sedd-datasets"
S3_OBJECT_KEY="sanity_test_logs/$(date +%Y%m%d_%H%M%S)_sanity_test_gpu_mount_fast.log"

echo "Running sanity test and uploading logs to s3://${S3_BUCKET_NAME}/${S3_OBJECT_KEY}"

kubectl exec -it -n ray-cluster sedd-ray-cluster-head -c ray-head -- env S3_BUCKET_NAME="${S3_BUCKET_NAME}" S3_OBJECT_KEY="${S3_OBJECT_KEY}" python /tmp/sanity_test_gpu_mount_fast.py
