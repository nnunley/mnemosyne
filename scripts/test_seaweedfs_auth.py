#!/usr/bin/env python3
"""Test SeaweedFS S3 authentication"""

import sys

import boto3
from botocore.config import Config

# Test configurations
configs = [
    {"name": "Config 1: admin/admin", "access_key": "admin", "secret_key": "admin"},
    {
        "name": "Config 2: mnemosyne credentials",
        "access_key": "mnemosyne",
        "secret_key": "<S3_SECRET>",
    },
    {"name": "Config 3: empty credentials", "access_key": "", "secret_key": ""},
]

# SeaweedFS endpoints to test
endpoints = [
    "http://<gpu-host>:30833",  # NodePort external
    "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333",  # Internal
    "http://seaweedfs-s3-external.seaweedfs.svc.cluster.local:8333",  # External service name
]


def test_s3_connection(endpoint, access_key, secret_key):
    """Test S3 connection with given credentials"""
    try:
        s3_client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name="us-east-1",
            config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
        )

        # Try to list buckets
        buckets = s3_client.list_buckets()
        print(f"✅ SUCCESS - Found {len(buckets.get('Buckets', []))} buckets")

        # Try to create a test bucket
        test_bucket = "test-auth-check"
        try:
            s3_client.create_bucket(Bucket=test_bucket)
            print(f"✅ Created bucket: {test_bucket}")
            s3_client.delete_bucket(Bucket=test_bucket)
            print(f"✅ Deleted bucket: {test_bucket}")
        except Exception as e:
            if "BucketAlreadyExists" in str(e):
                print(f"⚠️  Bucket {test_bucket} already exists")
            else:
                print(f"❌ Bucket operation failed: {e}")

        return True
    except Exception as e:
        print(f"❌ FAILED - {type(e).__name__}: {e}")
        return False


print("🔍 Testing SeaweedFS S3 Authentication\n")

# Test from local machine
print("Testing from local machine...")
for config in configs:
    print(f"\n{config['name']}:")
    for endpoint in endpoints[:1]:  # Only test external endpoint locally
        print(f"  Endpoint: {endpoint}")
        test_s3_connection(endpoint, config["access_key"], config["secret_key"])

print("\n" + "=" * 70)
print("To test from within the cluster, run:")
print("kubectl run test-seaweedfs --rm -it --image=python:3.11-slim --restart=Never -- python")
