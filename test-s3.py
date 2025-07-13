#!/usr/bin/env python3
"""Test MinIO S3 connectivity and basic operations."""

import boto3
from botocore.client import Config

# S3 configuration
endpoint_url = "http://as6604t-b9cb:9000"
access_key = "<MINIO_KEY>"
secret_key = "<MINIO_KEY>"

# Create S3 client
s3_client = boto3.client(
    "s3",
    endpoint_url=endpoint_url,
    aws_access_key_id=access_key,
    aws_secret_access_key=secret_key,
    config=Config(signature_version="s3v4"),
    region_name="us-east-1",
)

print("🧪 Testing MinIO S3 Connection")
print("=" * 40)

try:
    # List buckets
    print("\n📦 Listing buckets:")
    response = s3_client.list_buckets()
    for bucket in response["Buckets"]:
        print(f"  • {bucket['Name']}")

    # Test upload
    print("\n📤 Testing upload:")
    test_data = b"Hello from SEDD training!"
    s3_client.put_object(Bucket="datasets", Key="test/hello.txt", Body=test_data)
    print("  ✅ Successfully uploaded test file")

    # Test download
    print("\n📥 Testing download:")
    response = s3_client.get_object(Bucket="datasets", Key="test/hello.txt")
    content = response["Body"].read()
    print(f"  ✅ Downloaded content: {content.decode()}")

    # Cleanup
    s3_client.delete_object(Bucket="datasets", Key="test/hello.txt")
    print("\n🧹 Cleaned up test file")

    print("\n✅ All S3 tests passed!")

except Exception as e:
    print(f"\n❌ Error: {e}")
    print("\nMake sure:")
    print("  1. MinIO is running on as6604t-b9cb")
    print("  2. You can reach the NAS from this machine")
    print("  3. The buckets have been created")
