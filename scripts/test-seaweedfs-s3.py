#!/usr/bin/env python3
"""
Test SeaweedFS S3 connectivity and basic operations.
"""

import os

import boto3
from botocore.exceptions import ClientError


def test_seaweedfs():
    """Test basic SeaweedFS S3 operations."""
    # Configuration
    endpoint_url = os.getenv("S3_ENDPOINT_URL", "http://<gpu-host>:30333")
    access_key = os.getenv("AWS_ACCESS_KEY_ID", "admin")
    secret_key = os.getenv("AWS_SECRET_ACCESS_KEY", "admin_secret")

    print(f"🔗 Connecting to SeaweedFS at {endpoint_url}")

    # Create S3 client
    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        verify=False,  # Disable SSL verification for local testing
    )

    try:
        # List buckets
        print("\n📦 Listing buckets...")
        response = s3.list_buckets()
        buckets = response.get("Buckets", [])

        if buckets:
            for bucket in buckets:
                print(f"  - {bucket['Name']} (created: {bucket['CreationDate']})")
        else:
            print("  No buckets found")

        # Create test bucket
        test_bucket = "mnemosyne-test"
        print(f"\n🪣 Creating test bucket: {test_bucket}")
        try:
            s3.create_bucket(Bucket=test_bucket)
            print("  ✅ Bucket created successfully")
        except ClientError as e:
            if e.response["Error"]["Code"] == "BucketAlreadyOwnedByYou":
                print("  ℹ️  Bucket already exists")
            else:
                raise

        # Upload test object
        test_key = "test/hello.txt"
        test_content = "Hello from Mnemosyne!"
        print(f"\n📤 Uploading test object: {test_key}")
        s3.put_object(Bucket=test_bucket, Key=test_key, Body=test_content.encode("utf-8"))
        print("  ✅ Upload successful")

        # Read back object
        print("\n📥 Reading test object...")
        response = s3.get_object(Bucket=test_bucket, Key=test_key)
        content = response["Body"].read().decode("utf-8")
        print(f"  Content: '{content}'")

        # List objects in bucket
        print(f"\n📋 Listing objects in {test_bucket}...")
        response = s3.list_objects_v2(Bucket=test_bucket)
        objects = response.get("Contents", [])

        if objects:
            for obj in objects:
                size_kb = obj["Size"] / 1024
                print(f"  - {obj['Key']} ({size_kb:.1f} KB)")
        else:
            print("  No objects found")

        # Check mnemosyne-data bucket
        print("\n🔍 Checking mnemosyne-data bucket...")
        try:
            response = s3.list_objects_v2(Bucket="mnemosyne-data")
            objects = response.get("Contents", [])

            if objects:
                print(f"  Found {len(objects)} objects:")
                for obj in objects[:5]:  # Show first 5
                    size_mb = obj["Size"] / 1024 / 1024
                    print(f"  - {obj['Key']} ({size_mb:.1f} MB)")
                if len(objects) > 5:
                    print(f"  ... and {len(objects) - 5} more")
            else:
                print("  No data downloaded yet")
        except ClientError as e:
            if e.response["Error"]["Code"] == "NoSuchBucket":
                print("  Bucket doesn't exist yet")
            else:
                raise

        print("\n✅ SeaweedFS S3 connectivity test passed!")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    test_seaweedfs()
