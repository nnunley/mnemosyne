#!/usr/bin/env python3
"""List SeaweedFS checkpoints"""

from datetime import datetime

import boto3
from botocore.config import Config

# Configuration
endpoint_url = "http://<gpu-host>:30833"
access_key = "mnemosyne"
secret_key = "<S3_SECRET>"

# Create S3 client
s3_client = boto3.client(
    "s3",
    endpoint_url=endpoint_url,
    aws_access_key_id=access_key,
    aws_secret_access_key=secret_key,
    region_name="us-east-1",
    config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
)

print("🔍 Listing SeaweedFS Buckets and Checkpoints")
print("=" * 70)

# List all buckets
try:
    buckets = s3_client.list_buckets()
    print(f"\n📦 Found {len(buckets['Buckets'])} buckets:")

    for bucket in buckets["Buckets"]:
        bucket_name = bucket["Name"]
        print(f"\n  Bucket: {bucket_name}")
        print(f"  Created: {bucket['CreationDate']}")

        # List objects in bucket
        try:
            objects = s3_client.list_objects_v2(Bucket=bucket_name, MaxKeys=100)

            if "Contents" in objects:
                print(f"  Objects: {len(objects['Contents'])}")

                # Show first few objects
                for i, obj in enumerate(objects["Contents"][:10]):
                    size_kb = obj["Size"] / 1024
                    print(
                        f"    - {obj['Key']} ({size_kb:.1f} KB) - {obj['LastModified'].strftime('%Y-%m-%d %H:%M:%S')}"
                    )

                if len(objects["Contents"]) > 10:
                    print(f"    ... and {len(objects['Contents']) - 10} more objects")
            else:
                print("  Objects: 0 (empty bucket)")

        except Exception as e:
            print(f"  Error listing objects: {e}")

except Exception as e:
    print(f"❌ Error listing buckets: {e}")

print("\n" + "=" * 70)
