#!/usr/bin/env python3
"""SeaweedFS storage backend for training metrics and model checkpoints"""

import json
import os
from datetime import datetime

import boto3
from botocore.client import Config


class SeaweedFSStorage:
    def __init__(self, endpoint_url=None, bucket_name="training-metrics"):
        # Use Kubernetes service endpoint if available, otherwise use external
        self.endpoint_url = endpoint_url or os.getenv(
            "SEAWEEDFS_S3_ENDPOINT", "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333"
        )

        # SeaweedFS doesn't require real credentials
        self.s3_client = boto3.client(
            "s3",
            endpoint_url=self.endpoint_url,
            aws_access_key_id="any",
            aws_secret_access_key="any",
            config=Config(signature_version="s3v4"),
            region_name="us-east-1",
        )

        self.bucket_name = bucket_name
        self._ensure_bucket_exists()

    def _ensure_bucket_exists(self):
        """Create bucket if it doesn't exist"""
        try:
            self.s3_client.head_bucket(Bucket=self.bucket_name)
        except:
            try:
                self.s3_client.create_bucket(Bucket=self.bucket_name)
                print(f"✅ Created bucket: {self.bucket_name}")
            except Exception as e:
                print(f"⚠️  Bucket creation failed (may already exist): {e}")

    def save_metrics(self, metrics, experiment_name="default"):
        """Save metrics to SeaweedFS"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        key = f"metrics/{experiment_name}/{timestamp}.json"

        try:
            self.s3_client.put_object(
                Bucket=self.bucket_name,
                Key=key,
                Body=json.dumps(metrics, indent=2),
                ContentType="application/json",
            )
            print(f"✅ Metrics saved to SeaweedFS: s3://{self.bucket_name}/{key}")
            return f"s3://{self.bucket_name}/{key}"
        except Exception as e:
            print(f"❌ Failed to save metrics: {e}")
            raise

    def save_checkpoint(self, model_state, epoch, experiment_name="default"):
        """Save model checkpoint to SeaweedFS"""
        import io

        import torch

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        key = f"checkpoints/{experiment_name}/epoch_{epoch}_{timestamp}.pt"

        try:
            # Serialize model to bytes
            buffer = io.BytesIO()
            torch.save(model_state, buffer)
            buffer.seek(0)

            self.s3_client.put_object(Bucket=self.bucket_name, Key=key, Body=buffer.read())
            print(f"✅ Checkpoint saved to SeaweedFS: s3://{self.bucket_name}/{key}")
            return f"s3://{self.bucket_name}/{key}"
        except Exception as e:
            print(f"❌ Failed to save checkpoint: {e}")
            raise

    def list_metrics(self, experiment_name="default"):
        """List all metrics files for an experiment"""
        prefix = f"metrics/{experiment_name}/"

        try:
            response = self.s3_client.list_objects_v2(Bucket=self.bucket_name, Prefix=prefix)

            files = []
            if "Contents" in response:
                for obj in response["Contents"]:
                    files.append(
                        {
                            "key": obj["Key"],
                            "size": obj["Size"],
                            "last_modified": obj["LastModified"].isoformat(),
                        }
                    )

            return files
        except Exception as e:
            print(f"❌ Failed to list metrics: {e}")
            return []

    def load_metrics(self, key):
        """Load metrics from SeaweedFS"""
        try:
            response = self.s3_client.get_object(Bucket=self.bucket_name, Key=key)
            return json.loads(response["Body"].read().decode("utf-8"))
        except Exception as e:
            print(f"❌ Failed to load metrics: {e}")
            raise

    def get_latest_metrics(self, experiment_name="default"):
        """Get the most recent metrics file"""
        files = self.list_metrics(experiment_name)
        if files:
            # Sort by last modified, get most recent
            latest = sorted(files, key=lambda x: x["last_modified"], reverse=True)[0]
            return self.load_metrics(latest["key"])
        return None


# Example usage
if __name__ == "__main__":
    # Test SeaweedFS connection
    storage = SeaweedFSStorage()

    # Save test metrics
    test_metrics = {"timestamp": datetime.now().isoformat(), "loss": 2.5, "accuracy": 0.85}

    storage.save_metrics(test_metrics, "test-experiment")

    # List all metrics
    print("\n📊 Available metrics:")
    for file in storage.list_metrics("test-experiment"):
        print(f"  - {file['key']} ({file['size']} bytes)")
