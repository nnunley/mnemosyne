#!/usr/bin/env python3
"""
Model Registry setup for SEDD+Mercury training pipeline.
Handles model versioning, staging, and deployment workflows.
"""

import mlflow
import mlflow.pytorch
from mlflow.tracking import MlflowClient
import torch
import json
import os
from datetime import datetime
from typing import Dict, List, Optional

class SEDDModelRegistry:
    def __init__(self, tracking_uri: str = "http://<gpu-host>:30500"):
        self.tracking_uri = tracking_uri
        mlflow.set_tracking_uri(tracking_uri)
        self.client = MlflowClient()
        
        # Model names in our pipeline
        self.models = {
            "sedd-base": "SEDD Base Language Model",
            "sedd-mercury": "SEDD+Mercury Parallel Generation", 
            "sedd-production": "Production-Ready SEDD Model"
        }
    
    def register_stage_model(
        self, 
        stage: int,
        run_id: str, 
        model_name: str,
        description: str = None,
        tags: Dict = None
    ) -> str:
        """Register a model from a training stage."""
        
        model_uri = f"runs:/{run_id}/stage{stage}_model"
        
        if description is None:
            description = f"Stage {stage} model from training run {run_id[:8]}"
        
        default_tags = {
            "stage": str(stage),
            "framework": "pytorch",
            "architecture": "transformer",
            "model_type": "diffusion_lm",
            "created_date": datetime.now().isoformat()
        }
        
        if tags:
            default_tags.update(tags)
        
        try:
            # Register the model
            model_version = mlflow.register_model(
                model_uri=model_uri,
                name=model_name,
                tags=default_tags
            )
            
            # Add description
            self.client.update_model_version(
                name=model_name,
                version=model_version.version,
                description=description
            )
            
            print(f"✅ Registered {model_name} v{model_version.version}")
            print(f"   Stage: {stage}")
            print(f"   Run ID: {run_id}")
            print(f"   Description: {description}")
            
            return model_version.version
            
        except Exception as e:
            print(f"❌ Failed to register model: {e}")
            return None
    
    def promote_model(
        self, 
        model_name: str, 
        version: str, 
        stage: str,
        archive_existing: bool = True
    ) -> bool:
        """Promote a model to a new stage."""
        
        valid_stages = ["Staging", "Production", "Archived"]
        if stage not in valid_stages:
            raise ValueError(f"Stage must be one of {valid_stages}")
        
        try:
            # Archive existing production models if requested
            if stage == "Production" and archive_existing:
                current_prod = self.client.get_latest_versions(
                    model_name, 
                    stages=["Production"]
                )
                
                for model in current_prod:
                    self.client.transition_model_version_stage(
                        name=model_name,
                        version=model.version,
                        stage="Archived"
                    )
                    print(f"📦 Archived {model_name} v{model.version}")
            
            # Promote new model
            self.client.transition_model_version_stage(
                name=model_name,
                version=version,
                stage=stage
            )
            
            print(f"🚀 Promoted {model_name} v{version} to {stage}")
            return True
            
        except Exception as e:
            print(f"❌ Failed to promote model: {e}")
            return False
    
    def get_production_model(self, model_name: str) -> Optional[Dict]:
        """Get the current production model."""
        try:
            production_models = self.client.get_latest_versions(
                model_name, 
                stages=["Production"]
            )
            
            if production_models:
                model = production_models[0]
                return {
                    "name": model.name,
                    "version": model.version,
                    "run_id": model.run_id,
                    "model_uri": f"models:/{model.name}/{model.version}",
                    "stage": model.current_stage,
                    "description": model.description,
                    "tags": model.tags
                }
            return None
            
        except Exception as e:
            print(f"❌ Failed to get production model: {e}")
            return None
    
    def load_production_model(self, model_name: str, device: str = "cpu"):
        """Load the current production model for inference."""
        prod_model = self.get_production_model(model_name)
        
        if not prod_model:
            raise ValueError(f"No production model found for {model_name}")
        
        print(f"Loading production model: {model_name} v{prod_model['version']}")
        
        try:
            # Load the model
            model_uri = prod_model["model_uri"]
            model = mlflow.pytorch.load_model(model_uri, map_location=device)
            
            print(f"✅ Loaded {model_name} v{prod_model['version']}")
            return model, prod_model
            
        except Exception as e:
            print(f"❌ Failed to load production model: {e}")
            raise
    
    def list_model_versions(self, model_name: str) -> List[Dict]:
        """List all versions of a model."""
        try:
            versions = self.client.search_model_versions(f"name='{model_name}'")
            
            model_list = []
            for version in versions:
                model_list.append({
                    "version": version.version,
                    "stage": version.current_stage,
                    "run_id": version.run_id,
                    "created": version.creation_timestamp,
                    "description": version.description,
                    "tags": version.tags
                })
            
            # Sort by version number
            model_list.sort(key=lambda x: int(x["version"]), reverse=True)
            return model_list
            
        except Exception as e:
            print(f"❌ Failed to list model versions: {e}")
            return []
    
    def create_model_card(self, model_name: str, version: str) -> Dict:
        """Generate a model card with metadata and performance info."""
        try:
            model_version = self.client.get_model_version(model_name, version)
            run = self.client.get_run(model_version.run_id)
            
            model_card = {
                "model_name": model_name,
                "version": version,
                "stage": model_version.current_stage,
                "description": model_version.description,
                "created_date": datetime.fromtimestamp(
                    model_version.creation_timestamp / 1000
                ).isoformat(),
                "tags": model_version.tags,
                "training_metrics": {
                    k: v for k, v in run.data.metrics.items()
                    if not k.startswith("worker_")
                },
                "training_params": run.data.params,
                "training_duration": run.info.end_time - run.info.start_time,
                "artifacts": [
                    artifact.path for artifact in 
                    self.client.list_artifacts(model_version.run_id)
                ]
            }
            
            return model_card
            
        except Exception as e:
            print(f"❌ Failed to create model card: {e}")
            return {}
    
    def setup_pipeline_models(self):
        """Initialize model registry for our SEDD+Mercury pipeline."""
        print("🔧 Setting up SEDD+Mercury Model Registry")
        print("=" * 50)
        
        for model_name, description in self.models.items():
            try:
                # Try to get existing model
                model = self.client.get_registered_model(model_name)
                print(f"✅ Model {model_name} already exists")
            except:
                # Create new registered model
                self.client.create_registered_model(
                    model_name, 
                    description=description
                )
                print(f"✅ Created model registry: {model_name}")
        
        print("\n📋 Model Registry Setup Complete")
        print(f"   View at: {self.tracking_uri}/#/models")

def main():
    registry = SEDDModelRegistry()
    
    # Setup model registry
    registry.setup_pipeline_models()
    
    # Example usage
    print("\n💡 Model Registry Usage Examples:")
    print("\n# Register a model from training:")
    print('registry.register_stage_model(3, "run_id", "sedd-mercury")')
    
    print("\n# Promote to production:")
    print('registry.promote_model("sedd-mercury", "1", "Production")')
    
    print("\n# Load production model:")
    print('model, info = registry.load_production_model("sedd-mercury")')
    
    print("\n# List all versions:")
    print('versions = registry.list_model_versions("sedd-mercury")')

if __name__ == "__main__":
    main()
