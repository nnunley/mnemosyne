"""
Pulumi configuration for Ray Cluster
"""
import pulumi_kubernetes as k8s

import pulumi

# Configuration
config = pulumi.Config()
namespace_name = config.get("namespace", "ray-cluster")
python_version = config.get("python_version", "3.13")
ray_version = config.get("ray_version", "2.8.0")
worker_replicas = config.get_int("worker_replicas", 1)
gpu_enabled = config.get_bool("gpu_enabled", True)

# Create namespace
namespace = k8s.core.v1.Namespace(
    "ray-cluster",
    metadata=k8s.meta.v1.ObjectMetaArgs(
        name=namespace_name, labels={"app": "ray-cluster", "environment": pulumi.get_stack()}
    ),
)

# Storage configuration
storage_config = k8s.core.v1.ConfigMap(
    "storage-config",
    metadata=k8s.meta.v1.ObjectMetaArgs(name="storage-config", namespace=namespace.metadata.name),
    data={
        "MINIO_ENDPOINT": "<nas-host>:9000",
        "REDIS_ENDPOINT": "<nas-host>:6379",
        "RAY_ADDRESS": "ray://localhost:10001",
    },
)

# Ray head deployment
ray_head = k8s.apps.v1.Deployment(
    "ray-head",
    metadata=k8s.meta.v1.ObjectMetaArgs(name="ray-head", namespace=namespace.metadata.name),
    spec=k8s.apps.v1.DeploymentSpecArgs(
        replicas=1,
        selector=k8s.meta.v1.LabelSelectorArgs(match_labels={"app": "ray-head"}),
        template=k8s.core.v1.PodTemplateSpecArgs(
            metadata=k8s.meta.v1.ObjectMetaArgs(labels={"app": "ray-head"}),
            spec=k8s.core.v1.PodSpecArgs(
                containers=[
                    k8s.core.v1.ContainerArgs(
                        name="ray-head",
                        image=f"python:{python_version}-slim",
                        command=["/bin/bash", "-c"],
                        args=[
                            "pip install ray[default] torch && "
                            "ray start --head --dashboard-host=0.0.0.0 && "
                            "tail -f /dev/null"
                        ],
                        ports=[
                            k8s.core.v1.ContainerPortArgs(container_port=6379),
                            k8s.core.v1.ContainerPortArgs(container_port=8265),
                            k8s.core.v1.ContainerPortArgs(container_port=10001),
                        ],
                        env_from=[
                            k8s.core.v1.EnvFromSourceArgs(
                                config_map_ref=k8s.core.v1.ConfigMapEnvSourceArgs(
                                    name=storage_config.metadata.name
                                )
                            )
                        ],
                        resources=k8s.core.v1.ResourceRequirementsArgs(
                            requests={"memory": "4Gi", "cpu": "2"},
                            limits={"memory": "8Gi", "cpu": "4"},
                        ),
                    )
                ]
            ),
        ),
    ),
)

# Ray worker deployment (with GPU)
ray_worker = k8s.apps.v1.Deployment(
    "ray-worker-gpu",
    metadata=k8s.meta.v1.ObjectMetaArgs(name="ray-worker-gpu", namespace=namespace.metadata.name),
    spec=k8s.apps.v1.DeploymentSpecArgs(
        replicas=worker_replicas,
        selector=k8s.meta.v1.LabelSelectorArgs(match_labels={"app": "ray-worker-gpu"}),
        template=k8s.core.v1.PodTemplateSpecArgs(
            metadata=k8s.meta.v1.ObjectMetaArgs(labels={"app": "ray-worker-gpu"}),
            spec=k8s.core.v1.PodSpecArgs(
                containers=[
                    k8s.core.v1.ContainerArgs(
                        name="ray-worker",
                        image=f"python:{python_version}-slim",
                        command=["/bin/bash", "-c"],
                        args=[
                            "pip install ray[default] torch && "
                            "ray start --address=ray-head-service:6379 && "
                            "tail -f /dev/null"
                        ],
                        env_from=[
                            k8s.core.v1.EnvFromSourceArgs(
                                config_map_ref=k8s.core.v1.ConfigMapEnvSourceArgs(
                                    name=storage_config.metadata.name
                                )
                            )
                        ],
                        resources=k8s.core.v1.ResourceRequirementsArgs(
                            requests={
                                "memory": "8Gi",
                                "cpu": "4",
                                "nvidia.com/gpu": "1" if gpu_enabled else "0",
                            },
                            limits={
                                "memory": "16Gi",
                                "cpu": "8",
                                "nvidia.com/gpu": "1" if gpu_enabled else "0",
                            },
                        ),
                    )
                ]
            ),
        ),
    ),
)

# Service
ray_service = k8s.core.v1.Service(
    "ray-head-service",
    metadata=k8s.meta.v1.ObjectMetaArgs(name="ray-head-service", namespace=namespace.metadata.name),
    spec=k8s.core.v1.ServiceSpecArgs(
        type="NodePort",
        selector={"app": "ray-head"},
        ports=[
            k8s.core.v1.ServicePortArgs(name="client", port=10001, node_port=30001),
            k8s.core.v1.ServicePortArgs(name="dashboard", port=8265, node_port=30265),
            k8s.core.v1.ServicePortArgs(name="redis", port=6379, node_port=30379),
        ],
    ),
)

# Exports
pulumi.export("dashboard_url", "http://<gpu-host>:30265")
pulumi.export("ray_address", "ray://<gpu-host>:30001")
pulumi.export("namespace", namespace.metadata.name)
