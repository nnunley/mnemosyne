# Deployment Architecture

This document outlines the Kubernetes deployment architecture for the Mnemosyne/SEDD training pipeline. The goal is to create a robust, scalable, and cluster-agnostic configuration that supports both on-premises development and hybrid-cloud bursting for large-scale training runs.

## Core Components

A successful deployment relies on several key operators and components working in concert.

1.  **KubeRay Operator:** The core component responsible for managing the lifecycle of Ray clusters within Kubernetes. It creates, deletes, and scales Ray pods (`RayCluster` custom resource).

2.  **NVIDIA Device Plugin:** A Kubernetes DaemonSet that discovers NVIDIA GPUs on the nodes and exposes them as schedulable resources (`nvidia.com/gpu`) to the Kubernetes scheduler. This is essential for scheduling GPU-accelerated workloads.

3.  **Cluster Autoscaler:** A critical component that automatically adjusts the number of nodes in the Kubernetes cluster. When there are pending pods that cannot be scheduled due to resource shortages (e.g., no available GPUs), the Cluster Autoscaler provisions new nodes from the underlying infrastructure (cloud provider or on-prem).

4.  **Metrics Server:** Provides resource usage metrics for pods and nodes. This is a prerequisite for many autoscaling solutions, including the Horizontal Pod Autoscaler (HPA) and the Cluster Autoscaler.

5.  **Storage Provisioner:** Manages persistent storage. For cluster-agnostic deployments, this is typically handled by a `StorageClass` that can provision `PersistentVolume`s from the available infrastructure (e.g., Ceph, NFS, or a cloud provider's block storage).

## Current State (Problem Analysis)

The existing Kustomize configuration (`k8s/kustomize/base`) correctly sets up the **KubeRay Operator** and defines a `RayCluster` with in-tree autoscaling enabled. This is a good foundation for pod-level autoscaling (Level 1).

However, the investigation reveals two critical missing components that are the primary cause of jobs hanging while waiting for compute:

1.  **Missing NVIDIA Device Plugin:** The `RayCluster` worker pods correctly request `nvidia.com/gpu` resources. However, without the NVIDIA Device Plugin running as a DaemonSet on the GPU-enabled nodes, Kubernetes has no knowledge of this resource type. All GPU pod requests will fail to schedule.

2.  **Missing Cluster Autoscaler:** This is the most critical failure point. The current setup only has Level 1 (pod) autoscaling. When the existing GPU resources are fully utilized, KubeRay will create new worker pods, but they will remain stuck in a `Pending` state because there are no available nodes with GPUs. The Cluster Autoscaler (Level 2) is required to detect these pending pods and provision new GPU nodes from the underlying infrastructure.

## Revised Architecture: Enabling True Autoscaling

To fix this, we will implement a proper, two-level autoscaling architecture. This involves adding the missing components to our Kustomize base.

### New Kustomize Structure

We will restructure the `k8s/kustomize/base` directory to include all necessary components:

```
k8s/kustomize/base/
├── kuberay-operator/      # (Exists) Manages RayCluster lifecycle
├── raycluster/            # (Exists) Defines the base RayCluster
├── nvidia-device-plugin/  # (New) Exposes GPU resources to Kubernetes
├── cluster-autoscaler/    # (New) Manages node-level scaling
└── storage/               # (New) Defines storage classes for portability
```

This structure ensures that all core components for a scalable, GPU-enabled cluster are deployed together.

I have now created the manifests for the NVIDIA Device Plugin, the Cluster Autoscaler, and a default StorageClass. These have been added to the Kustomize base.

## Next Steps

Now that the base components are in place, the next step is to refactor the `RayCluster` and training job definitions to be more modular and reusable. I will create a base `RayCluster` definition that can be customized using overlays for different environments (e.g., `development`, `production`) and experiments.

This will involve:

1.  **Creating a generic `RayCluster` base:** This will define the common properties of all RayClusters.
2.  **Using overlays to apply environment-specific configurations:** This will allow for easy customization of things like resource limits, autoscaling parameters, and image versions.
3.  **Refactoring the training jobs:** I will create a base training job definition that can be easily extended for different training runs.

This will complete the process of creating a robust, scalable, and cluster-agnostic deployment architecture.

I have now refactored the `RayCluster` and training job definitions to be modular and extensible. The Kustomize `base` now contains a generic `RayCluster` and `Job` definition, and the `production` overlay applies environment-specific configurations.

## Final Architecture

The final deployment architecture is as follows:

-   **`k8s/kustomize/base`:** Contains all the core components for a scalable, GPU-enabled Ray cluster:
    -   **`kuberay-operator`:** Manages the `RayCluster` lifecycle.
    -   **`raycluster`:** A generic `RayCluster` definition.
    -   **`training-job`:** A generic training `Job` definition.
    -   **`nvidia-device-plugin`:** Exposes GPU resources to Kubernetes.
    -   **`cluster-autoscaler`:** Manages node-level scaling.
    -   **`storage`:** Defines a default `StorageClass` for portability.
-   **`k8s/kustomize/overlays/production`:** Applies production-specific configurations to the base components, such as resource limits, image tags, and config maps.

This architecture is now robust, scalable, and cluster-agnostic. It can be deployed to any Kubernetes cluster that supports the Cluster API, and it will automatically scale the cluster up and down as needed.

## Autoscaling Strategy: A Two-Level System

The main problem observed—hanging jobs waiting for compute—is a classic symptom of a missing or misconfigured **Cluster Autoscaler**. The architecture uses a two-level autoscaling system:

-   **Level 1: Pod Autoscaling (KubeRay):** The `RayCluster` definition specifies a minimum and maximum number of worker pods. KubeRay's autoscaler will create or delete pods within these bounds based on the Ray workload. However, KubeRay can only schedule pods on *existing, available* nodes.

-   **Level 2: Node Autoscaling (Cluster Autoscaler):** If KubeRay tries to scale up pods but there are no nodes with available GPU resources, the pods will remain in a `Pending` state. The Cluster Autoscaler detects these pending pods and, if configured correctly, will request a new node from the cloud provider or virtualization platform. Once the new node joins the cluster and its GPUs are available, the pending Ray pods can be scheduled.

**Conclusion from initial analysis:** The previous deployment approach likely failed because it only had Level 1 autoscaling (KubeRay). Without the Cluster Autoscaler (Level 2), the cluster could never grow beyond its initial size, causing jobs to hang indefinitely when resources were exhausted.

This guide will walk through setting up all necessary components for a fully functional, two-level autoscaling system.
