# Diagnosing and Optimizing Ray Cluster for ML Training

## Abstract
This paper details the diagnostic process and ongoing optimization efforts for a Kubernetes-managed Ray cluster, specifically addressing issues encountered during the execution of a GPU and mount sanity test script. Initial observations of script hanging and verbose output led to a deeper investigation into resource allocation and image management within the cluster. The primary challenges identified include GPU resource contention and image pull failures from a local container registry, necessitating a strategic reconfiguration of the K3s environment and associated build processes.

## 1. Introduction
The objective is to ensure a robust and efficient Ray cluster environment for machine learning training sessions. A `sanity_test_gpu_mount_fast.py` script was developed to quickly verify GPU availability, `/fast` directory writability, and code mounting within Ray worker pods. Initial execution revealed unexpected prolonged execution times and excessive logging, prompting a systematic diagnostic approach.

## 2. Initial Script Enhancement and Observation
To improve observability, the `sanity_test_gpu_mount_fast.py` script was enhanced to include detailed progress logging and an automated S3 log upload mechanism. This modification aimed to provide clearer insights into the script's execution phases and facilitate log collection for post-mortem analysis.

Upon re-execution, the script continued to exhibit prolonged execution, characterized by Ray's internal monitoring output (Task Event stats, IO Service Stats) indicating a persistent wait for a remote task to complete. This suggested a fundamental issue with Ray's ability to schedule or execute the GPU-dependent remote function.

## 3. Root Cause Analysis: GPU Resource Contention
Investigation began with examining the Kubernetes pod statuses within the `ray-cluster` namespace using `kubectl get pods`. This revealed several pods in `Pending`, `Error`, or `ImagePullBackOff` states, with a critical observation being a `sedd-ray-cluster-gpu-workers-worker` pod stuck in `Pending` for an extended duration.

Further analysis using `kubectl describe pod <pending-gpu-worker-pod>` confirmed the reason for pending status: "Insufficient nvidia.com/gpu". This indicated a lack of available GPU resources for the pod to be scheduled.

A subsequent check of the node's resource allocation via `kubectl describe node ndn-master` (the sole node in the cluster) confirmed that while the node possessed 2 GPUs and the NVIDIA Device Plugin was correctly reporting them, both GPUs were fully allocated to other existing Ray worker pods (`sedd-ray-efficient-gpu-workers-worker-sxfxh` and `sedd-ray-efficient-gpu-workers-worker-t28bx`). This explained the resource contention.

## 4. Resolution Attempt: Freeing GPU Resources
To free up GPU resources for the sanity test, the two active GPU-consuming Ray worker pods were terminated using `kubectl delete pod`. This action was intended to allow the pending GPU worker pod to acquire the necessary resources and proceed with its initialization.

## 5. New Challenge: Image Pull Failure
Following the termination of the GPU-consuming pods, the `sedd-ray-cluster-gpu-workers-worker` pod transitioned from `Pending` to `Init:ErrImagePull`. Describing this pod revealed the specific error: "pull access denied, repository does not exist or may require authorization: server message: insufficient_scope: authorization failed" for the image `ray-ml-sedd:latest`.

This error points to an issue with Kubernetes's ability to pull the required container image. Given that `ray-ml-sedd:latest` is a custom image, the problem likely stems from:
*   The image not being present in the default Docker Hub.
*   The image being hosted in a local or private registry that Kubernetes cannot access or authenticate with.
*   The local registry being insecure (HTTP) and K3s not being configured to trust it.

Analysis of the `build-ray-ml-image.sh` script confirmed that the image is intended to be pushed to a local registry at `as6604t-b9cb.local:5100`.

## 6. Current Solution Path: K3s Registry Configuration
The current strategy focuses on correctly configuring K3s to utilize a local container caching pull-through registry. This involves:
1.  **Ensuring a local Docker Registry is running** on the `ndn-master` node (e.g., on port 5000).
2.  **Configuring K3s's `registries.yaml`** (`/etc/rancher/k3s/registries.yaml`) to mirror `docker.io` through this local registry and to treat the local registry as insecure if it's running over HTTP.
3.  **Updating the `build-ray-ml-image.sh` script** to push the `ray-ml-sedd:latest` image to this newly configured local registry (`<gpu-host>:5000`).

This approach aims to resolve the `ErrImagePull` issue by ensuring the custom image is accessible to Kubernetes and by optimizing future image pulls through a local cache.

## 7. Conclusion
The diagnostic journey has evolved from a simple script hang to a multi-faceted problem involving Kubernetes resource management and container image distribution. By systematically addressing GPU allocation and now focusing on proper K3s registry configuration, the goal is to establish a stable and efficient Ray cluster capable of executing ML training workloads without persistent infrastructure-related impediments. The next steps involve implementing the K3s registry configuration and verifying image pull success.
