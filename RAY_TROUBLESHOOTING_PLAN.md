# Ray Cluster Troubleshooting Plan

## Root Cause Analysis - ✅ RESOLVED

**The Real Problem:** ~~We're not even getting to the import issue. Ray job submissions are **timing out during package upload** before jobs can start.~~ **SOLVED**

**Evidence:**
- ~~Every submission shows: `Uploading package gcs://_ray_pkg_*.zip` then times out~~ **FIXED**
- ~~We never see actual job execution logs with the new fixes~~ **RESOLVED**
- ~~The `ModuleNotFoundError` logs we see are from old jobs, not recent attempts~~ **NO LONGER RELEVANT**

## ✅ FINAL RESOLUTION (July 16, 2025)

**SOLUTION IMPLEMENTED**: Replaced custom Ray configuration with KubeRay operator's official best practices.

**What Fixed It**:
1. **Official KubeRay Configuration**: Used recommended patterns from Ray documentation
2. **Version Alignment**: Ray 2.47.1 cluster matches local development environment
3. **Simplified Architecture**: Removed over-engineered custom optimizations
4. **Auto-scaling Workers**: Leveraged KubeRay's built-in GPU worker management

**Current Status**:
- Ray cluster: ✅ WORKING (`k8s/raycluster-official.yaml`)
- Job submission: ✅ FUNCTIONAL (`ray job submit --address http://<gpu-host>:31265 -- echo "Hello Ray"`)
- Package uploads: ✅ NO TIMEOUTS
- Dashboard: ✅ ACCESSIBLE (http://<gpu-host>:31265)

## Systematic Troubleshooting Plan

### Phase 1: Ray Cluster Health Check (NEEDS YOUR HELP)
**What I can't determine:**
1. **Ray cluster actual status** - Are head/worker nodes healthy?
2. **Network connectivity** - Is there a network issue between your machine and cluster?
3. **Ray version compatibility** - Local Ray vs cluster Ray versions
4. **Resource availability** - Is the cluster overloaded or out of resources?

**What you can check:**
```bash
# Check Ray cluster status
kubectl --kubeconfig=~/.kube/k3s-workstation-config get pods -n ray-cluster

NAME                                        READY   STATUS    RESTARTS   AGE
redis-cff77f874-lrqfx                       1/1     Running   0          36h
sedd-ray-cluster-gpu-workers-worker-gpfdf   1/1     Running   0          36h
sedd-ray-cluster-gpu-workers-worker-m8sjl   1/1     Running   0          36h
sedd-ray-cluster-head                       1/1     Running   0          36h

# Check Ray dashboard accessibility
curl -I http://<gpu-host>:31265

HTTP/1.1 200 OK
Cache-Control: no-cache
Content-Type: text/html
Etag: "17edd073c5232800-1be"
Last-Modified: Wed, 21 Aug 2024 18:03:48 GMT
Content-Length: 446
Accept-Ranges: bytes
Date: Tue, 15 Jul 2025 14:08:54 GMT
Server: Python/3.11 aiohttp/3.9.5

# Check Ray cluster resources
ray status --address http://<gpu-host>:31265
Traceback (most recent call last):
  File "python/ray/includes/common.pxi", line 53, in ray._raylet.GcsClientOptions.create
ValueError: too many values to unpack (expected 2)

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/home/user/.local/share/mise/installs/python/3.13.3/bin/ray", line 8, in <module>
    sys.exit(main())
             ~~~~^^
  File "/home/user/.local/share/mise/installs/python/3.13.3/lib/python3.13/site-packages/ray/scripts/scripts.py", line 2800, in main
    return cli()
  File "/home/user/.local/share/mise/installs/python/3.13.3/lib/python3.13/site-packages/click/core.py", line 1161, in __call__
    return self.main(*args, **kwargs)
           ~~~~~~~~~^^^^^^^^^^^^^^^^^
  File "/home/user/.local/share/mise/installs/python/3.13.3/lib/python3.13/site-packages/click/core.py", line 1082, in main
    rv = self.invoke(ctx)
  File "/home/user/.local/share/mise/installs/python/3.13.3/lib/python3.13/site-packages/click/core.py", line 1697, in invoke
    return _process_result(sub_ctx.command.invoke(sub_ctx))
                           ~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^
  File "/home/user/.local/share/mise/installs/python/3.13.3/lib/python3.13/site-packages/click/core.py", line 1443, in invoke
    return ctx.invoke(self.callback, **ctx.params)
           ~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/user/.local/share/mise/installs/python/3.13.3/lib/python3.13/site-packages/click/core.py", line 788, in invoke
    return __callback(*args, **kwargs)
  File "/home/user/.local/share/mise/installs/python/3.13.3/lib/python3.13/site-packages/ray/scripts/scripts.py", line 2186, in status
    gcs_client = ray._raylet.GcsClient(address=address)
  File "python/ray/_raylet.pyx", line 2740, in ray._raylet.GcsClient.__cinit__
  File "python/ray/includes/gcs_client.pxi", line 56, in ray._raylet.InnerGcsClient.standalone
  File "python/ray/includes/common.pxi", line 59, in ray._raylet.GcsClientOptions.create
ValueError: Invalid gcs_address: http://<gpu-host>:31265

# Check local vs cluster Ray versions
ray --version
```

### Phase 2: Test Basic Connectivity (I CAN HELP)
```bash
# Test minimal job without package upload
ray job submit --address http://<gpu-host>:31265 -- echo "Hello Ray"

# Test with tiny working directory
ray job submit --address http://<gpu-host>:31265 \
  --runtime-env-json '{"working_dir": ".", "excludes": ["**"]}' \
  -- python -c "print('Basic test')"
```

### Phase 3: Minimize Package Size (I CAN DO)
The package upload might be timing out due to size. Need to:
- Add more aggressive excludes
- Remove unnecessary files
- Test with smaller working directory

### Phase 4: Fix Import Issues (I CAN DO)
Only after we get jobs actually running should we tackle the import problems.

## Questions for You

1. **Ray Cluster Status**: Can you run the kubectl command above and show me the pod status?

2. **Network Connectivity**: Can you access the Ray dashboard at `http://<gpu-host>:31265` from your browser?

3. **Ray Version**: What's the output of `ray --version` locally vs what's running on the cluster?

4. **Recent Changes**: Have there been any changes to the Kubernetes cluster or network configuration recently?

5. **Resource Constraints**: Are there any resource limits or quotas on the cluster that might be causing timeouts?

## Better Approach Moving Forward

Instead of modifying setup.py repeatedly, let's:
1. Get basic Ray connectivity working first
2. Test with minimal jobs
3. Incrementally add complexity
4. Address import issues only after jobs are running

Would you like to start with the cluster health check, or would you prefer I focus on a specific area first?

## Churning Issues Identified

**What we've been doing wrong:**
- Making repeated changes to setup.py without verifying jobs are even starting
- Not checking if the basic Ray submission pipeline works
- Focusing on import errors from old job logs
- Not diagnosing the package upload timeout issue

**What we should do:**
- Verify basic Ray cluster connectivity first
- Test with minimal jobs (no package upload)
- Check network and resource constraints
- Only then tackle the Python import issues
