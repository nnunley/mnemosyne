// Jsonnet configuration for Ray Cluster
local k = import 'k8s.libsonnet';

local config = {
  name: 'ray-cluster',
  namespace: 'ray-cluster',
  pythonVersion: '3.13',
  rayVersion: '2.8.0',

  head: {
    replicas: 1,
    resources: {
      requests: { memory: '4Gi', cpu: '2' },
      limits: { memory: '8Gi', cpu: '4' }
    }
  },

  worker: {
    replicas: 1,
    gpu: { enabled: true, count: 1 },
    resources: {
      requests: { memory: '8Gi', cpu: '4', 'nvidia.com/gpu': '1' },
      limits: { memory: '16Gi', cpu: '8', 'nvidia.com/gpu': '1' }
    }
  },

  storage: {
    minio: { endpoint: '<nas-host>:9000' },
    redis: { endpoint: '<nas-host>:6379' }
  }
};

// Helper functions
local makeContainer(name, image, command, env={}, resources={}) = {
  name: name,
  image: image,
  command: command,
  env: [{ name: k, value: v } for k, v in env],
  resources: resources
};

local makeDeployment(name, containers, replicas=1) = {
  apiVersion: 'apps/v1',
  kind: 'Deployment',
  metadata: {
    name: name,
    namespace: config.namespace
  },
  spec: {
    replicas: replicas,
    selector: { matchLabels: { app: name } },
    template: {
      metadata: { labels: { app: name } },
      spec: { containers: containers }
    }
  }
};

// Generate Ray head deployment
local rayHead = makeDeployment(
  'ray-head',
  [makeContainer(
    'ray-head',
    'python:' + config.pythonVersion + '-slim',
    ['/bin/bash', '-c', 'ray start --head --dashboard-host=0.0.0.0 && tail -f /dev/null'],
    {
      PYTHONPATH: '/app',
      RAY_DISABLE_IMPORT_WARNING: '1'
    },
    config.head.resources
  )],
  config.head.replicas
);

// Generate Ray worker deployment
local rayWorker = makeDeployment(
  'ray-worker-gpu',
  [makeContainer(
    'ray-worker',
    'python:' + config.pythonVersion + '-slim',
    ['/bin/bash', '-c', 'ray start --address=ray-head-service:6379 && tail -f /dev/null'],
    {
      PYTHONPATH: '/app',
      RAY_DISABLE_IMPORT_WARNING: '1'
    },
    config.worker.resources
  )],
  config.worker.replicas
);

// Output all resources
{
  'ray-head-deployment.yaml': rayHead,
  'ray-worker-deployment.yaml': rayWorker
}
