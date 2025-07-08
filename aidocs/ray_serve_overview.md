# Ray Serve Overview

Ray Serve is a scalable model serving library designed for building online inference APIs across machine learning frameworks.

## Core Capabilities
- Framework-agnostic serving for models from PyTorch, TensorFlow, Keras, Scikit-Learn
- Support for complex model compositions and multi-model deployments
- Flexible resource allocation and dynamic scaling
- Native integration with FastAPI for HTTP handling

## Key Features
- Build end-to-end ML applications with combined models and business logic
- Programmable model composition through a Python API
- Supports dynamic resource allocation and request batching
- Cloud and infrastructure-independent deployment

## Example Deployment
```python
@serve.deployment
class SentimentAnalysisDeployment:
    def __init__(self):
        self.model = pipeline("sentiment-analysis")

    def __call__(self, request: Request) -> Dict:
        return self.model(request.query_params["text"])[0]

serve.run(SentimentAnalysisDeployment.bind(), route_prefix="/")
```

## Target Users
- **Data Scientists**: Easy local-to-cluster model deployment
- **ML Engineers**: Scalable and efficient model serving
- **LLM Developers**: Rapid prototyping of language model applications

## Unique Advantages
- Avoid framework lock-in
- Seamless model and logic composition
- Efficient resource utilization
- Open-source and cloud-agnostic
