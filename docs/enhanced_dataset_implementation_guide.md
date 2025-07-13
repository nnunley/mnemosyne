# Enhanced Code Dataset Implementation Guide

## Overview
This guide provides step-by-step instructions for building a multilingual code dataset with cross-language translation capabilities, transforming our current 99% Python dataset into a balanced, multi-paradigm training resource.

## Quick Start

### 1. Deploy Kubernetes Job
```bash
# Deploy the enhanced dataset download job
kubectl apply -f k8s/download-code-datasets-job.yaml

# Monitor progress
kubectl logs -f job/enhanced-code-datasets-download

# Check completion
kubectl get jobs
```

### 2. Run Local Processing
```bash
# Download sources locally (alternative to K8s)
./scripts/download-learn-x-rosetta.sh

# Build enhanced dataset with Ray
python scripts/build_code_dataset.py \
  --learn-x-path data/raw/learn-x-in-y/learnxinyminutes-docs \
  --rosetta-path data/raw/rosetta-code \
  --existing-dataset data/existing/python_code \
  --output-dir data/enhanced_dataset
```

## Implementation Phases

### Phase 1: Data Collection (Week 1)

#### 1.1 Source Download
- **Learn X in Y Minutes**: 100+ programming languages with 20+ natural language translations
- **Rosetta Code**: 1,329 programming tasks solved in up to 973 languages
- **Existing Datasets**: Current 486MB Python code for balance

#### 1.2 Ray Cluster Setup
```bash
# Deploy Ray cluster for parallel processing
kubectl apply -f k8s/ray-cluster-mnemosyne.yaml

# Verify cluster
kubectl get pods -l app=ray

# Access dashboard
kubectl port-forward svc/sedd-ray-head-service 8265:8265
# Open http://localhost:8265
```

#### 1.3 Storage Setup
```bash
# Verify SeaweedFS is running
kubectl get pods -n seaweedfs

# Create dataset bucket
aws s3 --endpoint-url http://localhost:30333 mb s3://enhanced-code-datasets
```

### Phase 2: Dataset Processing (Week 2-3)

#### 2.1 Language Family Processing
```python
# Example: Process imperative languages
family = LanguageFamily("imperative", ["python", "java", "go", "c", "cpp", "rust"], "imperative")
processor = LanguageFamilyProcessor.remote(family)

# Process Learn X in Y
examples = ray.get(processor.process_learn_x_in_y.remote(learn_x_path))

# Process Rosetta Code
rosetta_examples = ray.get(processor.process_rosetta_code.remote(rosetta_data))
```

#### 2.2 Translation Pair Generation
```python
# Generate high-value translation pairs
generator = TranslationPairGenerator.remote()
pairs = ray.get(generator.generate_pairs.remote(examples_by_lang))

# Focus on high-priority pairs from configs/translation_pairs.yaml
high_priority = [
    ("python", "javascript"),
    ("python", "go"),
    ("python", "rust"),
    ("javascript", "typescript"),
    ("java", "kotlin")
]
```

#### 2.3 Multilingual Documentation
```python
# Extract documentation in multiple languages
for nat_lang in ["en", "zh", "ja", "es", "pt", "fr", "de", "ru"]:
    docs = extract_documentation(learn_x_files, nat_lang)
    map_to_code_examples(docs, code_examples)
```

### Phase 3: Quality Assurance (Week 4)

#### 3.1 Syntax Validation
```python
# Validate syntax for each language
validators = {
    "python": lambda code: compile(code, '<string>', 'exec'),
    "javascript": lambda code: validate_js_syntax(code),
    "go": lambda code: run_gofmt_check(code),
    "rust": lambda code: run_rustfmt_check(code)
}

for example in dataset:
    if example.source_language in validators:
        try:
            validators[example.source_language](example.source_code)
            example.tags.append("syntax_valid")
        except:
            example.tags.append("syntax_error")
```

#### 3.2 Translation Quality Check
```python
# Semantic equivalence validation
def validate_translation(source_code, target_code, source_lang, target_lang):
    # AST-based comparison for structural similarity
    source_ast = parse_ast(source_code, source_lang)
    target_ast = parse_ast(target_code, target_lang)

    similarity = ast_similarity(source_ast, target_ast)
    return similarity > 0.85  # 85% threshold
```

#### 3.3 Dataset Balancing
```python
# Target distribution from configs/translation_pairs.yaml
target_dist = {
    "python": 0.20,
    "javascript": 0.08,
    "typescript": 0.07,
    "go": 0.10,
    "rust": 0.10,
    # ... etc
}

balanced_dataset = balance_by_distribution(all_examples, target_dist)
```

### Phase 4: Final Output (Week 5-6)

#### 4.1 Dataset Structure
```
enhanced_dataset/
├── sources/
│   ├── learn-x-in-y.tar.gz
│   ├── rosetta-code-tasks.json
│   └── existing/
│       ├── python_codeparrot_clean.py
│       ├── javascript_samples.js
│       └── ...
├── processed/
│   ├── by_language/
│   │   ├── python_examples.jsonl
│   │   ├── javascript_examples.jsonl
│   │   └── ...
│   ├── translation_pairs/
│   │   ├── python_to_javascript.jsonl
│   │   ├── python_to_go.jsonl
│   │   └── ...
│   └── multilingual_docs/
│       ├── english_docs.jsonl
│       ├── chinese_docs.jsonl
│       └── ...
├── final/
│   ├── code_dataset.jsonl          # Complete dataset
│   ├── metadata.json              # Dataset metadata
│   └── statistics.json            # Usage statistics
└── validation/
    ├── syntax_report.json
    ├── translation_quality.json
    └── balance_report.json
```

#### 4.2 Dataset Statistics (Expected)
```json
{
  "total_examples": 500000,
  "total_size_gb": 8.5,
  "languages": {
    "programming": 52,
    "natural": 8
  },
  "translation_pairs": 75000,
  "paradigm_distribution": {
    "imperative": 45,
    "functional": 15,
    "object_oriented": 25,
    "multi_paradigm": 15
  },
  "quality_metrics": {
    "syntax_validity": 0.99,
    "translation_accuracy": 0.92,
    "documentation_coverage": 0.85
  }
}
```

## Usage Examples

### Example 1: Cross-Language Code Generation
```python
# Input: Python function
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)

# Model trained on our dataset can generate:
# JavaScript version:
function fibonacci(n) {
    if (n <= 1) return n;
    return fibonacci(n-1) + fibonacci(n-2);
}

# Go version:
func fibonacci(n int) int {
    if n <= 1 {
        return n
    }
    return fibonacci(n-1) + fibonacci(n-2)
}
```

### Example 2: Multilingual Documentation
```python
# Code with multilingual documentation
example = {
    "source_code": "def quicksort(arr): ...",
    "documentation": {
        "en": "Implements quicksort algorithm with O(n log n) average complexity",
        "zh": "实现快速排序算法，平均时间复杂度为 O(n log n)",
        "ja": "平均計算量O(n log n)のクイックソートアルゴリズムを実装",
        "es": "Implementa el algoritmo quicksort con complejidad promedio O(n log n)"
    }
}
```

### Example 3: Paradigm Translation
```python
# Imperative Python to Functional Haskell
# Python:
def filter_even(numbers):
    result = []
    for num in numbers:
        if num % 2 == 0:
            result.append(num)
    return result

# Haskell:
filterEven :: [Int] -> [Int]
filterEven = filter even
```

## Performance Monitoring

### Ray Dashboard Metrics
- **Tasks per second**: Target 100+ examples/sec processing
- **Memory usage**: Monitor for OOM during large dataset processing
- **Worker utilization**: Aim for 80%+ across all workers

### Dataset Quality Metrics
```bash
# Run quality validation
python scripts/validate_dataset.py \
  --dataset data/enhanced_dataset/final/code_dataset.jsonl \
  --report data/enhanced_dataset/validation/

# Check results
cat data/enhanced_dataset/validation/quality_summary.json
```

## Troubleshooting

### Common Issues

#### 1. Ray Cluster Connection Failed
```bash
# Check Ray services
kubectl get svc -l app=ray

# Verify networking
python scripts/setup_networking.py --check

# Restart Ray if needed
kubectl delete pods -l app=ray
kubectl apply -f k8s/ray-cluster-mnemosyne.yaml
```

#### 2. Low Translation Quality
```bash
# Check translation pairs config
cat configs/translation_pairs.yaml

# Increase quality thresholds
# Edit configs/dataset_structure.yaml:
# quality_targets:
#   translation_accuracy: 0.95  # Increase from 0.90
```

#### 3. Unbalanced Language Distribution
```python
# Check current distribution
python -c "
from scripts.build_code_dataset import analyze_dataset
analyze_dataset('data/enhanced_dataset/final/code_dataset.jsonl')
"

# Adjust target distribution in configs/translation_pairs.yaml
```

#### 4. Memory Issues During Processing
```yaml
# Increase Ray worker memory in k8s/ray-cluster-mnemosyne.yaml
spec:
  workerGroupSpecs:
  - replicas: 2
    template:
      spec:
        containers:
        - name: ray-worker
          resources:
            requests:
              memory: "8Gi"  # Increase from 4Gi
```

## Integration with Training Pipeline

### 1. Mnemosyne Integration
```python
# Use enhanced dataset with Mnemosyne training
from src.data.code_dataset_loader import EnhancedCodeDataset

dataset = EnhancedCodeDataset(
    dataset_path="data/enhanced_dataset/final/code_dataset.jsonl",
    include_translations=True,
    languages=["python", "javascript", "go", "rust"],
    natural_languages=["en", "zh", "ja"]
)

# Training with cross-language tasks
trainer = MnemosyneTrainer(
    model=model,
    dataset=dataset,
    cross_language_weight=0.3,  # 30% cross-language examples
    multilingual_docs_weight=0.2  # 20% multilingual documentation
)
```

### 2. Evaluation Benchmarks
```python
# Create evaluation sets for cross-language capabilities
eval_sets = {
    "python_to_js": create_translation_eval("python", "javascript"),
    "paradigm_crossing": create_paradigm_eval(["python", "haskell"]),
    "multilingual_docs": create_multilingual_eval(["en", "zh", "ja"])
}

# Evaluate model performance
results = evaluate_cross_language_model(model, eval_sets)
print(f"Translation accuracy: {results['translation_accuracy']:.2f}")
print(f"Multilingual understanding: {results['multilingual_score']:.2f}")
```

## Success Metrics

### Technical Metrics
- **Dataset Size**: 8-10GB (17-20x increase from 486MB)
- **Language Coverage**: 50+ programming languages (50x increase from Python-only)
- **Translation Pairs**: 50,000+ cross-language examples
- **Natural Languages**: 8 languages for documentation
- **Quality**: >99% syntax validity, >90% translation accuracy

### Model Performance Targets
- **Cross-language Tasks**: 30%+ improvement over baseline
- **Multilingual Code Generation**: 25%+ improvement in quality
- **Paradigm Understanding**: Support for functional, imperative, OOP paradigms
- **Documentation Quality**: Generate code comments in multiple languages

### Business Impact
- **Developer Productivity**: Enable cross-language code translation
- **Learning Applications**: Support programming language education
- **Code Maintenance**: Assist in legacy code modernization
- **Global Accessibility**: Programming education in multiple languages

## Next Steps

1. **Deploy and Monitor**: Run the enhanced dataset creation pipeline
2. **Model Training**: Integrate with Mnemosyne training pipeline
3. **Evaluation**: Create comprehensive cross-language benchmarks
4. **Iteration**: Refine based on training results and user feedback
5. **Scaling**: Expand to additional languages and paradigms

This enhanced dataset will transform our diffusion model from a Python-centric tool to a truly multilingual programming assistant capable of cross-language translation, multilingual documentation, and paradigm-aware code generation.
