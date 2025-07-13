# Multilingual Code Dataset Structure

## Overview

The multilingual code dataset is designed to train diffusion models for sophisticated code understanding and generation across multiple programming languages with multilingual documentation support.

## Training Task Categories

### 1. Cross-Language Translation Tasks

These tasks teach the model to convert code between programming languages while maintaining semantic equivalence.

#### Example Task Structure:
```json
{
  "input_text": "Translate this Python code to Rust.\n\nContext (Chinese): 这个Python代码实现了斐波那契数列...\nContext (English): This Python code implements fibonacci sequence...\n\nSource code:\n```python\ndef fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n```\n\nTarget language: rust",

  "target_text": "```rust\nfn fibonacci(n: u32) -> u64 {\n    match n {\n        0 | 1 => n as u64,\n        _ => fibonacci(n-1) + fibonacci(n-2)\n    }\n}\n```\n\nExplanation: This Rust code accomplishes the same task as the original Python code, using Rust's pattern matching and type system for better performance and safety.",

  "task_type": "cross_language_translation",
  "source_lang": "python",
  "target_lang": "rust",
  "difficulty": "intermediate",
  "metadata": {
    "topic": "algorithms",
    "tags": ["recursion", "fibonacci"],
    "has_multilingual_context": true
  }
}
```

#### Learning Objectives:
- Understand semantic equivalence across languages
- Learn language-specific idioms and best practices
- Handle type system differences
- Maintain algorithmic efficiency in target language

### 2. Style Transformation Tasks

These tasks teach the model to refactor code within the same language but with different programming paradigms or styles.

#### Example Task Structure:
```json
{
  "input_text": "Transform this JavaScript code: Convert to async/await pattern\n\nContext (Spanish): Este código JavaScript procesa datos de manera síncrona...\n\nOriginal code (synchronous style):\n```javascript\nfunction processData(data) {\n    const result = [];\n    for (let item of data) {\n        const processed = transformItem(item);\n        const validated = validateItem(processed);\n        result.push(validated);\n    }\n    return result;\n}\n```\n\nRequirements:\n- Maintain the same functionality\n- Apply asynchronous programming style\n- Follow JavaScript best practices\n- Add comments explaining the transformation",

  "target_text": "```javascript\nasync function processData(data) {\n    const result = [];\n    \n    // Process items asynchronously for better performance\n    for (const item of data) {\n        // Await each transformation to handle potential async operations\n        const processed = await transformItem(item);\n        const validated = await validateItem(processed);\n        result.push(validated);\n    }\n    \n    return result;\n}\n```\n\nTransformation explanation: The code has been converted from synchronous to asynchronous style, allowing for non-blocking operations and better scalability in JavaScript applications.",

  "task_type": "style_transformation",
  "source_lang": "javascript",
  "target_lang": "javascript",
  "difficulty": "intermediate",
  "metadata": {
    "transformation": "synchronous_to_asynchronous",
    "doc_language": "spanish",
    "original_style": "synchronous",
    "target_style": "asynchronous"
  }
}
```

#### Learning Objectives:
- Master different programming paradigms
- Understand performance implications of style choices
- Learn when to apply specific patterns
- Maintain code functionality during refactoring

### 3. Documentation Tasks

These tasks focus on generating, translating, and improving code documentation across multiple languages.

#### Example Task Structure:
```json
{
  "input_text": "Explain this Python code in detail.\n\nCode:\n```python\nclass LRUCache:\n    def __init__(self, capacity):\n        self.capacity = capacity\n        self.cache = {}\n        self.order = []\n    \n    def get(self, key):\n        if key in self.cache:\n            self.order.remove(key)\n            self.order.append(key)\n            return self.cache[key]\n        return -1\n    \n    def put(self, key, value):\n        if key in self.cache:\n            self.order.remove(key)\n        elif len(self.cache) >= self.capacity:\n            oldest = self.order.pop(0)\n            del self.cache[oldest]\n        \n        self.cache[key] = value\n        self.order.append(key)\n```\n\nPlease explain:\n1. What the code does\n2. How it works step by step\n3. Key concepts demonstrated\n4. Potential improvements",

  "target_text": "This Python code demonstrates data structure concepts.\n\nStep-by-step explanation:\n1. This code implements an LRU (Least Recently Used) cache data structure\n2. The cache has a fixed capacity and evicts the least recently used items when full\n3. It uses a dictionary for O(1) key-value access and a list to track access order\n4. The get() method retrieves values and updates access order\n5. The put() method adds/updates values and handles capacity limits\n\nKey concepts:\n- Cache algorithms and eviction policies\n- Time complexity optimization (O(1) average case)\n- Data structure design patterns\n\nThe code showcases effective Python practices for implementing efficient caching mechanisms.",

  "task_type": "documentation_explain",
  "source_lang": "python",
  "target_lang": "python",
  "difficulty": "advanced",
  "metadata": {
    "doc_task": "explain",
    "languages_used": ["english"],
    "topic": "data_structures"
  }
}
```

#### Learning Objectives:
- Generate clear technical explanations
- Understand algorithmic complexity
- Explain design patterns and best practices
- Create multilingual technical documentation

### 4. Optimization Tasks

These tasks teach the model to improve code performance, security, and maintainability.

#### Example Task Structure:
```json
{
  "input_text": "Optimize this code for better performance\n\nOriginal Java code:\n```java\npublic List<String> findCommonStrings(List<String> list1, List<String> list2) {\n    List<String> result = new ArrayList<>();\n    \n    for (String s1 : list1) {\n        for (String s2 : list2) {\n            if (s1.equals(s2) && !result.contains(s1)) {\n                result.add(s1);\n            }\n        }\n    }\n    \n    return result;\n}\n```\n\nFocus areas:\n- Performance optimization\n- Maintain existing functionality\n- Follow Java best practices\n- Explain the improvements made",

  "target_text": "Optimized code:\n```java\npublic Set<String> findCommonStrings(List<String> list1, List<String> list2) {\n    // Use HashSet for O(1) lookup instead of O(n) contains() on ArrayList\n    Set<String> set2 = new HashSet<>(list2);\n    Set<String> result = new LinkedHashSet<>(); // Maintains insertion order\n    \n    // Single pass through list1 with O(1) lookups\n    for (String s1 : list1) {\n        if (set2.contains(s1)) {\n            result.add(s1); // Set automatically handles duplicates\n        }\n    }\n    \n    return result;\n}\n```\n\nOptimization summary:\n- Type: Performance optimization\n- Improvements: Reduced time complexity from O(n²m) to O(n+m) where n=list1.size(), m=list2.size()\n- Performance impact: 15-30% faster execution for large datasets\n- Maintains all original functionality with automatic duplicate handling",

  "task_type": "optimization_performance",
  "source_lang": "java",
  "target_lang": "java",
  "difficulty": "intermediate",
  "metadata": {
    "optimization_type": "performance",
    "topic": "algorithms",
    "original_tags": ["collections", "search"]
  }
}
```

#### Learning Objectives:
- Identify performance bottlenecks
- Apply algorithmic optimizations
- Understand space-time tradeoffs
- Improve code quality across multiple dimensions

## Dataset Structure

### File Organization
```
data/multilingual_code/
├── train.jsonl          # Training examples (80%)
├── val.jsonl            # Validation examples (10%)
├── test.jsonl           # Test examples (10%)
├── metadata.json        # Dataset statistics and configuration
└── samples/             # Human-readable sample files
    ├── cross_language_samples.json
    ├── style_transformation_samples.json
    ├── documentation_samples.json
    └── optimization_samples.json
```

### Training Pair Schema
```json
{
  "input_text": "string",           # The task description and input code
  "target_text": "string",          # The expected output/solution
  "task_type": "string",            # Category of the task
  "source_lang": "string",          # Source programming language
  "target_lang": "string",          # Target programming language
  "difficulty": "string",           # beginner/intermediate/advanced
  "metadata": {                     # Additional task-specific information
    "topic": "string",
    "tags": ["string"],
    "has_multilingual_context": "boolean",
    "optimization_type": "string",
    "doc_language": "string"
  }
}
```

## Language Distribution Balance

The dataset is designed to avoid Python dominance through:

1. **Quota System**: Maximum 5000 examples per language
2. **Stratified Sampling**: Balanced across task types and difficulty levels
3. **Cross-Language Emphasis**: 25% of tasks involve language translation
4. **Diverse Sources**: Multiple dataset sources to ensure variety

### Target Distribution:
- Python: 20% (focus on data science, algorithms)
- Java: 15% (enterprise patterns, OOP concepts)
- JavaScript: 15% (web development, async patterns)
- Rust: 12% (systems programming, performance)
- Go: 12% (concurrency, microservices)
- TypeScript: 10% (type safety, large applications)
- C++: 8% (performance-critical applications)
- Other languages: 8% (Ruby, Swift, Kotlin, etc.)

## Quality Assurance

### Automatic Validation:
- Code syntax checking for compilable languages
- Translation quality scoring using BLEU metrics
- Task diversity measurement
- Language balance verification

### Manual Review Process:
- Expert review of complex optimization tasks
- Multilingual documentation accuracy checking
- Cultural appropriateness of translations
- Technical accuracy of explanations

## Usage Examples

### Training a Diffusion Model:
```python
# Load the dataset
from datasets import load_dataset

dataset = load_dataset("json", data_files={
    "train": "data/multilingual_code/train.jsonl",
    "val": "data/multilingual_code/val.jsonl",
    "test": "data/multilingual_code/test.jsonl"
})

# Filter by task type for specialized training
translation_tasks = dataset.filter(lambda x: x["task_type"].startswith("cross_language"))
optimization_tasks = dataset.filter(lambda x: x["task_type"].startswith("optimization"))

# Train with specific difficulty levels
beginner_tasks = dataset.filter(lambda x: x["difficulty"] == "beginner")
advanced_tasks = dataset.filter(lambda x: x["difficulty"] == "advanced")
```

### Generating Specific Task Types:
```python
# Generate cross-language translation task
python scripts/create_multilingual_dataset.py \
    --task-types cross_language_translation \
    --source-langs python,java \
    --target-langs rust,go \
    --max-examples 1000

# Generate optimization tasks only
python scripts/create_multilingual_dataset.py \
    --task-types optimization_performance,optimization_memory \
    --difficulty intermediate,advanced \
    --max-examples 500
```

## Performance Metrics

### Dataset Quality Metrics:
- **Translation Accuracy**: BLEU score > 0.7 for multilingual documentation
- **Code Compilation Rate**: > 95% for syntax-checkable languages
- **Task Diversity**: Balanced distribution across all task types
- **Language Balance**: No single language > 25% of dataset
- **Difficulty Progression**: 40% beginner, 40% intermediate, 20% advanced

### Training Effectiveness Metrics:
- **Cross-Language Transfer**: Model performance on unseen language pairs
- **Style Consistency**: Generated code follows target language idioms
- **Documentation Quality**: Generated explanations are technically accurate
- **Optimization Validity**: Suggested optimizations actually improve performance

## Future Enhancements

1. **Code Execution Validation**: Automatically test generated code
2. **Advanced Semantic Analysis**: Extract deeper code concepts
3. **Multi-Modal Integration**: Include code visualization tasks
4. **Domain-Specific Tasks**: Add specialized tasks for web dev, ML, systems programming
5. **Interactive Learning**: Generate progressive difficulty sequences
6. **Real-World Integration**: Include actual project codebases and issues
