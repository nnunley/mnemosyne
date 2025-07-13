# Rosetta Code Dataset Extraction Summary

## Overview

The Rosetta Code extraction script (`scripts/extract_rosetta_data.py`) creates a high-quality cross-language programming dataset perfect for training diffusion models on code translation tasks. It extracts programming problems and their solutions from [Rosetta Code](https://rosettacode.org/), focusing on creating translation pairs between different programming languages.

## Key Features

### 🎯 Cross-Language Focus
- Extracts problems with solutions in **10+ languages**
- Creates **bidirectional translation pairs** (Python↔Go, Java↔Rust, etc.)
- Perfect for training "translate this Python code to Go" type tasks

### 📊 Comprehensive Language Coverage
**Priority Languages (20 total):**
- **System Languages**: C, C++, Rust, Go
- **Enterprise Languages**: Java, C#, Scala, Kotlin
- **Web Languages**: JavaScript, TypeScript, PHP
- **Scripting Languages**: Python, Ruby, Perl, Lua
- **Functional Languages**: Haskell, Clojure, OCaml, F#
- **Mobile Languages**: Swift, Kotlin

### 🔧 Technical Excellence
- **MediaWiki API Integration**: Efficient bulk extraction
- **Rate Limiting**: Respectful 1-second delays between requests
- **Intelligent Caching**: Avoids re-downloading content
- **Error Recovery**: Graceful handling of parsing failures
- **Code Quality Filtering**: Skips tiny snippets (<50 chars)

### 📜 Legal Compliance
- **GNU FDL 1.3 Attribution**: Full license compliance
- **Source Attribution**: Preserves original URLs
- **License Metadata**: Embedded in every data record

## Expected Dataset Quality

### Problem Types We'll Extract
Based on Rosetta Code's catalog, expect **200-500 high-quality tasks** including:

**Algorithmic Problems:**
- Sorting algorithms (bubble sort, quicksort, mergesort)
- Graph algorithms (shortest path, traversal)
- Mathematical computations (prime numbers, fibonacci)
- String processing (palindromes, anagrams)

**Data Structure Problems:**
- Array/list manipulations
- Tree and graph operations
- Hash table implementations
- Stack and queue operations

**Computational Tasks:**
- Numerical methods (Monte Carlo, integration)
- Text processing (parsing, tokenization)
- File I/O operations
- Network programming basics

**Language-Specific Demonstrations:**
- Object-oriented patterns
- Functional programming concepts
- Concurrency patterns
- Error handling approaches

### Translation Pair Examples

**Example 1: Bubble Sort**
```
Source (Python):
def bubble_sort(arr):
    n = len(arr)
    for i in range(n):
        for j in range(0, n-i-1):
            if arr[j] > arr[j+1]:
                arr[j], arr[j+1] = arr[j+1], arr[j]

Target (Go):
func bubbleSort(arr []int) {
    n := len(arr)
    for i := 0; i < n; i++ {
        for j := 0; j < n-i-1; j++ {
            if arr[j] > arr[j+1] {
                arr[j], arr[j+1] = arr[j+1], arr[j]
            }
        }
    }
}
```

**Example 2: Fibonacci Sequence**
```
Source (Java):
public static int fibonacci(int n) {
    if (n <= 1) return n;
    return fibonacci(n-1) + fibonacci(n-2);
}

Target (Rust):
fn fibonacci(n: u32) -> u32 {
    match n {
        0 | 1 => n,
        _ => fibonacci(n-1) + fibonacci(n-2)
    }
}
```

## Dataset Structure

### Main Dataset Format
```json
{
  "tasks": [
    {
      "title": "Bubble sort",
      "description": "Sort an array using bubble sort algorithm...",
      "solutions": {
        "Python": {
          "code_blocks": ["def bubble_sort(arr): ..."],
          "section_content": "Python implementation details..."
        },
        "Go": {
          "code_blocks": ["func bubbleSort(arr []int) { ..."],
          "section_content": "Go implementation details..."
        }
      },
      "language_count": 15,
      "available_languages": ["Python", "Go", "Java", "Rust", ...]
    }
  ],
  "translation_pairs": [
    {
      "task_title": "Bubble sort",
      "task_description": "Sort an array using bubble sort algorithm...",
      "source_language": "Python",
      "target_language": "Go",
      "source_code": "def bubble_sort(arr): ...",
      "target_code": "func bubbleSort(arr []int) { ...",
      "pair_type": "translation",
      "license": "GNU FDL 1.3",
      "source_url": "https://rosettacode.org/wiki/Bubble_sort"
    }
  ],
  "language_stats": {
    "Python": 245,
    "Java": 198,
    "C++": 187,
    "Go": 156,
    ...
  },
  "summary": {
    "total_tasks": 312,
    "total_pairs": 9736,
    "languages_found": 20,
    "extraction_date": "2025-01-15 10:30:00"
  }
}
```

### Generated Files

**S3 Storage (`mnemosyne-data` bucket):**
```
code/
├── rosetta_code_LICENSE.txt              # GNU FDL 1.3 attribution
├── rosetta_code_dataset.json             # Complete dataset
├── rosetta_code_translation_pairs.json   # All translation pairs
├── rosetta_code_summary.json            # Statistics summary
├── rosetta_code_python_pairs.json       # Python-specific pairs
├── rosetta_code_java_pairs.json         # Java-specific pairs
├── rosetta_code_go_pairs.json           # Go-specific pairs
└── ... (one file per language)
```

## Training Applications

### Perfect for Diffusion Model Training

**Cross-Language Translation Tasks:**
- "Translate this Python bubble sort to Go"
- "Convert this Java recursive fibonacci to Haskell"
- "Show me this C++ quicksort in Rust"

**Code Understanding Tasks:**
- "What does this algorithm do?" (given code in any language)
- "Explain the differences between these implementations"
- "Which version is more efficient?"

**Multi-Language Code Generation:**
- "Generate bubble sort in Python, Java, and Go"
- "Show me 3 different language implementations"
- "Create the same algorithm in functional vs imperative style"

### Training Data Quality

**Advantages over other code datasets:**
1. **Semantic Equivalence**: All translations solve the same problem
2. **High Quality**: Human-written, tested solutions
3. **Diverse Styles**: Different programming paradigms represented
4. **Well-Documented**: Clear problem descriptions included
5. **Legally Clean**: Proper GNU FDL 1.3 licensing

**Expected Training Metrics:**
- **~10,000-50,000 translation pairs** (depends on language coverage)
- **~300-500 unique problems** with 10+ language solutions
- **~20 programming languages** with substantial coverage
- **High semantic fidelity** (all solutions solve identical problems)

## Running the Extraction

### Local Execution
```bash
cd /home/user/development/diffusion_model
python scripts/extract_rosetta_data.py
```

### Kubernetes Job
```bash
kubectl apply -f k8s/rosetta-code-extraction-job.yaml
kubectl logs -f job/rosetta-code-extraction
```

### Expected Runtime
- **Full extraction**: 2-4 hours (with 1-second rate limiting)
- **Cached re-runs**: 10-30 minutes
- **Memory usage**: ~2GB peak
- **Disk cache**: ~500MB-1GB

## Integration with Mnemosyne Training

The extracted dataset integrates seamlessly with the existing training pipeline:

1. **Data Loading**: Use existing S3 data loader (`infrastructure/s3_data_loader.py`)
2. **Tokenization**: Works with current transformer tokenizers
3. **Training Format**: Compatible with existing dataset structures
4. **Cross-Language Tasks**: Perfect for Mercury's parallel generation

**Training Configuration Example:**
```yaml
stage_composition:
  web: 0.50      # General text
  code: 0.35     # Regular code datasets
  rosetta: 0.15  # Cross-language translation pairs
```

This dataset will significantly enhance Mnemosyne's ability to understand and translate between programming languages, making it a powerful tool for developers working across language boundaries.
