# Complete Dataset Inventory for Mnemosyne Diffusion Model

## 📊 Current Datasets in Production (S3: 515.19 MB)

### **Code Datasets (486.88 MB)**

#### 1. **Python Code (482.66 MB - 93.6%)**
- **`code/python_codeparrot_clean.py`** (479.81 MB)
  - **Source**: CodeParrot Clean via HuggingFace
  - **Content**: 50,000 deduplicated Python files
  - **License**: Apache 2.0
  - **Quality**: Production-grade, clean code

- **`code/leetcode_python.py`** (2.85 MB)
  - **Source**: LeetCode problems dataset
  - **Content**: Algorithm problems with Python solutions
  - **License**: Various (educational use)
  - **Quality**: Interview-grade algorithms

#### 2. **Java Code (3.25 MB - 0.6%)**
- **`code/leetcode_java.java`** (3.25 MB)
  - **Source**: LeetCode problems dataset
  - **Content**: Algorithm problems with Java solutions
  - **License**: Various (educational use)
  - **Quality**: Interview-grade algorithms

#### 3. **Rust Code (0.04 MB - <0.01%)**
- **`code/rust_2024_edition_examples.rs`** (0.02 MB)
  - **Source**: Custom generated examples
  - **Content**: Rust 2024 edition features (async traits, try blocks)
  - **License**: Custom/MIT
  - **Quality**: Educational examples

- **`code/rust_comprehensive_examples.rs`** (0.01 MB)
- **`code/rust_algorithms.rs`** (0.00 MB)
- **`code/rust_examples_patterns.rs`** (0.00 MB)
  - **Source**: Custom generated
  - **Content**: Rust patterns, algorithms, best practices
  - **License**: Custom/MIT
  - **Quality**: Educational examples

### **Text Datasets (28.31 MB)**

#### 4. **WikiText (28.17 MB)**
- **`wikitext/train.txt`** (28.17 MB)
  - **Source**: WikiText-103 via HuggingFace
  - **Content**: Wikipedia articles for language modeling
  - **License**: Creative Commons
  - **Quality**: High-quality encyclopedic text

#### 5. **Shakespeare (1.06 MB)**
- **`shakespeare/train.txt`** (1.06 MB)
  - **Source**: Project Gutenberg
  - **Content**: Complete works of Shakespeare
  - **License**: Public domain
  - **Quality**: Classical literature

---

## 🚀 Planned Enhanced Datasets (8-10 GB Target)

### **Learn X in Y Minutes Integration**
- **Source**: https://learnxinyminutes.com/
- **License**: CC BY-SA 3.0
- **Languages**: 100+ programming languages
- **Natural Languages**: English, Chinese, Japanese, Spanish, German, French, Korean, Russian
- **Size Estimate**: 500 MB - 1 GB
- **Content**: Programming tutorials with multilingual documentation

### **Rosetta Code Integration**
- **Source**: https://rosettacode.org/
- **License**: GNU FDL 1.3
- **Content**: 1,329 programming tasks × 973 languages
- **Size Estimate**: 2-3 GB
- **Translation Pairs**: 75,000+ cross-language examples
- **Quality**: Professional algorithm implementations

### **Multilingual Documentation**
- **Source**: Generated from existing code + translation models
- **Content**: Code explanations in 8 natural languages
- **Size Estimate**: 1-2 GB
- **Purpose**: Cross-cultural programming understanding

### **GitHub Repositories (Planned)**
- **Source**: Selected high-quality repositories
- **Languages**: JavaScript, TypeScript, Go, C++, C#, Swift, Kotlin
- **Size Estimate**: 3-4 GB
- **Quality**: Production codebases with documentation

---

## 📈 Dataset Sources by Category

### **HuggingFace Datasets Used:**
1. **`codeparrot/codeparrot-clean`** - Python code (currently using 50k samples)
2. **`codeparrot/github-code-clean`** - Multi-language code (planned expansion)
3. **`greengerong/leetcode`** - Algorithm problems (currently using 10k)
4. **`wikitext`** (wikitext-103-v1) - Wikipedia articles
5. **`bigcode/the-stack-dedup`** - Rust code (attempted, limited success)
6. **`code_search_net`** - Function-level code (Rust, attempted)

### **External Sources:**
1. **Learn X in Y Minutes** - Programming tutorials
2. **Rosetta Code** - Cross-language problem solutions
3. **Project Gutenberg** - Shakespeare corpus
4. **Custom Generated** - Rust examples, exotic languages (K, APL, J, Forth)

### **Evaluation Datasets:**
1. **`wikitext`** (test split) - Perplexity evaluation
2. **`lambada`** - Completion task evaluation
3. **Custom code benchmarks** - Cross-language translation

---

## 🎯 Dataset Balance Analysis

### **Current Issues:**
- **Python Dominance**: 93.6% of code data is Python
- **Limited Languages**: Only 3 programming languages represented
- **No Multilingual Documentation**: All text is English-only
- **Missing Paradigms**: No functional, logic, or array programming languages

### **Enhanced Dataset Goals:**
- **Balanced Distribution**: Max 20% for any single programming language
- **Language Diversity**: 50+ programming languages
- **Natural Language Diversity**: 8+ natural languages
- **Paradigm Coverage**: Imperative, OOP, functional, logic, array, stack-based
- **Quality Thresholds**: ≥0.7 educational value score

---

## 🔧 Dataset Processing Pipeline

### **Extraction Agents:**
1. **Learn X Agent**: Scrapes multilingual programming tutorials
2. **Rosetta Code Agent**: Extracts cross-language problem solutions
3. **Multilingual Agent**: Generates multilingual documentation
4. **Orchestration Agent**: Coordinates distributed processing

### **Quality Control:**
- **Syntax Validation**: Code must compile/parse correctly
- **Deduplication**: Hash-based removal of duplicate content
- **Language Balance**: Stratified sampling across languages
- **Educational Value**: ML-based quality scoring

### **Storage & Access:**
- **Primary Storage**: SeaweedFS S3 (mnemosyne-data bucket)
- **Backup Storage**: MinIO on NAS
- **Processing**: Ray distributed computing
- **Monitoring**: MLflow, Aim, Prometheus, Grafana

---

## 📊 Training Integration

### **Current Training Scripts:**
- **`train-production-mnemosyne.py`** - Production training with Ray
- **`train_with_orchestrated_dataset.py`** - Enhanced dataset integration
- **`train-mnemosyne-ray-data.py`** - Ray Data integration
- **`evaluate-mnemosyne.py`** - Model evaluation pipeline

### **Dataset Loading:**
- **Ray Data**: Distributed loading and preprocessing
- **PyTorch DataLoader**: Local training integration
- **Streaming**: Memory-efficient processing for large datasets
- **Curriculum Learning**: Progressive difficulty ordering

### **Training Tasks:**
- **Code Generation**: Generate code from natural language
- **Code Translation**: Convert between programming languages
- **Code Completion**: Fill in missing code segments
- **Code Explanation**: Generate multilingual documentation
- **Style Transfer**: Convert between programming paradigms

---

## 🎯 Success Metrics

### **Dataset Quality:**
- **Size**: 486 MB → 8-10 GB (16-20x increase)
- **Language Coverage**: 3 → 50+ programming languages
- **Natural Languages**: 1 → 8 languages
- **Translation Pairs**: 0 → 75,000+ examples

### **Model Performance:**
- **Perplexity**: 25-75% reduction on code datasets
- **MAUVE Score**: >0.95 for code generation
- **Cross-Language Accuracy**: >80% for simple translations
- **Multilingual Understanding**: Measured via human evaluation

This inventory shows the complete transformation from a Python-heavy dataset to a comprehensive multilingual code corpus designed for advanced diffusion model training.
