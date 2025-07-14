# Research Checkouts Policy

## Current Organization

All research paper implementations and external code dependencies are organized in a **consistent, excludable location**:

```
./temp_diffucoder/          # Main research checkout directory
├── ml-diffucoder/          # DiffuCoder implementation
│   ├── external/           # External dependencies
│   │   ├── DiffuLLaMA/     # LLaMA diffusion models
│   │   ├── Dream/          # Dream project
│   │   └── apple-diffucoder/ # Apple's DiffuCoder variant
│   └── ...
```

## Exclusion Policy

Research checkouts are **automatically excluded** from:

### ✅ **Testing** (`pytest.ini`)
```ini
addopts = --ignore=temp_diffucoder --ignore=external
norecursedirs = temp_* external *checkout*
```

### ✅ **Code Analysis & Refactoring**
- All DRY improvements skip `temp_*` directories
- Linting and type checking exclude research code
- Dependency analysis ignores external implementations

### ✅ **Git Operations**
- Research checkouts have independent git histories
- Our refactoring commits don't touch external code
- Clean separation between our code and research references

## Research Papers Included

1. **DiffuCoder**: Understanding and Improving Masked Diffusion Models for Code Generation
   - Location: `./temp_diffucoder/ml-diffucoder/`
   - Dependencies: DiffuLLaMA, Dream, Apple's variant

2. **Mercury**: Ultra-Fast Language Models Based on Diffusion
   - Implementation: `./src/models/mercury.py` (our code)
   - Research reference: `./docs/Mercury_*.pdf`

3. **SEDD**: Score Entropy Discrete Diffusion  
   - Implementation: `./src/models/sedd_*.py` (our code)
   - Research reference: `./docs/Discrete_Diffusion_*.pdf`

4. **LLaDA**: Large Language Diffusion Models
   - Research reference: `./docs/LLaDA_*.md`

5. **Titans**: Learning to Memorize at Test Time
   - Implementation: `./src/models/mnemosyne_*.py` (our code)
   - Research reference: `./docs/Titans_*.md`

## Benefits

- ✅ **Clean separation** between our implementation and research references
- ✅ **Consistent exclusion** from testing, linting, refactoring
- ✅ **Easy maintenance** - research code doesn't break our CI/CD
- ✅ **Reference preservation** - original implementations remain intact
- ✅ **Fast operations** - tools skip large external codebases

## Guidelines

1. **All research checkouts** go in `temp_*` directories
2. **Our implementations** go in `src/` following our architecture
3. **Documentation** goes in `docs/` for easy reference
4. **Never modify** research checkout code directly
5. **Extract insights** and implement in our clean, tested codebase