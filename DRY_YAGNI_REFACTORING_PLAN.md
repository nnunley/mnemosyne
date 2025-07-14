# DRY/YAGNI Refactoring Plan - Final Version

## 🎯 Core Principles
1. **Single pane of glass monitoring** - One Grafana dashboard for all metrics
2. **Leverage K8s operators** - Let operators handle complexity
3. **No dev/prod separation yet** - Single environment with config-driven differences
4. **Aggressive consolidation** - Greenfield advantage, no legacy compatibility

## 📊 Current State Analysis
- **16 training scripts** with 70-80% duplicate code
- **37 kustomize YAML files** for single-cluster deployment
- **50+ deployment scripts** doing similar things
- **Fragmented monitoring** across 4+ different UIs
- **Multiple config systems** (YAML classes, Pydantic, manual parsing)

## 🎯 Target State
```
diffusion_model/
├── train.py                    # SINGLE universal training script
├── src/
│   ├── training/               # Unified training system
│   │   ├── trainer.py          # Base Trainer class
│   │   ├── strategies.py       # LocalStrategy, RayStrategy
│   │   ├── model_factory.py    # Model initialization
│   │   └── metrics_integration.py # Unified metrics
│   ├── models/                 # Model implementations (keep existing)
│   ├── data/                   # Data loading (keep minimal)
│   └── config/                 # Pydantic config only
├── k8s/
│   ├── raycluster-gpu.yaml     # Ray cluster spec
│   ├── monitoring-stack.yaml   # Unified monitoring
│   └── operators.yaml          # K8s operators
├── scripts/
│   ├── deploy-operators.sh     # Setup K8s operators
│   ├── deploy-monitoring.sh    # Setup observability
│   └── deploy-ray-cluster.sh   # Deploy Ray cluster
├── configs/
│   ├── production_7hr.yaml     # Production training
│   ├── dev_quick.yaml          # Development/testing
│   └── smoke_test.yaml         # CI/validation
└── tests/                      # Clean test hierarchy
    ├── conftest.py             # Shared fixtures
    ├── unit/                   # Fast isolated tests
    ├── integration/            # Component tests
    └── e2e/                    # Full system tests
```

## 🚀 Implementation Phases

### **Phase 1: Training Script Nuclear Option** ⭐ **CRITICAL**
**Goal**: 16 training scripts → 1 universal script

**Tasks:**
- [ ] Extract common training logic to `src/training/trainer.py`
- [ ] Implement strategy pattern (LocalStrategy, RayStrategy)
- [ ] Create universal `train.py` with mode selection:
  ```bash
  train.py --mode={local|ray} --config=config.yaml [--steps=N] [--quick]
  ```
- [ ] Test against current working Ray cluster
- [ ] **DELETE 15 training scripts** (nuclear option - no compatibility)
- [ ] Update any scripts that reference old training files

**Success Criteria:**
- Current 7-hour Ray training works with new `train.py`
- Can run quick local tests with same script
- All monitoring integrations preserved

### **Phase 2: Single Pane of Glass Monitoring** ⭐ **HIGH PRIORITY**
**Goal**: One Grafana dashboard for all metrics

**Current Fragmentation:**
- Ray Dashboard: http://<gpu-host>:31265
- MLflow UI: http://<gpu-host>:30500  
- Grafana: http://<gpu-host>:30301
- Aim Tracking: http://<gpu-host>:30480

**Target**: Everything flows to Grafana at http://<gpu-host>:30301

**Tasks:**
- [ ] Configure MLflow metrics export to Prometheus
- [ ] Configure Aim metrics export to Prometheus  
- [ ] Integrate Ray cluster metrics into Grafana
- [ ] Add GPU/NVIDIA metrics to Grafana
- [ ] Create unified dashboard layout:
  ```
  ┌─────────────────────────────────────────┐
  │ Training Progress (Loss, LR, Progress)  │
  ├─────────────────────────────────────────┤
  │ Resource Usage (GPU, CPU, Memory)       │
  ├─────────────────────────────────────────┤
  │ Ray Cluster Health (Workers, Jobs)      │
  ├─────────────────────────────────────────┤
  │ Infrastructure (Storage, Network)       │
  └─────────────────────────────────────────┘
  ```
- [ ] Standardize metric names and labels across sources
- [ ] Configure alerting for training failures/anomalies

**Success Criteria:**
- Single bookmark for all monitoring
- Training progress visible in real-time
- Infrastructure health at a glance
- Can debug issues without switching between UIs

### **Phase 3: Infrastructure Scorched Earth** 
**Goal**: Remove over-engineered deployment complexity

**DELETE Targets:**
- [ ] **kustomize/** directory entirely (37 YAML files → 0)
- [ ] **ansible/** directory (not using Ansible)
- [ ] **docker/** directory (multiple unused approaches)
- [ ] **helm/** directory (not using Helm)  
- [ ] **infrastructure/terraform/** (not using Terraform)
- [ ] **jsonnet/** directory (not using Jsonnet)
- [ ] **gitops/** directory (over-engineered for current needs)
- [ ] 40+ deployment scripts in `scripts/` (keep only 3 core ones)

**Keep Only:**
- [ ] `k8s/raycluster-gpu.yaml` (working Ray cluster)
- [ ] `k8s/monitoring-stack.yaml` (unified monitoring)
- [ ] `k8s/operators.yaml` (K8s operators)
- [ ] `scripts/deploy-ray-cluster.sh` (working deployment)
- [ ] `scripts/deploy-monitoring.sh` (monitoring setup)
- [ ] `scripts/deploy-operators.sh` (operator setup)

**Success Criteria:**
- Current deployment workflow still works
- 90%+ reduction in infrastructure files
- Clear, simple deployment process

### **Phase 4: Config & Test Cleanup**
**Goal**: Single config system, clean test structure

**Config Consolidation:**
- [ ] Extend Pydantic config to handle all training scenarios
- [ ] Migrate remaining YAML configs to unified schema
- [ ] Remove old config classes and manual parsing
- [ ] Standardize config file naming

**Test Restructure:**
- [ ] Extract common test utilities to `tests/conftest.py`
- [ ] Remove duplicate test fixtures and helpers
- [ ] Organize tests by type (unit/integration/e2e)
- [ ] Remove complex test hierarchies

**Success Criteria:**
- Single config validation system
- DRY test utilities
- Clear test organization

## 🛡️ Future DRY/YAGNI Guidelines

### **Zero Tolerance Policies:**
1. **No duplicate training scripts** - Everything goes through `train.py`
2. **No multiple config systems** - Pydantic only
3. **No duplicate deployment methods** - One canonical approach
4. **No "just in case" features** - Build only what's needed now

### **Before Adding New Code Checklist:**
- [ ] Does this already exist? (Search first)
- [ ] Will we actually use this? (No speculative features)
- [ ] Can we extend existing code? (Prefer extension over duplication)
- [ ] Does this fit the established patterns? (Consistency check)

### **Monthly DRY/YAGNI Audit:**
- [ ] Check for new duplicate code
- [ ] Remove unused imports/files
- [ ] Question complex abstractions
- [ ] Eliminate redundant approaches

## 📊 Expected Results

**Metrics:**
- **Training Scripts**: 16 → 1 (94% reduction)
- **Infrastructure Files**: ~100 → ~10 (90% reduction)  
- **Monitoring UIs**: 4 → 1 (consolidated)
- **Config Systems**: 3+ → 1 (Pydantic only)

**Benefits:**
- **Maintenance Burden**: 80%+ reduction
- **Cognitive Load**: Dramatically simplified
- **Debugging**: Single code path to debug
- **Onboarding**: "Run `train.py --mode=ray --config=X`"
- **Monitoring**: Single dashboard for everything

## 🎯 Success Criteria

**Phase 1 Complete When:**
- Current 7-hour Ray training works with single `train.py`
- All 15 old training scripts deleted
- Local development workflow preserved

**Phase 2 Complete When:**  
- All metrics visible in single Grafana dashboard
- No need to check multiple monitoring UIs
- Training progress clearly visible in real-time

**Phase 3 Complete When:**
- Deployment reduced to 3 core scripts
- Infrastructure complexity eliminated
- Current workflow still functions

**Final Success:**
- New team member can understand entire system in 30 minutes
- Single command to start training: `train.py --mode=ray --config=prod`
- Single URL to monitor everything: Grafana dashboard
- Zero duplicate code patterns

---

*This plan prioritizes the highest-impact changes first while maintaining working functionality throughout the refactoring process.*