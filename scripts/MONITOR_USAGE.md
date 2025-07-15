# Monitor Usage Guide

The **Monitor** (`./monitor` or `python scripts/monitor.py`) is a unified monitoring tool with duration and type flags for all training monitoring needs.

## 🎯 **Common Usage Patterns**

### **Quick Status Checks**
```bash
# GPU and local process status
./monitor --type local --duration once

# MLflow experiments status
./monitor --type mlflow --duration once

# Full system health check
./monitor --type full --duration once
```

### **Continuous Monitoring**
```bash
# Monitor specific Ray job until completion
./monitor --type ray --job-id raysubmit_abc123 --duration continuous

# Auto-recovery monitoring for 8 hours
./monitor --type full --duration 8h --interval 30m --auto-recover

# Hourly health checks
./monitor --type full --duration continuous --interval 1h
```

### **Specific Service Monitoring**
```bash
# Only GPU monitoring
./monitor --services gpu --duration once

# Ray cluster + MLflow
./monitor --services ray mlflow --duration 30m --interval 5m

# Logs analysis only
./monitor --services logs --duration once
```

### **Different Output Formats**
```bash
# JSON output for automation
./monitor --type full --duration once --format json

# Markdown for reports
./monitor --type full --duration once --format markdown

# Human-readable text (default)
./monitor --type full --duration once
```

## 📋 **Parameter Reference**

### **Monitor Types**
- `--type local` - Local GPU and logs monitoring
- `--type ray` - Ray cluster and jobs monitoring
- `--type mlflow` - MLflow experiments monitoring
- `--type full` - All services monitoring

### **Duration Options**
- `--duration once` - Single check and exit
- `--duration continuous` - Monitor until interrupted
- `--duration 8h` - Monitor for 8 hours
- `--duration 30m` - Monitor for 30 minutes
- `--duration 60s` - Monitor for 60 seconds

### **Interval Options**
- `--interval 30s` - Check every 30 seconds
- `--interval 5m` - Check every 5 minutes
- `--interval 1h` - Check every hour

### **Output Formats**
- `--format text` - Human-readable (default)
- `--format json` - Machine-readable JSON
- `--format markdown` - Documentation-friendly

### **Services**
- `--services ray` - Ray cluster only
- `--services mlflow` - MLflow only
- `--services gpu` - GPU monitoring only
- `--services logs` - Log analysis only
- `--services ray mlflow gpu` - Multiple services

### **Recovery Options**
- `--auto-recover` - Enable automatic job recovery
- `--max-attempts 3` - Maximum recovery attempts

## ⚙️ **Configuration**

### **Environment Variables**
The monitor uses environment variables from `.env`:

```bash
RAY_DASHBOARD_URL=http://<gpu-host>:31265
MLFLOW_TRACKING_URI=http://<gpu-host>:30500
```

### **Configuration File**
Create `configs/monitoring.yaml` for advanced settings:

```yaml
ray_address: "http://<gpu-host>:31265"
mlflow_uri: "http://<gpu-host>:30500"
log_dir: "./logs"
recovery:
  max_attempts: 3
  strategies: ["restart", "recreate"]
alerts:
  enabled: false
  webhook_url: ""
```

## 🎉 **Features**

- ✅ **Multiple output formats** (text, JSON, markdown)
- ✅ **Flexible duration control** (once, continuous, timed)
- ✅ **Service selection** (monitor only what you need)
- ✅ **Automatic recovery** (restart failed jobs)
- ✅ **Unified configuration** (environment variables + config files)
- ✅ **Consistent error handling** across all monitoring types
