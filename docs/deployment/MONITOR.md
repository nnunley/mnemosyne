# Monitor

Simple unified monitoring tool for all training infrastructure.

## Quick Start

```bash
# Check system health
./monitor --type full --duration once

# Monitor Ray job
./monitor --type ray --job-id <job_id> --duration continuous

# Monitor with auto-recovery
./monitor --type full --duration 8h --auto-recover
```

## Documentation

See [`scripts/MONITOR_USAGE.md`](scripts/MONITOR_USAGE.md) for complete usage guide.

## Examples

```bash
# Local GPU status
./monitor --type local --duration once

# MLflow experiments
./monitor --type mlflow --duration once

# JSON output for automation
./monitor --type full --duration once --format json
```
