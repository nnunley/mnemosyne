# \!/usr/bin/env python3
"""Training Monitor for SEDD"""

import os
import time
from datetime import datetime
from pathlib import Path


def monitor():
    print("SEDD Training Monitor")
    print("=" * 50)

    # Check process
    ps_output = os.popen("ps aux | grep train_sedd_phase1 | grep -v grep").read()
    if ps_output:
        print("✅ Training is running")
        parts = ps_output.strip().split()
        print(f"   PID: {parts[1]}")
        print(f"   CPU: {parts[2]}%")
        print(f"   Memory: {parts[3]}%")
    else:
        print("❌ Training not running")

    # Check logs
    log_files = list(Path("logs").glob("sedd_phase1_*.log"))
    if log_files:
        latest_log = max(log_files, key=lambda x: x.stat().st_mtime)
        print(f"\n📄 Latest log: {latest_log}")
        # Show last few lines
        with open(latest_log, "r") as f:
            lines = f.readlines()
            if lines:
                print("\nLast 5 lines:")
                for line in lines[-5:]:
                    print(f"  {line.strip()}")

    # Check checkpoints
    checkpoint_dir = Path("checkpoints/sedd_phase1")
    if checkpoint_dir.exists():
        checkpoints = list(checkpoint_dir.glob("*.pt"))
        if checkpoints:
            print(f"\n💾 Checkpoints found: {len(checkpoints)}")
            latest = max(checkpoints, key=lambda x: x.stat().st_mtime)
            print(f"   Latest: {latest.name}")


if __name__ == "__main__":
    while True:
        os.system("clear")
        monitor()
        print(f"\nLast updated: {datetime.now().strftime('%H:%M:%S')}")
        print("Press Ctrl+C to exit")
        time.sleep(5)
