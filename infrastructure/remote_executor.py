"""
Remote execution utilities for distributed training setup.

Provides secure SSH-based remote command execution and file transfer
for setting up and managing the distributed training infrastructure.
"""

import logging
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

from .config import InfrastructureConfig

logger = logging.getLogger(__name__)


class RemoteExecutor:
    """Handles secure remote command execution on worker nodes."""

    def __init__(self, config: InfrastructureConfig, worker_node=None):
        self.config = config
        self.worker_node = worker_node or config.worker_nodes[0]  # Default to first worker

    def execute_command(self, command: str, timeout: int = 60) -> Tuple[bool, str, str]:
        """
        Execute a command on the remote worker node via SSH.

        Args:
            command: Command to execute
            timeout: Timeout in seconds

        Returns:
            Tuple of (success, stdout, stderr)
        """
        ssh_cmd = self.config.get_ssh_command_base(self.worker_node) + [command]

        try:
            logger.info(f"Executing on {self.worker_node.hostname}: {command}")

            result = subprocess.run(ssh_cmd, capture_output=True, text=True, timeout=timeout)

            success = result.returncode == 0
            stdout = result.stdout.strip()
            stderr = result.stderr.strip()

            if success:
                logger.debug(f"Command succeeded: {stdout}")
            else:
                logger.error(f"Command failed: {stderr}")

            return success, stdout, stderr

        except subprocess.TimeoutExpired:
            logger.error(f"Command timed out after {timeout}s: {command}")
            return False, "", f"Command timed out after {timeout}s"
        except Exception as e:
            logger.error(f"SSH execution failed: {e}")
            return False, "", str(e)

    def copy_file(self, local_path: str, remote_path: str) -> bool:
        """
        Copy a file to the remote worker node via SCP.

        Args:
            local_path: Local file path
            remote_path: Remote file path

        Returns:
            True if successful, False otherwise
        """
        scp_cmd = self.config.get_scp_command_base(self.worker_node, local_path, remote_path)

        try:
            logger.info(f"Copying {local_path} to {self.config.workstation_hostname}:{remote_path}")

            result = subprocess.run(
                scp_cmd,
                capture_output=True,
                text=True,
                timeout=300,  # 5 minute timeout for file transfers
            )

            if result.returncode == 0:
                logger.info("File copied successfully")
                return True
            else:
                logger.error(f"File copy failed: {result.stderr}")
                return False

        except subprocess.TimeoutExpired:
            logger.error("File copy timed out")
            return False
        except Exception as e:
            logger.error(f"SCP failed: {e}")
            return False

    def check_connectivity(self) -> bool:
        """
        Check if the workstation is reachable via SSH.

        Returns:
            True if reachable, False otherwise
        """
        success, _, _ = self.execute_command("echo 'SSH test'", timeout=10)
        return success

    def get_system_info(self) -> dict:
        """
        Get system information from the workstation.

        Returns:
            Dictionary with system information
        """
        info = {}

        # Get GPU information
        success, stdout, _ = self.execute_command(
            "nvidia-smi --query-gpu=count,name,memory.total --format=csv,noheader,nounits"
        )
        if success:
            gpu_lines = stdout.split("\\n")
            info["gpus"] = []
            for line in gpu_lines:
                if line.strip():
                    parts = line.split(", ")
                    if len(parts) >= 3:
                        info["gpus"].append({"name": parts[1], "memory_mb": int(parts[2])})

        # Get CPU information
        success, stdout, _ = self.execute_command("nproc")
        if success:
            info["cpu_cores"] = int(stdout)

        # Get memory information
        success, stdout, _ = self.execute_command("free -m | grep '^Mem:' | awk '{print $2}'")
        if success:
            info["memory_mb"] = int(stdout)

        # Get disk space
        success, stdout, _ = self.execute_command("df -h / | tail -1 | awk '{print $4}'")
        if success:
            info["disk_free"] = stdout

        # Check if Ray is already running
        success, stdout, _ = self.execute_command("ray status")
        info["ray_running"] = success and "Ray runtime started" in stdout

        return info

    def setup_workstation_environment(self) -> bool:
        """
        Set up the Python environment and dependencies on the workstation.

        Returns:
            True if successful, False otherwise
        """
        commands = [
            # Update package manager
            "sudo apt update",
            # Install Python dependencies if not already installed
            "which python3 || sudo apt install -y python3 python3-pip",
            # Install Ray and other dependencies
            "pip3 install --user ray[train] torch transformers datasets wandb python-dotenv",
            # Create necessary directories
            f"mkdir -p {self.config.nas_mount_path}",
            f"mkdir -p ~/.config/ray",
            # Add user to relevant groups for NAS access
            "sudo usermod -a -G users $USER",
        ]

        for cmd in commands:
            success, stdout, stderr = self.execute_command(cmd, timeout=300)
            if not success:
                logger.error(f"Failed to execute: {cmd}")
                logger.error(f"Error: {stderr}")
                return False

            logger.info(f"✓ {cmd}")

        return True

    def mount_nas(self) -> bool:
        """
        Mount the NAS on the workstation.

        Returns:
            True if successful, False otherwise
        """
        # First, copy the mount script to the workstation
        mount_script_path = Path("infrastructure/mount_nas.sh")
        remote_script_path = f"/tmp/mount_nas.sh"

        if not self.copy_file(str(mount_script_path), remote_script_path):
            logger.error("Failed to copy mount script to workstation")
            return False

        # Make script executable and run it
        success, _, stderr = self.execute_command(
            f"chmod +x {remote_script_path} && {remote_script_path}"
        )

        if not success:
            logger.error(f"Failed to mount NAS: {stderr}")
            return False

        # Verify mount was successful
        success, _, _ = self.execute_command(f"mountpoint -q {self.config.nas_mount_path}")
        if success:
            logger.info(f"✅ NAS successfully mounted at {self.config.nas_mount_path}")
            return True
        else:
            logger.error("NAS mount verification failed")
            return False

    def start_ray_worker(self) -> bool:
        """
        Start Ray worker on the workstation.

        Returns:
            True if successful, False otherwise
        """
        # Copy and execute Ray worker start script
        worker_script_path = Path("infrastructure/start_ray_worker.sh")
        remote_script_path = f"/tmp/start_ray_worker.sh"

        if not self.copy_file(str(worker_script_path), remote_script_path):
            logger.error("Failed to copy Ray worker script to workstation")
            return False

        # Make script executable and run it
        success, stdout, stderr = self.execute_command(
            f"chmod +x {remote_script_path} && {remote_script_path}"
        )

        if not success:
            logger.error(f"Failed to start Ray worker: {stderr}")
            return False

        logger.info("✅ Ray worker started successfully")
        logger.info(f"Output: {stdout}")
        return True

    def stop_ray_worker(self) -> bool:
        """
        Stop Ray worker on the workstation.

        Returns:
            True if successful, False otherwise
        """
        success, stdout, stderr = self.execute_command("ray stop")

        if success:
            logger.info("✅ Ray worker stopped")
            return True
        else:
            logger.warning(f"Ray stop command failed: {stderr}")
            return False


def test_remote_connection(config: InfrastructureConfig) -> bool:
    """
    Test remote connection and gather system information.

    Args:
        config: Infrastructure configuration

    Returns:
        True if connection successful, False otherwise
    """
    executor = RemoteExecutor(config)

    print(f"🔍 Testing connection to {config.workstation_hostname}...")

    if not executor.check_connectivity():
        print("❌ Cannot connect to workstation via SSH")
        print("Please check:")
        print("1. SSH agent is running and key is loaded")
        print("2. Workstation is reachable")
        print("3. SSH configuration is correct")
        return False

    print("✅ SSH connection successful")

    # Get system information
    print("📊 Gathering system information...")
    info = executor.get_system_info()

    print(f"CPU Cores: {info.get('cpu_cores', 'Unknown')}")
    print(f"Memory: {info.get('memory_mb', 'Unknown')} MB")
    print(f"Disk Free: {info.get('disk_free', 'Unknown')}")

    if "gpus" in info:
        print(f"GPUs: {len(info['gpus'])}")
        for i, gpu in enumerate(info["gpus"]):
            print(f"  GPU {i}: {gpu['name']} ({gpu['memory_mb']} MB)")
    else:
        print("GPUs: Not detected")

    if info.get("ray_running", False):
        print("Ray: Already running")
    else:
        print("Ray: Not running")

    return True


if __name__ == "__main__":
    from .config import load_config, validate_environment

    try:
        validate_environment()
        config = load_config()
        test_remote_connection(config)
    except Exception as e:
        print(f"❌ Test failed: {e}")
