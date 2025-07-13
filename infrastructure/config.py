"""
Configuration management for distributed training infrastructure.

Uses environment variables and dotenv for secure configuration management.
All machine-specific and sensitive information is loaded from .env file.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

try:
    # Load .env file from the project root
    from pathlib import Path

    from dotenv import load_dotenv

    env_path = Path(__file__).parent.parent / ".env"
    load_dotenv(env_path)
except ImportError:
    print("Warning: python-dotenv not installed. Install with: pip install python-dotenv")


@dataclass
class WorkerNode:
    """Configuration for a single worker node."""

    hostname: str
    ip: str
    gpus: int


@dataclass
class InfrastructureConfig:
    """Configuration for distributed training infrastructure loaded from environment."""

    # Head Node Configuration
    head_node_ip: str = field(default_factory=lambda: os.getenv("HEAD_NODE_IP", "192.168.1.100"))

    # Worker Nodes (parsed from comma-separated values)
    worker_nodes: list[WorkerNode] = field(default_factory=list)

    # NAS Configuration
    nas_ip: str = field(default_factory=lambda: os.getenv("NAS_IP", "192.168.1.102"))

    # SSH Configuration
    ssh_user: str = field(default_factory=lambda: os.getenv("SSH_USER", "ndn"))
    ssh_key_path: str = field(default_factory=lambda: os.getenv("SSH_KEY_PATH", "~/.ssh/id_rsa"))
    ssh_port: int = field(default_factory=lambda: int(os.getenv("SSH_PORT", "22")))

    # Storage Configuration
    nas_mount_path: str = field(default_factory=lambda: os.getenv("NAS_MOUNT_PATH", "/mnt/nas"))
    datasets_base_path: str = field(
        default_factory=lambda: os.getenv("DATASETS_BASE_PATH", "/mnt/nas/datasets")
    )
    checkpoints_path: str = field(
        default_factory=lambda: os.getenv("CHECKPOINTS_PATH", "/mnt/nas/checkpoints")
    )
    logs_path: str = field(default_factory=lambda: os.getenv("LOGS_PATH", "/mnt/nas/logs"))
    local_cache_size_gb: int = field(
        default_factory=lambda: int(os.getenv("LOCAL_CACHE_SIZE_GB", "100"))
    )

    # Ray Cluster Configuration
    ray_head_port: int = field(default_factory=lambda: int(os.getenv("RAY_HEAD_PORT", "10001")))
    ray_dashboard_port: int = field(
        default_factory=lambda: int(os.getenv("RAY_DASHBOARD_PORT", "8265"))
    )
    ray_object_store_memory: int = field(
        default_factory=lambda: int(os.getenv("RAY_OBJECT_STORE_MEMORY", "2000000000"))
    )

    # Training Configuration
    global_batch_size: int = field(
        default_factory=lambda: int(os.getenv("GLOBAL_BATCH_SIZE", "256"))
    )
    sequence_length: int = field(default_factory=lambda: int(os.getenv("SEQUENCE_LENGTH", "2048")))
    max_tokens: int = field(default_factory=lambda: int(os.getenv("MAX_TOKENS", "100000000")))

    # NAS Configuration
    nas_type: str = field(default_factory=lambda: os.getenv("NAS_TYPE", "nfs"))
    nas_share_path: str = field(
        default_factory=lambda: os.getenv("NAS_SHARE_PATH", "/volume1/datasets")
    )
    nas_mount_options: str = field(
        default_factory=lambda: os.getenv("NAS_MOUNT_OPTIONS", "rw,soft,intr")
    )

    # Monitoring Configuration
    wandb_project: str = field(
        default_factory=lambda: os.getenv("WANDB_PROJECT", "sedd-smollm-training")
    )
    wandb_api_key: Optional[str] = field(default_factory=lambda: os.getenv("WANDB_API_KEY"))

    # Optional Database Configuration
    db_host: str = field(default_factory=lambda: os.getenv("DB_HOST", "localhost"))
    db_port: int = field(default_factory=lambda: int(os.getenv("DB_PORT", "5432")))
    db_name: str = field(default_factory=lambda: os.getenv("DB_NAME", "sedd_experiments"))
    db_user: str = field(default_factory=lambda: os.getenv("DB_USER", "postgres"))
    db_password: Optional[str] = field(default_factory=lambda: os.getenv("DB_PASSWORD"))

    # SmolLM3 dataset composition (Stage 1)
    dataset_composition: Dict[str, float] = field(
        default_factory=lambda: {"web": 0.85, "code": 0.12, "math": 0.03}
    )

    def __post_init__(self):
        """Validate configuration after initialization."""
        self._parse_worker_nodes()
        self._validate_config()
        self._expand_paths()

    def _parse_worker_nodes(self):
        """Parse worker nodes from environment variables."""
        hostnames = os.getenv("WORKER_HOSTNAMES", "<gpu-host>").split(",")
        ips = os.getenv("WORKER_IPS", "192.168.1.101").split(",")
        gpus = os.getenv("WORKER_GPUS", "2").split(",")

        # Ensure all lists have the same length
        max_len = max(len(hostnames), len(ips), len(gpus))
        hostnames = (hostnames * max_len)[:max_len]
        ips = (ips * max_len)[:max_len]
        gpus = (gpus * max_len)[:max_len]

        self.worker_nodes = [
            WorkerNode(hostname=hostnames[i].strip(), ip=ips[i].strip(), gpus=int(gpus[i].strip()))
            for i in range(max_len)
        ]

    def _validate_config(self):
        """Validate configuration values."""
        if not self.worker_nodes:
            raise ValueError("At least one worker node must be configured via WORKER_HOSTNAMES")

        if not self.ssh_user:
            raise ValueError("SSH_USER must be set in .env file")

        if sum(self.dataset_composition.values()) != 1.0:
            raise ValueError("Dataset composition must sum to 1.0")

    def _expand_paths(self):
        """Expand user paths like ~/."""
        self.ssh_key_path = os.path.expanduser(self.ssh_key_path)

    def get_ssh_command_base(self, worker_node: WorkerNode) -> list:
        """Get base SSH command for connecting to a worker node."""
        return [
            "ssh",
            "-i",
            self.ssh_key_path,
            "-p",
            str(self.ssh_port),
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            f"{self.ssh_user}@{worker_node.hostname}",
        ]

    def get_scp_command_base(
        self, worker_node: WorkerNode, local_path: str, remote_path: str
    ) -> list:
        """Get base SCP command for file transfer to a worker node."""
        return [
            "scp",
            "-i",
            self.ssh_key_path,
            "-P",
            str(self.ssh_port),
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            local_path,
            f"{self.ssh_user}@{worker_node.hostname}:{remote_path}",
        ]

    def get_ray_head_address(self) -> str:
        """Get Ray head node address for workers to connect to."""
        return f"{self.head_node_ip}:{self.ray_head_port}"

    def get_total_gpus(self) -> int:
        """Get total number of GPUs across all workers."""
        return sum(worker.gpus for worker in self.worker_nodes)

    def get_nas_mount_command(self) -> str:
        """Get NAS mount command based on NAS type."""
        if self.nas_type.lower() == "nfs":
            return f"sudo mount -t nfs -o {self.nas_mount_options} {self.nas_ip}:{self.nas_share_path} {self.nas_mount_path}"
        elif self.nas_type.lower() == "smb":
            return f"sudo mount -t cifs -o {self.nas_mount_options} //{self.nas_ip}{self.nas_share_path} {self.nas_mount_path}"
        else:
            raise ValueError(f"Unsupported NAS type: {self.nas_type}")

    def to_dict(self) -> Dict:
        """Convert config to dictionary for serialization."""
        result = {}
        for field_name in self.__dataclass_fields__:
            value = getattr(self, field_name)
            if field_name in ["wandb_api_key", "db_password"] and value:
                # Mask sensitive fields
                result[field_name] = "***"
            else:
                result[field_name] = value
        return result


def load_config() -> InfrastructureConfig:
    """Load configuration from environment variables."""
    return InfrastructureConfig()


def validate_environment():
    """Validate that all required environment variables are set."""
    required_vars = [
        "WORKER_HOSTNAMES",
        "SSH_USER",
    ]

    missing_vars = []
    for var in required_vars:
        if not os.getenv(var):
            missing_vars.append(var)

    if missing_vars:
        raise EnvironmentError(
            f"Missing required environment variables: {', '.join(missing_vars)}\n"
            f"Please create a .env file or set these variables.\n"
            f"See .env.example for reference."
        )


def print_config_summary(config: InfrastructureConfig):
    """Print a summary of the current configuration."""
    print("📋 Configuration Summary:")
    print("=" * 50)
    print(f"Head Node: {config.head_node_ip}:{config.ray_head_port}")
    print(f"SSH User: {config.ssh_user}")
    print("Worker Nodes:")
    for i, worker in enumerate(config.worker_nodes):
        print(f"  {i+1}. {worker.hostname} ({worker.ip}) - {worker.gpus} GPUs")
    print(f"Total GPUs: {config.get_total_gpus()}")
    print(f"NAS: {config.nas_ip} ({config.nas_type.upper()})")
    print(f"Dashboard: http://localhost:{config.ray_dashboard_port}")
    print(f"Global Batch Size: {config.global_batch_size}")
    print(f"Max Tokens: {config.max_tokens:,}")
    print("=" * 50)


if __name__ == "__main__":
    try:
        validate_environment()
        config = load_config()
        print_config_summary(config)
        print("✅ Configuration loaded successfully!")
    except Exception as e:
        print(f"❌ Configuration error: {e}")
