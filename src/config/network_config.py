"""
Network Configuration Manager for Titans Home Lab

This module provides transparent network configuration that works with:
- Local network IPs (<lan-subnet>)
- Tailscale IPs (100.x.x.x)
- Hostnames and service discovery

Automatically detects the best connection method and updates all endpoints.
"""

import json
import os
import socket
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class NetworkEndpoint:
    """Network endpoint with multiple connection options."""

    service_name: str
    local_hostname: str
    local_ip: str
    tailscale_hostname: Optional[str] = None
    tailscale_ip: Optional[str] = None
    port: int = 6379
    protocol: str = "tcp"

    def get_best_address(self) -> str:
        """Get the best available address for this endpoint."""
        # Priority: Tailscale hostname > Local hostname > Tailscale IP > Local IP
        candidates = [
            f"{self.tailscale_hostname}:{self.port}" if self.tailscale_hostname else None,
            f"{self.local_hostname}:{self.port}",
            f"{self.tailscale_ip}:{self.port}" if self.tailscale_ip else None,
            f"{self.local_ip}:{self.port}",
        ]

        for candidate in candidates:
            if candidate and self._test_connection(candidate):
                return candidate

        # Fallback to local IP
        return f"{self.local_ip}:{self.port}"

    def _test_connection(self, address: str) -> bool:
        """Test if we can connect to an address."""
        try:
            host, port = address.split(":")
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(2)
            result = sock.connect_ex((host, int(port)))
            sock.close()
            return result == 0
        except:
            return False


@dataclass
class HomeLabConfig:
    """Complete home lab network configuration."""

    # Ray cluster (Kubernetes service)
    ray_head: NetworkEndpoint = field(
        default_factory=lambda: NetworkEndpoint(
            service_name="ray_head",
            local_hostname="sedd-ray-head-service.ray-cluster.svc.cluster.local",
            local_ip="<gpu-host>",
            port=30001,  # NodePort for external access
        )
    )

    # MLflow tracking
    mlflow: NetworkEndpoint = field(
        default_factory=lambda: NetworkEndpoint(
            service_name="mlflow",
            local_hostname="as6604t-b9cb.local",
            local_ip="<gpu-host>",
            port=30500,  # NodePort for K8s MLflow service
        )
    )

    # Aim tracking
    aim: NetworkEndpoint = field(
        default_factory=lambda: NetworkEndpoint(
            service_name="aim",
            local_hostname="aim-server.aim-tracking.svc.cluster.local",
            local_ip="<gpu-host>",
            port=53800,
        )
    )

    # Storage services
    seaweedfs: NetworkEndpoint = field(
        default_factory=lambda: NetworkEndpoint(
            service_name="seaweedfs",
            local_hostname="seaweedfs-s3.seaweedfs.svc.cluster.local",
            local_ip="<gpu-host>",
            port=8333,
        )
    )

    minio: NetworkEndpoint = field(
        default_factory=lambda: NetworkEndpoint(
            service_name="minio",
            local_hostname="as6604t-b9cb.local",
            local_ip="<nas-host>",
            port=9000,
        )
    )

    # Redis coordination
    redis: NetworkEndpoint = field(
        default_factory=lambda: NetworkEndpoint(
            service_name="redis",
            local_hostname="sedd-redis-service",
            local_ip="<gpu-host>",
            port=6379,
        )
    )


class NetworkManager:
    """Manages network configuration with automatic discovery."""

    def __init__(self, config_file: Optional[Path] = None):
        self.config_file = config_file or Path.home() / ".titans" / "network_config.json"
        self.config = HomeLabConfig()
        self._load_config()
        self._discover_tailscale()

    def _load_config(self):
        """Load saved network configuration."""
        if self.config_file.exists():
            try:
                with open(self.config_file, "r") as f:
                    data = json.load(f)
                    # Update endpoints with saved Tailscale info
                    for service_name, endpoint_data in data.items():
                        if hasattr(self.config, service_name):
                            endpoint = getattr(self.config, service_name)
                            endpoint.tailscale_hostname = endpoint_data.get("tailscale_hostname")
                            endpoint.tailscale_ip = endpoint_data.get("tailscale_ip")
            except Exception as e:
                print(f"Warning: Could not load network config: {e}")

    def _save_config(self):
        """Save current network configuration."""
        self.config_file.parent.mkdir(parents=True, exist_ok=True)

        data = {}
        for attr_name in dir(self.config):
            if not attr_name.startswith("_"):
                endpoint = getattr(self.config, attr_name)
                if isinstance(endpoint, NetworkEndpoint):
                    data[attr_name] = {
                        "tailscale_hostname": endpoint.tailscale_hostname,
                        "tailscale_ip": endpoint.tailscale_ip,
                    }

        with open(self.config_file, "w") as f:
            json.dump(data, f, indent=2)

    def _discover_tailscale(self):
        """Discover Tailscale network information."""
        try:
            # Check if Tailscale is running
            result = subprocess.run(
                ["tailscale", "status", "--json"], capture_output=True, text=True, timeout=5
            )

            if result.returncode == 0:
                status = json.loads(result.stdout)
                self._update_tailscale_info(status)
                self._save_config()
            else:
                print("Tailscale not running or not available")

        except (subprocess.TimeoutExpired, FileNotFoundError, json.JSONDecodeError):
            print("Could not query Tailscale status")

    def _update_tailscale_info(self, tailscale_status: Dict):
        """Update endpoints with Tailscale information."""
        peers = tailscale_status.get("Peer", {})

        print("🔍 Discovered Tailscale peers:")
        available_hosts = {}

        for peer_key, peer_info in peers.items():
            hostname = peer_info.get("HostName", "")
            dns_name = peer_info.get("DNSName", "")
            tailscale_ips = peer_info.get("TailscaleIPs", [])
            os_type = peer_info.get("OS", "")

            if not tailscale_ips:
                continue

            tailscale_ip = tailscale_ips[0]  # Use first IP

            # Store for interactive selection
            available_hosts[hostname] = {
                "hostname": hostname,
                "dns_name": dns_name,
                "ip": tailscale_ip,
                "os": os_type,
            }

            print(f"  • {hostname} ({dns_name}) - {tailscale_ip} [{os_type}]")

        # Interactive or automatic mapping
        self._map_hosts_to_services(available_hosts)

    def _map_hosts_to_services(self, available_hosts: Dict):
        """Map discovered hosts to services, with interactive fallback."""

        # First try automatic mapping based on known patterns
        auto_mapped = self._auto_map_hosts(available_hosts)

        # If we couldn't auto-map everything, show interactive selection
        unmapped_services = self._get_unmapped_services()

        if unmapped_services and available_hosts:
            print(f"\n❓ Need to map {len(unmapped_services)} services to Tailscale hosts:")
            self._interactive_host_mapping(available_hosts, unmapped_services)

    def _auto_map_hosts(self, available_hosts: Dict) -> Dict:
        """Automatically map hosts based on known patterns and explicit mapping."""
        mapped = {}

        # Known hostname mappings for this specific setup
        known_mappings = {
            "ndn": ["ray_head", "mlflow", "seaweedfs", "redis"],  # Linux workstation
            "<nas-host>": ["minio"],  # NAS
        }

        for hostname, host_info in available_hosts.items():
            hostname_lower = hostname.lower()
            dns_lower = host_info["dns_name"].lower()

            # Check known explicit mappings first
            if hostname in known_mappings:
                services = known_mappings[hostname]
                for service_name in services:
                    endpoint = getattr(self.config, service_name)
                    endpoint.tailscale_hostname = hostname
                    endpoint.tailscale_ip = host_info["ip"]
                    mapped[service_name] = hostname

                print(f"✅ Auto-mapped {hostname} → {', '.join(services)}")
                continue

            # Fallback to pattern matching for unknown hosts
            workstation_patterns = [
                "as6604t",
                "nas",
                "server",
                "workstation",
                "ray",
                "ml",
                "gpu",
                "ndn",
            ]

            # Check if this looks like the main ML/Kubernetes server
            if any(
                pattern in hostname_lower or pattern in dns_lower
                for pattern in workstation_patterns
            ):
                # Map multiple services to this host
                for service_name in ["ray_head", "mlflow", "seaweedfs", "redis"]:
                    if service_name not in mapped:  # Don't override explicit mappings
                        endpoint = getattr(self.config, service_name)
                        endpoint.tailscale_hostname = hostname
                        endpoint.tailscale_ip = host_info["ip"]
                        mapped[service_name] = hostname

                print(f"✅ Pattern-mapped {hostname} → ML/K8s services")

            # Check for storage-specific hosts
            storage_patterns = ["minio", "storage", "backup"]
            if any(
                pattern in hostname_lower or pattern in dns_lower for pattern in storage_patterns
            ):
                if "minio" not in mapped:  # Don't override explicit mappings
                    self.config.minio.tailscale_hostname = hostname
                    self.config.minio.tailscale_ip = host_info["ip"]
                    mapped["minio"] = hostname

                print(f"✅ Pattern-mapped {hostname} → MinIO storage")

        return mapped

    def _get_unmapped_services(self) -> List[str]:
        """Get list of services that don't have Tailscale endpoints."""
        unmapped = []

        for attr_name in ["ray_head", "mlflow", "seaweedfs", "redis", "minio"]:
            endpoint = getattr(self.config, attr_name)
            if not endpoint.tailscale_hostname and not endpoint.tailscale_ip:
                unmapped.append(attr_name)

        return unmapped

    def _interactive_host_mapping(self, available_hosts: Dict, unmapped_services: List[str]):
        """Interactive mapping when auto-detection fails."""
        print("\nAvailable Tailscale hosts:")
        host_list = list(available_hosts.keys())

        for i, hostname in enumerate(host_list):
            host_info = available_hosts[hostname]
            print(f"  {i+1}. {hostname} ({host_info['ip']}) [{host_info['os']}]")

        print(f"  {len(host_list)+1}. Skip mapping (use local endpoints)")

        for service in unmapped_services:
            while True:
                try:
                    choice = input(f"\nWhich host runs {service}? (1-{len(host_list)+1}): ").strip()

                    if choice == str(len(host_list) + 1):
                        print(f"⏭️  Skipping {service} (will use local endpoint)")
                        break

                    idx = int(choice) - 1
                    if 0 <= idx < len(host_list):
                        hostname = host_list[idx]
                        host_info = available_hosts[hostname]

                        endpoint = getattr(self.config, service)
                        endpoint.tailscale_hostname = hostname
                        endpoint.tailscale_ip = host_info["ip"]

                        print(f"✅ Mapped {service} → {hostname}")
                        break
                    else:
                        print("❌ Invalid choice, try again")

                except (ValueError, KeyboardInterrupt):
                    print("❌ Invalid input, try again (or Ctrl+C to skip)")
                    continue

    def get_ray_address(self) -> str:
        """Get the best Ray cluster address."""
        # For Kubernetes Ray, we need to use the NodePort format
        best_address = self.config.ray_head.get_best_address()
        return f"ray://{best_address}"

    def get_mlflow_uri(self) -> str:
        """Get the best MLflow tracking URI."""
        return f"http://{self.config.mlflow.get_best_address()}"

    def get_storage_endpoints(self) -> Dict[str, str]:
        """Get storage service endpoints."""
        return {
            "seaweedfs": f"s3://{self.config.seaweedfs.get_best_address()}",
            "minio": f"s3://{self.config.minio.get_best_address()}",
            "redis": f"redis://{self.config.redis.get_best_address()}",
        }

    def test_all_connections(self) -> Dict[str, bool]:
        """Test connectivity to all services."""
        results = {}

        for attr_name in dir(self.config):
            if not attr_name.startswith("_"):
                endpoint = getattr(self.config, attr_name)
                if isinstance(endpoint, NetworkEndpoint):
                    address = endpoint.get_best_address()
                    results[attr_name] = endpoint._test_connection(address)

        return results

    def refresh_discovery(self):
        """Refresh Tailscale discovery."""
        self._discover_tailscale()
        print("Network discovery refreshed")

    def print_status(self):
        """Print current network status."""
        print("=== Home Lab Network Status ===")
        print(f"Ray Head: {self.get_ray_address()}")
        print(f"MLflow: {self.get_mlflow_uri()}")

        storage = self.get_storage_endpoints()
        for name, endpoint in storage.items():
            print(f"{name.title()}: {endpoint}")

        print("\n=== Connection Tests ===")
        results = self.test_all_connections()
        for service, status in results.items():
            status_str = "✅ Connected" if status else "❌ Failed"
            print(f"{service}: {status_str}")


# Global network manager instance
_network_manager = None


def get_network_manager() -> NetworkManager:
    """Get the global network manager instance."""
    global _network_manager
    if _network_manager is None:
        _network_manager = NetworkManager()
    return _network_manager


def get_titans_endpoints() -> Dict[str, str]:
    """Get all Titans-relevant endpoints."""
    nm = get_network_manager()

    endpoints = {
        "ray_address": nm.get_ray_address(),
        "mlflow_uri": nm.get_mlflow_uri(),
    }

    # Add storage endpoints
    endpoints.update(nm.get_storage_endpoints())

    return endpoints


# Convenience functions for Titans config integration
def auto_configure_titans_networking(mnemosyne_config):
    """Automatically configure Titans with best network endpoints."""
    endpoints = get_titans_endpoints()

    # Update Ray settings
    if hasattr(mnemosyne_config.training, "ray_address"):
        mnemosyne_config.training.ray_address = endpoints["ray_address"]

    # Update MLflow settings
    mnemosyne_config.training.mlflow_tracking_uri = endpoints["mlflow_uri"]

    # Update storage settings
    mnemosyne_config.training.checkpoint_dir = endpoints["seaweedfs"] + "/checkpoints"

    return mnemosyne_config


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Home Lab Network Manager")
    parser.add_argument("--status", action="store_true", help="Show network status")
    parser.add_argument("--test", action="store_true", help="Test all connections")
    parser.add_argument("--refresh", action="store_true", help="Refresh Tailscale discovery")

    args = parser.parse_args()

    nm = NetworkManager()

    if args.refresh:
        nm.refresh_discovery()

    if args.status or not any([args.test, args.refresh]):
        nm.print_status()

    if args.test:
        results = nm.test_all_connections()
        failed = [name for name, status in results.items() if not status]
        if failed:
            print(f"\n❌ Failed connections: {', '.join(failed)}")
            exit(1)
        else:
            print("\n✅ All connections successful!")
