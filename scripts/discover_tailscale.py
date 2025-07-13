#!/usr/bin/env python3
"""
Tailscale Host Discovery Tool

This script shows you all available Tailscale hosts and helps map them
to your Titans services. Run this before setting up networking to see
what's available.
"""

import json
import subprocess
import sys
from typing import Dict, List


def get_tailscale_status() -> Dict:
    """Get Tailscale status in JSON format."""
    try:
        result = subprocess.run(
            ["tailscale", "status", "--json"], capture_output=True, text=True, timeout=10
        )

        if result.returncode == 0:
            return json.loads(result.stdout)
        else:
            print(f"❌ Tailscale status failed: {result.stderr}")
            return {}

    except subprocess.TimeoutExpired:
        print("❌ Tailscale command timed out")
        return {}
    except FileNotFoundError:
        print("❌ Tailscale not found. Install from: https://tailscale.com/download")
        return {}
    except json.JSONDecodeError:
        print("❌ Could not parse Tailscale status")
        return {}


def display_hosts(status: Dict):
    """Display all discovered Tailscale hosts."""
    peers = status.get("Peer", {})
    self_info = status.get("Self", {})

    print("🌐 Tailscale Network Status")
    print("=" * 50)

    # Show self first
    if self_info:
        hostname = self_info.get("HostName", "Unknown")
        ips = self_info.get("TailscaleIPs", [])
        os_type = self_info.get("OS", "Unknown")

        print(f"📱 Current Device: {hostname}")
        print(f"   IP: {ips[0] if ips else 'No IP'}")
        print(f"   OS: {os_type}")
        print()

    if not peers:
        print("❌ No other devices found on Tailscale network")
        print("   Make sure other devices are connected and online")
        return

    print("🔍 Available Peers:")
    for i, (peer_key, peer_info) in enumerate(peers.items(), 1):
        hostname = peer_info.get("HostName", "Unknown")
        dns_name = peer_info.get("DNSName", "")
        ips = peer_info.get("TailscaleIPs", [])
        os_type = peer_info.get("OS", "Unknown")
        online = peer_info.get("Online", False)
        last_seen = peer_info.get("LastSeen", "")

        status_icon = "🟢" if online else "🔴"

        print(f"  {i}. {status_icon} {hostname}")
        print(f"     DNS: {dns_name}")
        print(f"     IP:  {ips[0] if ips else 'No IP'}")
        print(f"     OS:  {os_type}")
        if not online and last_seen:
            print(f"     Last seen: {last_seen}")
        print()


def suggest_mapping(status: Dict) -> Dict[str, str]:
    """Suggest which hosts should run which services."""
    peers = status.get("Peer", {})
    suggestions = {}

    print("💡 Service Mapping Suggestions:")
    print("=" * 50)

    # Services we need to map
    services = {
        "ray_head": "Ray cluster head node (needs GPU)",
        "mlflow": "MLflow experiment tracking",
        "seaweedfs": "SeaweedFS S3 storage",
        "redis": "Redis coordination",
        "minio": "MinIO backup storage",
    }

    # Look for likely candidates
    gpu_hosts = []
    linux_hosts = []
    storage_hosts = []

    for hostname, peer_info in peers.items():
        hostname_lower = hostname.lower()
        dns_lower = peer_info.get("DNSName", "").lower()
        os_type = peer_info.get("OS", "").lower()
        online = peer_info.get("Online", False)

        if not online:
            continue

        # GPU/ML workstation patterns
        gpu_patterns = ["gpu", "rtx", "cuda", "ml", "workstation", "server"]
        if any(pattern in hostname_lower or pattern in dns_lower for pattern in gpu_patterns):
            gpu_hosts.append(hostname)

        # Linux hosts (good for containers/services)
        if "linux" in os_type:
            linux_hosts.append(hostname)

        # Storage patterns
        storage_patterns = ["nas", "storage", "backup", "minio"]
        if any(pattern in hostname_lower or pattern in dns_lower for pattern in storage_patterns):
            storage_hosts.append(hostname)

    # Make suggestions
    for service, description in services.items():
        print(f"\n🔧 {service}: {description}")

        if service in ["ray_head", "mlflow", "seaweedfs", "redis"]:
            # These need a powerful host, prefer GPU hosts
            candidates = gpu_hosts or linux_hosts
        else:  # minio
            # Storage can go anywhere, prefer dedicated storage
            candidates = storage_hosts or linux_hosts or gpu_hosts

        if candidates:
            print(f"   Suggested host: {candidates[0]}")
            suggestions[service] = candidates[0]
            if len(candidates) > 1:
                print(f"   Alternatives: {', '.join(candidates[1:])}")
        else:
            print("   ❌ No suitable hosts found")

    return suggestions


def create_mapping_config(suggestions: Dict[str, str]):
    """Create a mapping configuration file."""
    config_file = "tailscale_mapping.json"

    print(f"\n💾 Saving suggestions to {config_file}")

    with open(config_file, "w") as f:
        json.dump(suggestions, f, indent=2)

    print("✅ Configuration saved!")
    print(f"\nTo use these mappings:")
    print(f"1. Review and edit {config_file} if needed")
    print("2. Run: python scripts/setup_networking.py")
    print("3. The system will use your custom mappings")


def main():
    """Main discovery function."""
    print("🚀 Tailscale Host Discovery for Titans")
    print("=" * 50)

    # Get Tailscale status
    status = get_tailscale_status()

    if not status:
        print("\n💡 Troubleshooting:")
        print("1. Install Tailscale: https://tailscale.com/download")
        print("2. Connect to network: sudo tailscale up")
        print("3. Ensure other devices are online")
        return

    # Display all hosts
    display_hosts(status)

    # Make suggestions
    suggestions = suggest_mapping(status)

    if suggestions:
        # Save configuration
        create_mapping_config(suggestions)
    else:
        print("\n❌ Could not create mapping suggestions")
        print("You may need to map services manually during setup")

    print("\n🎯 Next Steps:")
    print("1. Activate Tailscale on all devices: sudo tailscale up")
    print("2. Ensure services are running on target hosts")
    print("3. Run: python scripts/setup_networking.py")


if __name__ == "__main__":
    main()
