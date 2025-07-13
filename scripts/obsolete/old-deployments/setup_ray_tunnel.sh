#!/bin/bash
# Set up SSH tunnel to access Ray on workstation

echo "🔗 Setting up SSH tunnel to Ray cluster on <gpu-host>"
echo "This will forward local ports to access Ray services"
echo ""

# Kill any existing tunnels
pkill -f "ssh.*10001:localhost:10001.*<gpu-host>" 2>/dev/null
pkill -f "ssh.*8265:localhost:8265.*<gpu-host>" 2>/dev/null

# Set up tunnels
echo "📡 Creating tunnels..."
ssh -f -N -L 10001:localhost:10001 <user>@<gpu-host>
ssh -f -N -L 8265:localhost:8265 <user>@<gpu-host>

echo ""
echo "✅ Tunnels established!"
echo ""
echo "🔗 Ray services now accessible locally:"
echo "• Ray API: localhost:10001"
echo "• Ray Dashboard: http://localhost:8265"
echo ""
echo "📝 Update your training scripts to use:"
echo "  --ray-address localhost:10001"
echo ""
echo "To stop tunnels: pkill -f 'ssh.*10001.*<gpu-host>'"
