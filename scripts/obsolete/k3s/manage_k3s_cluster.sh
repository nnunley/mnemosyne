#!/bin/bash
# Manage K3s cluster

case "$1" in
    start)
        echo "🚀 Starting K3s cluster..."
        echo "Starting server on NAS..."
        ssh <user>@as6604t-b9cb "cd ~/k3s/bin && ./start-k3s-server.sh &"

        sleep 15

        echo "Starting agent on workstation..."
        ssh <user>@<gpu-host> "cd ~/k3s/bin && ./start-k3s-agent.sh &"

        sleep 10
        echo "✅ Cluster should be starting..."
        ;;

    stop)
        echo "🛑 Stopping K3s cluster..."
        ssh <user>@<gpu-host> "pkill -f k3s"
        ssh <user>@as6604t-b9cb "cd ~/k3s/bin && ./stop-k3s.sh"
        echo "✅ Cluster stopped"
        ;;

    status)
        echo "📊 K3s Cluster Status:"
        echo ""
        echo "NAS (server):"
        ssh <user>@as6604t-b9cb "ps aux | grep k3s | grep -v grep || echo 'Not running'"
        echo ""
        echo "Workstation (agent):"
        ssh <user>@<gpu-host> "ps aux | grep k3s | grep -v grep || echo 'Not running'"
        ;;

    kubectl)
        shift
        ssh <user>@as6604t-b9cb "cd ~/k3s/bin && ./kubectl.sh $*"
        ;;

    kubeconfig)
        echo "📄 Copying kubeconfig..."
        scp <user>@as6604t-b9cb:~/k3s/data/kubeconfig.yaml ~/.kube/config-k3s
        sed -i.bak 's/127.0.0.1/<nas-host>/g' ~/.kube/config-k3s
        echo "✅ Kubeconfig saved to ~/.kube/config-k3s"
        echo "Use: export KUBECONFIG=~/.kube/config-k3s"
        ;;

    *)
        echo "Usage: $0 {start|stop|status|kubectl|kubeconfig}"
        echo ""
        echo "Examples:"
        echo "  $0 start           # Start the cluster"
        echo "  $0 status          # Check cluster status"
        echo "  $0 kubectl get nodes  # Run kubectl command"
        echo "  $0 kubeconfig      # Get kubeconfig file"
        echo "  $0 stop            # Stop the cluster"
        ;;
esac
