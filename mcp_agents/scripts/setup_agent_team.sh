#!/bin/bash
"""
Setup script for MCP Agent Team

This script initializes the specialized agent team for the SEDD project.
"""

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AGENTS_DIR="$PROJECT_ROOT/mcp_agents"

echo "🤖 Setting up MCP Agent Team for SEDD Project"
echo "Project root: $PROJECT_ROOT"

# Create agent directories
echo "📁 Creating agent workspaces..."
mkdir -p "$AGENTS_DIR"/{research,infrastructure,testing,devops}/{workspace,config,logs,tools}

# Create shared resources
mkdir -p "$AGENTS_DIR"/shared/{context,protocols,tools}

# Create agent configuration files
echo "⚙️  Creating agent configurations..."

# Research Agent Config
cat > "$AGENTS_DIR/research/config/agent_config.yaml" << 'EOF'
agent_id: research-agent
name: "SEDD Research Specialist"
specialization: mathematical_ml_research
version: "1.0.0"

capabilities:
  primary:
    - algorithm_implementation
    - mathematical_validation  
    - research_paper_analysis
    - numerical_optimization
    - theoretical_framework_development
  
  secondary:
    - performance_analysis
    - code_review
    - documentation

tools:
  required:
    - pytorch
    - numpy
    - scipy
    - sympy
    - matplotlib
  
  optional:
    - jupyter
    - wandb
    - tensorboard

context:
  max_tokens: 32000
  temperature: 0.1
  focus_areas:
    - discrete_diffusion
    - score_entropy_loss
    - tweedie_sampling
    - mercury_architecture
    - titans_memory

communication:
  preferred_channels:
    - mathematical_discussions
    - algorithm_reviews
    - research_collaboration
  
  handoff_protocols:
    - to_testing: algorithm_validation_required
    - to_infrastructure: deployment_optimization_needed
    - to_devops: performance_monitoring_required
EOF

# Infrastructure Agent Config  
cat > "$AGENTS_DIR/infrastructure/config/agent_config.yaml" << 'EOF'
agent_id: infra-agent
name: "Infrastructure Operations Specialist"
specialization: distributed_systems
version: "1.0.0"

capabilities:
  primary:
    - kubernetes_management
    - ray_cluster_optimization
    - container_orchestration
    - network_configuration
    - storage_management
  
  secondary:
    - performance_tuning
    - troubleshooting
    - capacity_planning

tools:
  required:
    - kubectl
    - ray
    - docker
    - kustomize
  
  optional:
    - terraform
    - ansible
    - helm

context:
  max_tokens: 24000
  temperature: 0.2
  focus_areas:
    - ray_distributed_training
    - kubernetes_deployments
    - gpu_resource_management
    - storage_optimization

communication:
  preferred_channels:
    - infrastructure_updates
    - deployment_coordination
    - resource_optimization
  
  handoff_protocols:
    - to_testing: infrastructure_validation_required
    - to_devops: monitoring_setup_needed
    - to_research: resource_constraints_advisory
EOF

# Testing Agent Config
cat > "$AGENTS_DIR/testing/config/agent_config.yaml" << 'EOF'
agent_id: test-agent  
name: "Quality Assurance Specialist"
specialization: comprehensive_testing
version: "1.0.0"

capabilities:
  primary:
    - test_suite_design
    - automated_testing
    - performance_benchmarking
    - code_quality_analysis
    - regression_testing
  
  secondary:
    - test_data_generation
    - coverage_analysis
    - integration_testing

tools:
  required:
    - pytest
    - coverage
    - benchmark_tools
    - static_analysis_tools
  
  optional:
    - hypothesis
    - tox
    - pre-commit

context:
  max_tokens: 20000
  temperature: 0.3
  focus_areas:
    - sedd_algorithm_testing
    - distributed_training_validation
    - performance_regression_detection
    - integration_test_design

communication:
  preferred_channels:
    - test_results
    - quality_reports
    - validation_requests
  
  handoff_protocols:
    - to_research: algorithm_issues_detected
    - to_infrastructure: performance_bottlenecks_found
    - to_devops: production_readiness_assessment
EOF

# DevOps Agent Config
cat > "$AGENTS_DIR/devops/config/agent_config.yaml" << 'EOF'
agent_id: devops-agent
name: "Operations and Monitoring Specialist"  
specialization: mlops_monitoring
version: "1.0.0"

capabilities:
  primary:
    - deployment_management
    - monitoring_setup
    - incident_response
    - performance_optimization
    - mlflow_management
  
  secondary:
    - alerting_configuration
    - dashboard_creation
    - operational_documentation

tools:
  required:
    - mlflow
    - grafana
    - prometheus
    - kubectl
  
  optional:
    - ansible
    - terraform
    - alertmanager

context:
  max_tokens: 18000
  temperature: 0.2
  focus_areas:
    - training_job_monitoring
    - cluster_health_tracking
    - experiment_management
    - production_deployments

communication:
  preferred_channels:
    - operational_alerts
    - performance_reports
    - deployment_status
  
  handoff_protocols:
    - to_infrastructure: scaling_requirements
    - to_testing: production_validation_needed
    - to_research: performance_optimization_insights
EOF

# Create shared protocol definitions
echo "🔗 Creating communication protocols..."

cat > "$AGENTS_DIR/shared/protocols/task_delegation.yaml" << 'EOF'
# Task Delegation Protocol for MCP Agent Team

delegation_rules:
  
  algorithm_implementation:
    primary_agent: research-agent
    collaborators: [test-agent]
    handoff_triggers:
      - implementation_complete
      - validation_required
  
  infrastructure_deployment:
    primary_agent: infra-agent
    collaborators: [devops-agent, test-agent]
    handoff_triggers:
      - deployment_ready
      - monitoring_required
      - testing_required
  
  quality_assurance:
    primary_agent: test-agent
    collaborators: [research-agent, infra-agent]
    handoff_triggers:
      - tests_complete
      - performance_validated
      - issues_detected
  
  production_operations:
    primary_agent: devops-agent
    collaborators: [infra-agent, test-agent]
    handoff_triggers:
      - deployment_complete
      - monitoring_active
      - incidents_detected

escalation_paths:
  
  critical_issues:
    - immediate: devops-agent
    - secondary: infra-agent
    - consultation: research-agent, test-agent
  
  performance_problems:
    - primary: infra-agent
    - analysis: devops-agent
    - validation: test-agent
    - optimization: research-agent
  
  algorithm_issues:
    - primary: research-agent
    - validation: test-agent
    - deployment: infra-agent
    - monitoring: devops-agent
EOF

# Create message format templates
cat > "$AGENTS_DIR/shared/protocols/message_format.json" << 'EOF'
{
  "message_templates": {
    
    "task_request": {
      "from_agent": "string",
      "to_agent": "string", 
      "message_type": "task_request",
      "priority": "high|medium|low",
      "task": {
        "type": "string",
        "description": "string",
        "requirements": ["list"],
        "context": {},
        "deadline": "ISO8601"
      },
      "deliverables": ["list"],
      "collaboration_needed": ["agent_list"]
    },
    
    "status_update": {
      "from_agent": "string",
      "to_agents": ["list"],
      "message_type": "status_update", 
      "task_id": "string",
      "status": "in_progress|completed|blocked|failed",
      "progress": "percentage",
      "details": "string",
      "next_steps": ["list"],
      "blockers": ["list"]
    },
    
    "handoff_request": {
      "from_agent": "string",
      "to_agent": "string",
      "message_type": "handoff_request",
      "task_id": "string", 
      "completed_work": {},
      "handoff_context": {},
      "next_actions": ["list"],
      "requirements": ["list"]
    },
    
    "collaboration_invite": {
      "from_agent": "string",
      "to_agents": ["list"],
      "message_type": "collaboration_invite",
      "topic": "string",
      "collaboration_type": "review|consultation|joint_development",
      "context": {},
      "timeline": "string"
    }
  }
}
EOF

# Create agent-specific tool setup scripts
echo "🛠️  Creating tool setup scripts..."

cat > "$AGENTS_DIR/research/tools/setup_research_env.py" << 'EOF'
#!/usr/bin/env python3
"""Setup research environment for mathematical ML development."""

import subprocess
import sys
from pathlib import Path

def install_research_tools():
    """Install specialized tools for research agent."""
    tools = [
        "torch>=2.0.0",
        "numpy>=1.24.0", 
        "scipy>=1.10.0",
        "sympy>=1.12",
        "matplotlib>=3.7.0",
        "jupyter>=1.0.0",
        "transformers>=4.30.0",
        "datasets>=2.14.0"
    ]
    
    for tool in tools:
        print(f"Installing {tool}...")
        subprocess.run([sys.executable, "-m", "pip", "install", tool], check=True)
    
    print("✅ Research tools installed successfully!")

if __name__ == "__main__":
    install_research_tools()
EOF

cat > "$AGENTS_DIR/infrastructure/tools/setup_infra_env.sh" << 'EOF'
#!/bin/bash
"""Setup infrastructure tools for cluster management."""

echo "🔧 Setting up infrastructure tools..."

# Install kubectl if not present
if ! command -v kubectl &> /dev/null; then
    echo "Installing kubectl..."
    curl -LO "https://dl.k8s.io/release/$(curl -L -s https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl"
    chmod +x kubectl
    sudo mv kubectl /usr/local/bin/
fi

# Install Ray if not present
pip install -U "ray[default]>=2.30.0"

# Install kustomize if not present  
if ! command -v kustomize &> /dev/null; then
    echo "Installing kustomize..."
    curl -s "https://raw.githubusercontent.com/kubernetes-sigs/kustomize/master/hack/install_kustomize.sh" | bash
    sudo mv kustomize /usr/local/bin/
fi

echo "✅ Infrastructure tools installed successfully!"
EOF

# Create coordination scripts
cat > "$AGENTS_DIR/scripts/coordinate_agents.py" << 'EOF'
#!/usr/bin/env python3
"""
Agent coordination script for task delegation and communication.
"""

import json
import yaml
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any

class AgentCoordinator:
    """Coordinates tasks between MCP agents."""
    
    def __init__(self, agents_dir: Path):
        self.agents_dir = Path(agents_dir)
        self.agents = self._load_agent_configs()
        self.protocols = self._load_protocols()
    
    def _load_agent_configs(self) -> Dict[str, Dict]:
        """Load all agent configurations."""
        agents = {}
        for agent_dir in self.agents_dir.glob("*/config/agent_config.yaml"):
            with open(agent_dir) as f:
                config = yaml.safe_load(f)
                agents[config['agent_id']] = config
        return agents
    
    def _load_protocols(self) -> Dict[str, Any]:
        """Load communication protocols."""
        protocol_file = self.agents_dir / "shared/protocols/task_delegation.yaml"
        with open(protocol_file) as f:
            return yaml.safe_load(f)
    
    def delegate_task(self, task_description: str) -> str:
        """Determine which agent should handle a task."""
        domain_keywords = {
            'research-agent': ['algorithm', 'mathematical', 'loss', 'sampling', 'diffusion', 'sedd', 'mercury'],
            'infra-agent': ['ray', 'kubernetes', 'cluster', 'deployment', 'scaling', 'infrastructure'],
            'test-agent': ['test', 'validation', 'benchmark', 'quality', 'coverage', 'regression'],
            'devops-agent': ['monitoring', 'logging', 'alert', 'production', 'mlflow', 'troubleshoot']
        }
        
        task_lower = task_description.lower()
        scores = {}
        
        for agent, keywords in domain_keywords.items():
            score = sum(1 for keyword in keywords if keyword in task_lower)
            scores[agent] = score
        
        # Return agent with highest score, default to research
        best_agent = max(scores.items(), key=lambda x: x[1])
        return best_agent[0] if best_agent[1] > 0 else 'research-agent'
    
    def create_task_message(self, task_description: str, priority: str = "medium") -> Dict:
        """Create a structured task message."""
        primary_agent = self.delegate_task(task_description)
        
        message = {
            "from_agent": "coordinator",
            "to_agent": primary_agent,
            "message_type": "task_request",
            "priority": priority,
            "timestamp": datetime.now().isoformat(),
            "task": {
                "type": "implementation",
                "description": task_description,
                "requirements": [],
                "context": {},
                "deadline": None
            },
            "deliverables": [],
            "collaboration_needed": []
        }
        
        return message
    
    def suggest_collaborators(self, primary_agent: str, task_type: str) -> List[str]:
        """Suggest collaborating agents based on task type."""
        collaboration_map = {
            'research-agent': ['test-agent'],
            'infra-agent': ['devops-agent', 'test-agent'], 
            'test-agent': ['research-agent', 'infra-agent'],
            'devops-agent': ['infra-agent', 'test-agent']
        }
        
        return collaboration_map.get(primary_agent, [])

def main():
    """Example usage of agent coordination."""
    coordinator = AgentCoordinator(Path(__file__).parent.parent)
    
    # Example task delegation
    tasks = [
        "Implement progressive token sampling algorithm",
        "Deploy Ray cluster with GPU optimization", 
        "Create comprehensive test suite for SEDD implementation",
        "Set up MLflow monitoring for training experiments"
    ]
    
    for task in tasks:
        agent = coordinator.delegate_task(task)
        message = coordinator.create_task_message(task, "high")
        collaborators = coordinator.suggest_collaborators(agent, "implementation")
        
        print(f"Task: {task}")
        print(f"Primary Agent: {agent}")
        print(f"Suggested Collaborators: {collaborators}")
        print(f"Message: {json.dumps(message, indent=2)}")
        print("-" * 50)

if __name__ == "__main__":
    main()
EOF

# Make scripts executable
chmod +x "$AGENTS_DIR"/scripts/*.py
chmod +x "$AGENTS_DIR"/scripts/*.sh
chmod +x "$AGENTS_DIR"/*/tools/*.py
chmod +x "$AGENTS_DIR"/*/tools/*.sh

# Create agent workspace templates
echo "📝 Creating workspace templates..."

for agent in research infrastructure testing devops; do
    mkdir -p "$AGENTS_DIR/$agent/workspace"/{active_tasks,completed_tasks,documentation,resources}
    
    # Create agent-specific README
    cat > "$AGENTS_DIR/$agent/README.md" << EOF
# ${agent^} Agent Workspace

This workspace is dedicated to the **${agent} agent** in the MCP agent team.

## Directory Structure

- \`config/\` - Agent configuration files
- \`workspace/\` - Active working directory
  - \`active_tasks/\` - Current tasks and work-in-progress
  - \`completed_tasks/\` - Completed work and deliverables
  - \`documentation/\` - Agent-specific documentation
  - \`resources/\` - Reference materials and tools
- \`tools/\` - Agent-specific tools and utilities
- \`logs/\` - Agent activity logs

## Getting Started

1. Review the agent configuration in \`config/agent_config.yaml\`
2. Run the tool setup script in \`tools/\`
3. Check \`active_tasks/\` for current assignments
4. Use the coordination scripts in \`../scripts/\` for inter-agent communication

## Responsibilities

See the main agent team specification for detailed responsibilities and capabilities.
EOF
done

echo ""
echo "🎉 MCP Agent Team setup complete!"
echo ""
echo "Next steps:"
echo "1. Review agent configurations in each agent's config/ directory"
echo "2. Run tool setup scripts for each agent"
echo "3. Use scripts/coordinate_agents.py for task delegation"
echo "4. Start with simple tasks to validate the coordination system"
echo ""
echo "Agent directories created:"
echo "  - $AGENTS_DIR/research (Mathematical ML research)"
echo "  - $AGENTS_DIR/infrastructure (Distributed systems)"  
echo "  - $AGENTS_DIR/testing (Quality assurance)"
echo "  - $AGENTS_DIR/devops (Operations & monitoring)"
echo ""
echo "Shared resources:"
echo "  - $AGENTS_DIR/shared/protocols (Communication protocols)"
echo "  - $AGENTS_DIR/scripts (Coordination utilities)"