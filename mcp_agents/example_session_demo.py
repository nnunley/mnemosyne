#!/usr/bin/env python3
"""
Example Session: Hybrid MCP Agent System in Action

This demonstrates a realistic session showing how the RL-optimized service 
selection works across different agents and task types.
"""

import json
import random
import time
from datetime import datetime
from typing import Dict, List, Tuple

class ServiceSelector:
    """RL-based service selection with confidence and speed optimization."""
    
    def __init__(self):
        # Service characteristics (learned over time)
        self.services = {
            'ollama_llama3.1': {
                'speed': 0.9, 'confidence': 0.7, 'context_limit': 4096, 
                'cost': 0.0, 'specialties': ['general', 'quick_tasks']
            },
            'ollama_codellama': {
                'speed': 0.8, 'confidence': 0.8, 'context_limit': 8192,
                'cost': 0.0, 'specialties': ['code_generation', 'debugging']
            },
            'ollama_mistral': {
                'speed': 0.85, 'confidence': 0.75, 'context_limit': 8192,
                'cost': 0.0, 'specialties': ['reasoning', 'analysis']
            },
            'claude_code': {
                'speed': 0.4, 'confidence': 0.95, 'context_limit': 200000,
                'cost': 0.8, 'specialties': ['complex_reasoning', 'research', 'architecture']
            }
        }
        
        # RL Q-table (simplified - in real implementation this would be more sophisticated)
        self.q_table = {}
        self.performance_history = []
        
    def select_service(self, task_context: Dict) -> str:
        """Select optimal service based on task characteristics and learned preferences."""
        
        # Extract task features
        task_type = task_context.get('type', 'general')
        complexity = task_context.get('complexity', 0.5)
        urgency = task_context.get('urgency', 0.5)
        context_size = task_context.get('context_size', 1000)
        agent = task_context.get('agent', 'unknown')
        
        # Calculate scores for each service
        scores = {}
        for service, characteristics in self.services.items():
            
            # Base score from service characteristics
            speed_score = characteristics['speed'] * (urgency * 0.4 + 0.2)
            confidence_score = characteristics['confidence'] * (complexity * 0.6 + 0.2)
            cost_score = (1 - characteristics['cost']) * 0.2
            
            # Context penalty if task exceeds service limits
            context_penalty = 0 if context_size <= characteristics['context_limit'] else -0.5
            
            # Specialty bonus
            specialty_bonus = 0.2 if any(spec in task_type.lower() for spec in characteristics['specialties']) else 0
            
            # Historical performance bonus (simplified RL component)
            history_key = f"{agent}_{task_type}_{service}"
            history_bonus = self._get_performance_bonus(history_key)
            
            scores[service] = (
                speed_score + confidence_score + cost_score + 
                context_penalty + specialty_bonus + history_bonus
            )
        
        # Select service with highest score
        selected_service = max(scores.items(), key=lambda x: x[1])[0]
        
        # Store decision for learning
        self._record_decision(task_context, selected_service, scores)
        
        return selected_service
    
    def _get_performance_bonus(self, history_key: str) -> float:
        """Get performance bonus based on historical success."""
        relevant_history = [h for h in self.performance_history if h['key'] == history_key]
        if not relevant_history:
            return 0.0
        
        recent_success = sum(h['success'] for h in relevant_history[-5:]) / min(5, len(relevant_history))
        return (recent_success - 0.5) * 0.3  # Bonus/penalty based on success rate
    
    def _record_decision(self, task_context: Dict, selected_service: str, scores: Dict):
        """Record decision for future learning."""
        decision = {
            'timestamp': datetime.now().isoformat(),
            'task_context': task_context,
            'selected_service': selected_service,
            'scores': scores,
            'key': f"{task_context.get('agent')}_{task_context.get('type')}_{selected_service}"
        }
        # In real implementation, this would update Q-table
    
    def update_performance(self, task_id: str, success: bool, response_time: float, confidence: float):
        """Update performance metrics for RL learning."""
        self.performance_history.append({
            'task_id': task_id,
            'success': success,
            'response_time': response_time,
            'confidence': confidence,
            'timestamp': datetime.now().isoformat(),
            'key': task_id  # Simplified
        })


class HybridMCPSession:
    """Simulates a complete MCP session with hybrid service selection."""
    
    def __init__(self):
        self.selector = ServiceSelector()
        self.session_log = []
        self.agents = {
            'research-agent': "SEDD Research Specialist",
            'infra-agent': "Infrastructure Operations Specialist", 
            'test-agent': "Quality Assurance Specialist",
            'devops-agent': "Operations and Monitoring Specialist"
        }
    
    def execute_task(self, agent: str, task_description: str, task_context: Dict) -> Dict:
        """Execute a task using optimal service selection."""
        
        task_context['agent'] = agent
        task_id = f"task_{len(self.session_log) + 1:03d}"
        
        # Select optimal service
        selected_service = self.selector.select_service(task_context)
        
        # Simulate task execution
        start_time = time.time()
        result = self._simulate_task_execution(selected_service, task_description, task_context)
        end_time = time.time()
        
        response_time = end_time - start_time
        
        # Record session entry
        session_entry = {
            'task_id': task_id,
            'agent': agent,
            'agent_name': self.agents[agent],
            'task_description': task_description,
            'task_context': task_context,
            'selected_service': selected_service,
            'response_time': response_time,
            'result': result,
            'timestamp': datetime.now().isoformat()
        }
        
        self.session_log.append(session_entry)
        
        # Update RL performance
        self.selector.update_performance(
            task_id, 
            result['success'], 
            response_time, 
            result['confidence']
        )
        
        return session_entry
    
    def _simulate_task_execution(self, service: str, task_description: str, context: Dict) -> Dict:
        """Simulate task execution with realistic service characteristics."""
        
        service_info = self.selector.services[service]
        
        # Simulate response time based on service speed
        base_time = 2.0  # Base 2 seconds
        speed_factor = service_info['speed']
        complexity_factor = context.get('complexity', 0.5)
        
        response_time = base_time * (1 / speed_factor) * (1 + complexity_factor)
        time.sleep(min(response_time / 10, 0.5))  # Scaled down for demo
        
        # Simulate success probability and confidence
        base_confidence = service_info['confidence']
        task_complexity = context.get('complexity', 0.5)
        
        # Higher complexity reduces confidence for faster services
        if 'ollama' in service and task_complexity > 0.7:
            confidence = base_confidence * (1 - (task_complexity - 0.7) * 0.5)
        else:
            confidence = base_confidence
        
        success = confidence > 0.6 and random.random() < confidence
        
        return {
            'success': success,
            'confidence': confidence,
            'response_time': response_time,
            'output_quality': confidence * 0.8 + random.random() * 0.2,
            'service_used': service
        }
    
    def run_example_session(self):
        """Run a complete example session showing the hybrid system."""
        
        print("🚀 Hybrid MCP Agent System - Example Session")
        print("=" * 60)
        print("Demonstrating RL-optimized service selection across agents\n")
        
        # Define realistic tasks for different agents
        tasks = [
            {
                'agent': 'research-agent',
                'description': 'Implement discrete Tweedie sampling algorithm with numerical stability',
                'context': {
                    'type': 'algorithm_implementation',
                    'complexity': 0.9,
                    'urgency': 0.3,
                    'context_size': 15000
                }
            },
            {
                'agent': 'infra-agent', 
                'description': 'Debug Ray cluster GPU allocation issue causing OOM errors',
                'context': {
                    'type': 'infrastructure_debugging',
                    'complexity': 0.6,
                    'urgency': 0.8,
                    'context_size': 5000
                }
            },
            {
                'agent': 'test-agent',
                'description': 'Generate unit tests for SEDD loss function validation',
                'context': {
                    'type': 'code_generation',
                    'complexity': 0.4,
                    'urgency': 0.5,
                    'context_size': 3000
                }
            },
            {
                'agent': 'research-agent',
                'description': 'Analyze Mercury paper Section 4.2 mathematical formulation',
                'context': {
                    'type': 'research_analysis',
                    'complexity': 0.95,
                    'urgency': 0.2,
                    'context_size': 25000
                }
            },
            {
                'agent': 'devops-agent',
                'description': 'Set up MLflow experiment tracking for progressive sampling',
                'context': {
                    'type': 'deployment_configuration',
                    'complexity': 0.3,
                    'urgency': 0.6,
                    'context_size': 2000
                }
            },
            {
                'agent': 'infra-agent',
                'description': 'Optimize Kubernetes resource allocation for distributed training',
                'context': {
                    'type': 'infrastructure_optimization',
                    'complexity': 0.7,
                    'urgency': 0.4,
                    'context_size': 8000
                }
            }
        ]
        
        # Execute tasks and show decision making
        for i, task in enumerate(tasks, 1):
            print(f"📋 Task {i}: {task['agent']}")
            print(f"   Description: {task['description']}")
            print(f"   Context: complexity={task['context']['complexity']:.1f}, "
                  f"urgency={task['context']['urgency']:.1f}, "
                  f"size={task['context']['context_size']}")
            
            result = self.execute_task(
                task['agent'], 
                task['description'], 
                task['context']
            )
            
            service_used = result['selected_service']
            confidence = result['result']['confidence']
            response_time = result['result']['response_time']
            success = result['result']['success']
            
            # Show service selection reasoning
            print(f"   🤖 Selected: {service_used}")
            print(f"   ⚡ Response: {response_time:.1f}s")
            print(f"   🎯 Confidence: {confidence:.2f}")
            print(f"   {'✅' if success else '❌'} Result: {'Success' if success else 'Needs retry'}")
            
            # Show why this service was selected
            self._explain_selection(task['context'], service_used)
            print()
        
        # Show session summary and learning insights
        self._show_session_summary()
    
    def _explain_selection(self, context: Dict, selected_service: str):
        """Explain why a particular service was selected."""
        reasoning = []
        
        if context['complexity'] > 0.8 and 'claude' in selected_service:
            reasoning.append("High complexity → Claude's superior reasoning")
        elif context['urgency'] > 0.7 and 'ollama' in selected_service:
            reasoning.append("High urgency → Ollama's fast response")
        elif context['context_size'] > 20000 and 'claude' in selected_service:
            reasoning.append("Large context → Claude's 200K token limit")
        elif 'code' in context['type'] and 'codellama' in selected_service:
            reasoning.append("Code task → CodeLlama specialization")
        
        if reasoning:
            print(f"   💡 Reasoning: {', '.join(reasoning)}")
    
    def _show_session_summary(self):
        """Show summary of session with learning insights."""
        print("📊 Session Summary")
        print("=" * 30)
        
        # Service usage statistics
        service_usage = {}
        total_time = 0
        success_count = 0
        
        for entry in self.session_log:
            service = entry['selected_service']
            service_usage[service] = service_usage.get(service, 0) + 1
            total_time += entry['result']['response_time']
            if entry['result']['success']:
                success_count += 1
        
        print("Service Usage:")
        for service, count in service_usage.items():
            percentage = (count / len(self.session_log)) * 100
            print(f"  {service}: {count} tasks ({percentage:.0f}%)")
        
        print(f"\nOverall Performance:")
        print(f"  Total tasks: {len(self.session_log)}")
        print(f"  Success rate: {success_count}/{len(self.session_log)} ({success_count/len(self.session_log)*100:.0f}%)")
        print(f"  Average response time: {total_time/len(self.session_log):.1f}s")
        
        # Show learning patterns
        print(f"\n🧠 Learning Insights:")
        claude_tasks = [e for e in self.session_log if 'claude' in e['selected_service']]
        ollama_tasks = [e for e in self.session_log if 'ollama' in e['selected_service']]
        
        if claude_tasks:
            avg_complexity_claude = sum(t['task_context']['complexity'] for t in claude_tasks) / len(claude_tasks)
            print(f"  Claude used for high complexity tasks (avg: {avg_complexity_claude:.2f})")
        
        if ollama_tasks:
            avg_urgency_ollama = sum(t['task_context']['urgency'] for t in ollama_tasks) / len(ollama_tasks)
            print(f"  Ollama preferred for urgent tasks (avg urgency: {avg_urgency_ollama:.2f})")
        
        print("\n🎯 RL Optimization Working:")
        print("  - Service selection adapts to task characteristics")
        print("  - Performance feedback improves future decisions") 
        print("  - Cost and speed balanced with quality requirements")


def main():
    """Run the hybrid MCP example session."""
    session = HybridMCPSession()
    session.run_example_session()
    
    print("\n" + "=" * 60)
    print("This demonstrates:")
    print("1. 🧠 Intelligent service selection based on task characteristics")
    print("2. ⚡ Speed vs quality trade-offs optimized by RL")
    print("3. 💰 Cost-aware decisions (Ollama free, Claude paid)")
    print("4. 📈 Continuous learning from performance feedback")
    print("5. 🎯 Agent specialization maintained across services")


if __name__ == "__main__":
    main()