#!/usr/bin/env python3
"""
Hybrid MCP Service Implementation

Production-ready implementation of the hybrid service architecture with
Ollama and Claude Code integration, plus RL-based service selection.
"""

import asyncio
import json
import logging
import time
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
from dataclasses import dataclass
from pathlib import Path

import requests
import aiohttp


@dataclass
class TaskContext:
    """Structured task context for service selection."""
    task_type: str
    complexity: float  # 0.0-1.0
    urgency: float     # 0.0-1.0  
    context_size: int  # tokens
    agent_id: str
    accuracy_requirement: float  # 0.0-1.0
    cost_sensitivity: float     # 0.0-1.0


@dataclass
class ServiceMetrics:
    """Performance metrics for a service."""
    response_time: float
    confidence: float
    success: bool
    cost: float
    timestamp: datetime


class OllamaService:
    """Interface to Ollama local models."""
    
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url
        self.available_models = {}
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize available Ollama models."""
        try:
            response = requests.get(f"{self.base_url}/api/tags")
            if response.status_code == 200:
                models = response.json().get('models', [])
                for model in models:
                    name = model['name']
                    self.available_models[name] = {
                        'size': model.get('size', 0),
                        'modified_at': model.get('modified_at'),
                        'context_length': self._get_context_length(name)
                    }
            logging.info(f"Initialized Ollama with {len(self.available_models)} models")
        except Exception as e:
            logging.warning(f"Could not connect to Ollama: {e}")
    
    def _get_context_length(self, model_name: str) -> int:
        """Get context length for model."""
        context_lengths = {
            'llama3.1': 131072,
            'codellama': 16384,
            'mistral': 32768,
            'deepseek-coder': 16384
        }
        
        for key, length in context_lengths.items():
            if key in model_name.lower():
                return length
        return 4096  # Default
    
    async def generate(self, model: str, prompt: str, **kwargs) -> Dict[str, Any]:
        """Generate response using Ollama model."""
        start_time = time.time()
        
        payload = {
            'model': model,
            'prompt': prompt,
            'stream': False,
            **kwargs
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.base_url}/api/generate",
                    json=payload
                ) as response:
                    if response.status == 200:
                        result = await response.json()
                        
                        return {
                            'response': result.get('response', ''),
                            'success': True,
                            'response_time': time.time() - start_time,
                            'model_used': model,
                            'context_length': result.get('context', 0),
                            'service': 'ollama'
                        }
                    else:
                        error_text = await response.text()
                        raise Exception(f"Ollama API error: {error_text}")
        
        except Exception as e:
            return {
                'response': '',
                'success': False,
                'error': str(e),
                'response_time': time.time() - start_time,
                'service': 'ollama'
            }


class ClaudeCodeService:
    """Interface to Claude Code service."""
    
    def __init__(self):
        self.context_limit = 200000
        self.cost_per_token = 0.00001  # Approximate
    
    async def generate(self, prompt: str, **kwargs) -> Dict[str, Any]:
        """Generate response using Claude Code."""
        start_time = time.time()
        
        # For this implementation, we simulate Claude Code response
        # In actual implementation, this would interface with Claude Code API
        
        try:
            # Simulate Claude Code processing time based on complexity
            complexity = kwargs.get('complexity', 0.5)
            base_time = 3.0 + (complexity * 5.0)  # 3-8 seconds based on complexity
            
            await asyncio.sleep(min(base_time / 10, 1.0))  # Scaled for demo
            
            # Simulate high-quality response for complex tasks
            confidence = 0.9 + (complexity * 0.05)  # Higher confidence for complex tasks
            
            return {
                'response': f"[Claude Code Response] High-quality analysis for: {prompt[:100]}...",
                'success': True,
                'response_time': time.time() - start_time,
                'model_used': 'claude-3.5-sonnet',
                'confidence': min(confidence, 0.98),
                'cost': len(prompt) * self.cost_per_token,
                'service': 'claude_code'
            }
            
        except Exception as e:
            return {
                'response': '',
                'success': False,
                'error': str(e),
                'response_time': time.time() - start_time,
                'service': 'claude_code'
            }


class ReinforcementLearningSelector:
    """RL-based service selection with Q-learning."""
    
    def __init__(self):
        self.q_table = {}  # State-action Q values
        self.learning_rate = 0.1
        self.discount_factor = 0.95
        self.exploration_rate = 0.1
        self.performance_history = []
        
        # Service profiles (learned and updated over time)
        self.service_profiles = {
            'ollama_llama3.1': {
                'base_speed': 0.9,
                'base_confidence': 0.7,
                'context_limit': 131072,
                'cost_factor': 0.0,
                'specialties': ['general', 'quick_tasks']
            },
            'ollama_codellama': {
                'base_speed': 0.8,
                'base_confidence': 0.8, 
                'context_limit': 16384,
                'cost_factor': 0.0,
                'specialties': ['code_generation', 'debugging']
            },
            'ollama_mistral': {
                'base_speed': 0.85,
                'base_confidence': 0.75,
                'context_limit': 32768,
                'cost_factor': 0.0,
                'specialties': ['reasoning', 'analysis']
            },
            'claude_code': {
                'base_speed': 0.4,
                'base_confidence': 0.95,
                'context_limit': 200000,
                'cost_factor': 1.0,
                'specialties': ['complex_reasoning', 'research', 'architecture']
            }
        }
    
    def _get_state_key(self, context: TaskContext) -> str:
        """Convert task context to state key for Q-table."""
        # Discretize continuous values for state representation
        complexity_bin = int(context.complexity * 5)  # 0-4
        urgency_bin = int(context.urgency * 3)        # 0-2
        size_bin = min(int(context.context_size / 10000), 3)  # 0-3
        
        return f"{context.task_type}_{complexity_bin}_{urgency_bin}_{size_bin}_{context.agent_id}"
    
    def select_service(self, context: TaskContext) -> str:
        """Select optimal service using epsilon-greedy Q-learning."""
        state_key = self._get_state_key(context)
        
        # Initialize Q-values for new states
        if state_key not in self.q_table:
            self.q_table[state_key] = {service: 0.0 for service in self.service_profiles.keys()}
        
        # Epsilon-greedy selection
        if np.random.random() < self.exploration_rate:
            # Explore: random selection (with constraints)
            valid_services = self._get_valid_services(context)
            selected_service = np.random.choice(valid_services)
        else:
            # Exploit: select best Q-value (with constraints)
            valid_services = self._get_valid_services(context)
            q_values = {s: self.q_table[state_key][s] for s in valid_services}
            selected_service = max(q_values, key=q_values.get)
        
        return selected_service
    
    def _get_valid_services(self, context: TaskContext) -> List[str]:
        """Get services that can handle the task constraints."""
        valid_services = []
        
        for service, profile in self.service_profiles.items():
            # Check context size constraint
            if context.context_size <= profile['context_limit']:
                # Check cost constraint
                if context.cost_sensitivity < 0.5 or profile['cost_factor'] == 0.0:
                    valid_services.append(service)
        
        return valid_services if valid_services else list(self.service_profiles.keys())
    
    def update_q_value(self, context: TaskContext, service: str, reward: float):
        """Update Q-value based on task outcome."""
        state_key = self._get_state_key(context)
        
        if state_key not in self.q_table:
            self.q_table[state_key] = {s: 0.0 for s in self.service_profiles.keys()}
        
        # Q-learning update rule: Q(s,a) = Q(s,a) + α[r + γ*max(Q(s',a')) - Q(s,a)]
        current_q = self.q_table[state_key][service]
        
        # For simplicity, we don't predict future states - use immediate reward
        new_q = current_q + self.learning_rate * (reward - current_q)
        self.q_table[state_key][service] = new_q
        
        # Decay exploration rate over time
        self.exploration_rate = max(0.01, self.exploration_rate * 0.995)
    
    def calculate_reward(self, metrics: ServiceMetrics, context: TaskContext) -> float:
        """Calculate reward for RL learning."""
        # Multi-objective reward function
        success_reward = 1.0 if metrics.success else -0.5
        
        # Speed reward (normalized response time)
        speed_target = 2.0 if context.urgency > 0.7 else 5.0
        speed_reward = max(0, 1.0 - (metrics.response_time / speed_target))
        
        # Confidence reward
        confidence_reward = metrics.confidence - 0.5  # -0.5 to 0.5 range
        
        # Cost penalty (if cost sensitive)
        cost_penalty = -metrics.cost * context.cost_sensitivity
        
        # Weighted combination
        total_reward = (
            success_reward * 0.4 +
            speed_reward * 0.3 +
            confidence_reward * 0.2 +
            cost_penalty * 0.1
        )
        
        return total_reward


class HybridMCPAgent:
    """Hybrid MCP agent that can use multiple services optimally."""
    
    def __init__(self, agent_id: str, specialization: str):
        self.agent_id = agent_id
        self.specialization = specialization
        self.ollama = OllamaService()
        self.claude = ClaudeCodeService()
        self.selector = ReinforcementLearningSelector()
        self.task_history = []
    
    async def execute_task(self, 
                          task_description: str, 
                          context: TaskContext,
                          **kwargs) -> Dict[str, Any]:
        """Execute task using optimal service selection."""
        
        # Select optimal service
        selected_service = self.selector.select_service(context)
        
        logging.info(f"Agent {self.agent_id} selected {selected_service} for task: {task_description[:50]}...")
        
        # Execute task on selected service
        start_time = time.time()
        
        if 'ollama' in selected_service:
            model_name = selected_service.replace('ollama_', '')
            result = await self.ollama.generate(model_name, task_description, **kwargs)
        else:
            result = await self.claude.generate(task_description, complexity=context.complexity, **kwargs)
        
        # Calculate metrics
        metrics = ServiceMetrics(
            response_time=result.get('response_time', time.time() - start_time),
            confidence=result.get('confidence', 0.7),
            success=result.get('success', False),
            cost=result.get('cost', 0.0),
            timestamp=datetime.now()
        )
        
        # Update RL model
        reward = self.selector.calculate_reward(metrics, context)
        self.selector.update_q_value(context, selected_service, reward)
        
        # Store task history
        task_record = {
            'task_description': task_description,
            'context': context,
            'selected_service': selected_service,
            'metrics': metrics,
            'reward': reward,
            'result': result
        }
        self.task_history.append(task_record)
        
        return {
            'result': result,
            'service_used': selected_service,
            'metrics': metrics,
            'reward': reward
        }
    
    def get_performance_report(self) -> Dict[str, Any]:
        """Generate performance report for this agent."""
        if not self.task_history:
            return {'error': 'No task history available'}
        
        # Service usage statistics
        service_usage = {}
        total_cost = 0
        total_time = 0
        success_count = 0
        
        for record in self.task_history:
            service = record['selected_service']
            service_usage[service] = service_usage.get(service, 0) + 1
            total_cost += record['metrics'].cost
            total_time += record['metrics'].response_time
            if record['metrics'].success:
                success_count += 1
        
        # Calculate averages
        num_tasks = len(self.task_history)
        avg_response_time = total_time / num_tasks
        success_rate = success_count / num_tasks
        
        # Recent performance trend
        recent_tasks = self.task_history[-10:] if len(self.task_history) >= 10 else self.task_history
        recent_success_rate = sum(1 for r in recent_tasks if r['metrics'].success) / len(recent_tasks)
        
        return {
            'agent_id': self.agent_id,
            'specialization': self.specialization,
            'total_tasks': num_tasks,
            'success_rate': success_rate,
            'recent_success_rate': recent_success_rate,
            'avg_response_time': avg_response_time,
            'total_cost': total_cost,
            'service_usage': service_usage,
            'exploration_rate': self.selector.exploration_rate,
            'q_table_size': len(self.selector.q_table)
        }


async def main():
    """Example usage of the hybrid MCP system."""
    
    # Create agents
    research_agent = HybridMCPAgent('research-agent', 'mathematical_ml_research')
    
    # Example tasks
    tasks = [
        {
            'description': 'Implement discrete Tweedie sampling with numerical stability optimizations',
            'context': TaskContext(
                task_type='algorithm_implementation',
                complexity=0.9,
                urgency=0.3,
                context_size=15000,
                agent_id='research-agent',
                accuracy_requirement=0.95,
                cost_sensitivity=0.4
            )
        },
        {
            'description': 'Generate quick unit test for matrix multiplication function',
            'context': TaskContext(
                task_type='code_generation',
                complexity=0.3,
                urgency=0.8,
                context_size=2000,
                agent_id='research-agent',
                accuracy_requirement=0.7,
                cost_sensitivity=0.8
            )
        }
    ]
    
    print("🤖 Running Hybrid MCP Agent System")
    print("=" * 50)
    
    # Execute tasks
    for i, task in enumerate(tasks, 1):
        print(f"\nTask {i}: {task['description'][:50]}...")
        
        result = await research_agent.execute_task(
            task['description'],
            task['context']
        )
        
        print(f"Service: {result['service_used']}")
        print(f"Success: {result['metrics'].success}")
        print(f"Time: {result['metrics'].response_time:.2f}s")
        print(f"Confidence: {result['metrics'].confidence:.2f}")
        print(f"Reward: {result['reward']:.3f}")
    
    # Show performance report
    print(f"\n📊 Performance Report")
    print("=" * 30)
    report = research_agent.get_performance_report()
    
    for key, value in report.items():
        if key == 'service_usage':
            print(f"{key}:")
            for service, count in value.items():
                print(f"  {service}: {count}")
        else:
            print(f"{key}: {value}")


if __name__ == "__main__":
    asyncio.run(main())