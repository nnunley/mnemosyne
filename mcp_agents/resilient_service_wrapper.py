#!/usr/bin/env python3
"""
Resilient Service Wrapper with React Loop

This implements a robust react loop similar to Claude Code's behavior that automatically
retries failed operations with fallback services and intelligent error recovery.
"""

import asyncio
import logging
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Callable, Union
from dataclasses import dataclass, field
from enum import Enum
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ServiceHealth(Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"


@dataclass
class ServiceAttempt:
    """Record of a service attempt."""
    service_name: str
    start_time: datetime
    end_time: Optional[datetime] = None
    success: bool = False
    error: Optional[str] = None
    response_time: float = 0.0
    retry_count: int = 0


@dataclass
class ReactLoopConfig:
    """Configuration for the reactive service loop."""
    max_retries_per_service: int = 3
    total_timeout: float = 120.0  # Total timeout for all attempts
    base_retry_delay: float = 1.0  # Base delay between retries
    exponential_backoff: bool = True
    circuit_breaker_threshold: int = 5  # Failures before marking unhealthy
    circuit_breaker_timeout: float = 60.0  # Time before retry unhealthy service
    health_check_interval: float = 30.0
    fallback_chain: List[str] = field(default_factory=lambda: [
        'claude_code', 'ollama_llama3.1', 'ollama_codellama', 'ollama_mistral'
    ])


class ResilientServiceWrapper:
    """
    Resilient wrapper that provides Claude Code-style react loop behavior
    with automatic fallback and intelligent retry strategies.
    """
    
    def __init__(self, config: ReactLoopConfig = None):
        self.config = config or ReactLoopConfig()
        self.service_health = {service: ServiceHealth.UNKNOWN for service in self.config.fallback_chain}
        self.failure_counts = {service: 0 for service in self.config.fallback_chain}
        self.last_health_check = {service: datetime.min for service in self.config.fallback_chain}
        self.circuit_breaker_trips = {service: None for service in self.config.fallback_chain}
        self.attempt_history: List[ServiceAttempt] = []
        
        # Enhanced mode flag
        self.enhanced_mode = True
        
        # Import service implementations
        self._initialize_services()
    
    def _initialize_services(self):
        """Initialize service implementations."""
        try:
            if self.enhanced_mode:
                from enhanced_agent_tools import EnhancedOllamaService
                from hybrid_service_implementation import ClaudeCodeService
                self.ollama = EnhancedOllamaService()
                self.claude = ClaudeCodeService()
            else:
                from hybrid_service_implementation import OllamaService, ClaudeCodeService
                self.ollama = OllamaService()
                self.claude = ClaudeCodeService()
        except ImportError:
            logger.warning("Could not import service implementations - using mocks")
            self.ollama = None
            self.claude = None
    
    async def execute_with_fallback(self, 
                                   task_description: str,
                                   task_context: Dict[str, Any] = None,
                                   preferred_service: str = None,
                                   **kwargs) -> Dict[str, Any]:
        """
        Execute a task with automatic fallback and retry logic.
        
        This is the main entry point that provides Claude Code-style resilience.
        """
        task_context = task_context or {}
        start_time = datetime.now()
        
        # Determine service order
        service_order = self._determine_service_order(task_context, preferred_service)
        
        logger.info(f"🔄 Starting resilient execution: {task_description[:50]}...")
        logger.info(f"📋 Service order: {' → '.join(service_order)}")
        
        last_error = None
        
        for service_name in service_order:
            if self._should_skip_service(service_name):
                logger.info(f"⏭️  Skipping {service_name} (circuit breaker open)")
                continue
            
            # Check total timeout
            if (datetime.now() - start_time).total_seconds() > self.config.total_timeout:
                logger.error(f"⏰ Total timeout exceeded ({self.config.total_timeout}s)")
                break
            
            try:
                result = await self._execute_with_retries(
                    service_name, task_description, task_context, **kwargs
                )
                
                if result.get('success', False):
                    logger.info(f"✅ Success with {service_name}")
                    self._record_success(service_name)
                    
                    # Add metadata about the execution path
                    result['execution_metadata'] = {
                        'service_used': service_name,
                        'total_execution_time': (datetime.now() - start_time).total_seconds(),
                        'services_attempted': [a.service_name for a in self.attempt_history if a.start_time >= start_time],
                        'fallback_used': service_name != service_order[0],
                        'retry_count': sum(1 for a in self.attempt_history if a.service_name == service_name and a.start_time >= start_time)
                    }
                    
                    return result
                else:
                    last_error = result.get('error', 'Unknown error')
                    logger.warning(f"⚠️  {service_name} failed: {last_error}")
                    self._record_failure(service_name, last_error)
            
            except Exception as e:
                last_error = str(e)
                logger.error(f"❌ {service_name} exception: {last_error}")
                self._record_failure(service_name, last_error)
        
        # All services failed
        logger.error(f"💥 All services failed. Last error: {last_error}")
        return {
            'success': False,
            'error': f"All services failed. Last error: {last_error}",
            'response': '',
            'execution_metadata': {
                'services_attempted': [a.service_name for a in self.attempt_history if a.start_time >= start_time],
                'total_execution_time': (datetime.now() - start_time).total_seconds(),
                'all_services_failed': True
            }
        }
    
    def _determine_service_order(self, 
                                task_context: Dict[str, Any], 
                                preferred_service: str = None) -> List[str]:
        """Determine optimal service order based on context and health."""
        
        # Start with preferred service if specified and healthy
        if preferred_service and self._is_service_available(preferred_service):
            service_order = [preferred_service]
            remaining = [s for s in self.config.fallback_chain if s != preferred_service]
        else:
            service_order = []
            remaining = self.config.fallback_chain.copy()
        
        # Sort remaining services by health and suitability
        def service_score(service: str) -> float:
            health_score = {
                ServiceHealth.HEALTHY: 1.0,
                ServiceHealth.DEGRADED: 0.5,
                ServiceHealth.UNKNOWN: 0.3,
                ServiceHealth.UNHEALTHY: 0.0
            }[self.service_health[service]]
            
            # Preference based on task characteristics
            suitability_score = self._calculate_suitability(service, task_context)
            
            # Recent failure penalty
            failure_penalty = min(self.failure_counts[service] * 0.1, 0.5)
            
            return health_score + suitability_score - failure_penalty
        
        remaining.sort(key=service_score, reverse=True)
        service_order.extend(remaining)
        
        return service_order
    
    def _calculate_suitability(self, service: str, task_context: Dict[str, Any]) -> float:
        """Calculate how suitable a service is for the given task."""
        complexity = task_context.get('complexity', 0.5)
        urgency = task_context.get('urgency', 0.5)
        context_size = task_context.get('context_size', 1000)
        
        # Service characteristics (from hybrid implementation)
        service_profiles = {
            'claude_code': {
                'complexity_preference': 0.9,  # Prefers complex tasks
                'speed': 0.4,
                'context_limit': 200000
            },
            'ollama_llama3.1': {
                'complexity_preference': 0.3,  # Prefers simple tasks
                'speed': 0.9,
                'context_limit': 4096
            },
            'ollama_codellama': {
                'complexity_preference': 0.6,  # Good for medium complexity
                'speed': 0.8,
                'context_limit': 8192
            },
            'ollama_mistral': {
                'complexity_preference': 0.5,
                'speed': 0.85,
                'context_limit': 8192
            }
        }
        
        profile = service_profiles.get(service, {})
        
        # Complexity match
        complexity_match = 1.0 - abs(complexity - profile.get('complexity_preference', 0.5))
        
        # Speed preference for urgent tasks
        speed_bonus = profile.get('speed', 0.5) * urgency * 0.3
        
        # Context size penalty if task exceeds limit
        context_penalty = 0.0
        if context_size > profile.get('context_limit', 4096):
            context_penalty = -0.5
        
        return complexity_match + speed_bonus + context_penalty
    
    async def _execute_with_retries(self, 
                                   service_name: str,
                                   task_description: str,
                                   task_context: Dict[str, Any],
                                   **kwargs) -> Dict[str, Any]:
        """Execute on a specific service with retry logic."""
        
        for retry in range(self.config.max_retries_per_service):
            attempt = ServiceAttempt(
                service_name=service_name,
                start_time=datetime.now(),
                retry_count=retry
            )
            self.attempt_history.append(attempt)
            
            try:
                # Add retry delay for subsequent attempts
                if retry > 0:
                    delay = self._calculate_retry_delay(retry)
                    logger.info(f"⏱️  Retry {retry} for {service_name} in {delay:.1f}s")
                    await asyncio.sleep(delay)
                
                # Execute the service call
                result = await self._call_service(service_name, task_description, task_context, **kwargs)
                
                attempt.end_time = datetime.now()
                attempt.response_time = (attempt.end_time - attempt.start_time).total_seconds()
                attempt.success = result.get('success', False)
                
                if attempt.success:
                    return result
                else:
                    attempt.error = result.get('error', 'Unknown error')
                    logger.warning(f"🔄 {service_name} attempt {retry + 1} failed: {attempt.error}")
            
            except Exception as e:
                attempt.end_time = datetime.now()
                attempt.response_time = (attempt.end_time - attempt.start_time).total_seconds()
                attempt.error = str(e)
                logger.error(f"🔄 {service_name} attempt {retry + 1} exception: {attempt.error}")
        
        # All retries failed
        return {
            'success': False,
            'error': f'All {self.config.max_retries_per_service} retries failed for {service_name}',
            'response': ''
        }
    
    async def _call_service(self, 
                           service_name: str,
                           task_description: str,
                           task_context: Dict[str, Any],
                           **kwargs) -> Dict[str, Any]:
        """Call the actual service implementation."""
        
        if service_name == 'claude_code':
            if self.claude:
                return await self.claude.generate(task_description, **task_context, **kwargs)
            else:
                # Mock Claude Code response
                await asyncio.sleep(2.0)  # Simulate processing time
                return {
                    'success': True,
                    'response': f"[Mock Claude Code] High-quality response for: {task_description[:50]}...",
                    'confidence': 0.95,
                    'service': 'claude_code'
                }
        
        elif service_name.startswith('ollama_'):
            model_name = service_name.replace('ollama_', '')
            if self.ollama:
                if hasattr(self.ollama, 'generate_with_tools'):
                    # Use enhanced version with tool access
                    return await self.ollama.generate_with_tools(model_name, task_description, **kwargs)
                else:
                    # Use basic version
                    return await self.ollama.generate(model_name, task_description, **kwargs)
            else:
                # Mock Ollama response
                await asyncio.sleep(1.0)  # Simulate fast local processing
                return {
                    'success': True,
                    'response': f"[Mock Ollama {model_name}] Fast response for: {task_description[:50]}...",
                    'confidence': 0.8,
                    'service': service_name
                }
        
        else:
            raise ValueError(f"Unknown service: {service_name}")
    
    def _calculate_retry_delay(self, retry_count: int) -> float:
        """Calculate delay before retry."""
        if self.config.exponential_backoff:
            return self.config.base_retry_delay * (2 ** retry_count)
        else:
            return self.config.base_retry_delay
    
    def _should_skip_service(self, service_name: str) -> bool:
        """Check if service should be skipped due to circuit breaker."""
        trip_time = self.circuit_breaker_trips.get(service_name)
        if trip_time is None:
            return False
        
        # Reset circuit breaker after timeout
        if datetime.now() - trip_time > timedelta(seconds=self.config.circuit_breaker_timeout):
            self.circuit_breaker_trips[service_name] = None
            self.failure_counts[service_name] = 0
            self.service_health[service_name] = ServiceHealth.UNKNOWN
            return False
        
        return True
    
    def _is_service_available(self, service_name: str) -> bool:
        """Check if service is currently available."""
        return (
            self.service_health[service_name] != ServiceHealth.UNHEALTHY and
            not self._should_skip_service(service_name)
        )
    
    def _record_success(self, service_name: str):
        """Record successful service call."""
        self.failure_counts[service_name] = 0
        self.service_health[service_name] = ServiceHealth.HEALTHY
        self.circuit_breaker_trips[service_name] = None
    
    def _record_failure(self, service_name: str, error: str):
        """Record failed service call."""
        self.failure_counts[service_name] += 1
        
        if self.failure_counts[service_name] >= self.config.circuit_breaker_threshold:
            self.service_health[service_name] = ServiceHealth.UNHEALTHY
            self.circuit_breaker_trips[service_name] = datetime.now()
            logger.warning(f"🚨 Circuit breaker triggered for {service_name}")
        else:
            self.service_health[service_name] = ServiceHealth.DEGRADED
    
    def get_health_report(self) -> Dict[str, Any]:
        """Get current health status of all services."""
        return {
            'timestamp': datetime.now().isoformat(),
            'services': {
                service: {
                    'health': health.value,
                    'failure_count': self.failure_counts[service],
                    'circuit_breaker_tripped': self.circuit_breaker_trips[service] is not None,
                    'available': self._is_service_available(service)
                }
                for service, health in self.service_health.items()
            },
            'recent_attempts': len([a for a in self.attempt_history 
                                  if a.start_time > datetime.now() - timedelta(minutes=5)]),
            'success_rate': self._calculate_recent_success_rate()
        }
    
    def _calculate_recent_success_rate(self) -> float:
        """Calculate success rate for recent attempts."""
        recent_attempts = [
            a for a in self.attempt_history 
            if a.start_time > datetime.now() - timedelta(minutes=5)
        ]
        if not recent_attempts:
            return 1.0
        
        successful = sum(1 for a in recent_attempts if a.success)
        return successful / len(recent_attempts)


async def demo_resilient_wrapper():
    """Demonstrate the resilient service wrapper."""
    print("🛡️  Resilient Service Wrapper Demo")
    print("=" * 50)
    
    # Configure for fast demo
    config = ReactLoopConfig(
        max_retries_per_service=2,
        total_timeout=30.0,
        circuit_breaker_threshold=2,
        circuit_breaker_timeout=10.0
    )
    
    wrapper = ResilientServiceWrapper(config)
    
    # Test tasks with different characteristics
    tasks = [
        {
            'description': 'Implement complex mathematical algorithm for SEDD',
            'context': {'complexity': 0.9, 'urgency': 0.3, 'context_size': 15000},
            'preferred': 'claude_code'
        },
        {
            'description': 'Generate quick unit test for validation',
            'context': {'complexity': 0.3, 'urgency': 0.8, 'context_size': 2000},
            'preferred': 'ollama_codellama'
        },
        {
            'description': 'Debug infrastructure issue with detailed analysis',
            'context': {'complexity': 0.7, 'urgency': 0.6, 'context_size': 8000},
            'preferred': 'claude_code'
        }
    ]
    
    for i, task in enumerate(tasks, 1):
        print(f"\n🎯 Task {i}: {task['description'][:50]}...")
        print(f"   Preferred: {task['preferred']}")
        
        result = await wrapper.execute_with_fallback(
            task['description'],
            task['context'],
            task['preferred']
        )
        
        metadata = result.get('execution_metadata', {})
        print(f"   ✅ Success: {result.get('success', False)}")
        print(f"   🤖 Service: {metadata.get('service_used', 'unknown')}")
        print(f"   ⏱️  Time: {metadata.get('total_execution_time', 0):.2f}s")
        print(f"   🔄 Fallback: {metadata.get('fallback_used', False)}")
        
        if metadata.get('services_attempted'):
            print(f"   📋 Attempted: {' → '.join(metadata['services_attempted'])}")
    
    # Show health report
    print(f"\n📊 Health Report")
    print("=" * 30)
    health = wrapper.get_health_report()
    
    for service, status in health['services'].items():
        health_emoji = {
            'healthy': '🟢',
            'degraded': '🟡', 
            'unhealthy': '🔴',
            'unknown': '⚪'
        }[status['health']]
        
        print(f"{health_emoji} {service}: {status['health']}")
        if status['failure_count'] > 0:
            print(f"   Failures: {status['failure_count']}")
        if status['circuit_breaker_tripped']:
            print(f"   🚨 Circuit breaker tripped")
    
    print(f"\nSuccess rate (5min): {health['success_rate']:.1%}")
    print(f"Recent attempts: {health['recent_attempts']}")


if __name__ == "__main__":
    asyncio.run(demo_resilient_wrapper())