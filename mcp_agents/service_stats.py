#!/usr/bin/env python3
"""
Service Statistics and Monitoring System

This provides comprehensive monitoring and statistics for the hybrid agent system,
including actionable insights and automatic optimizations.
"""

import asyncio
import json
import logging
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from collections import defaultdict, deque
import statistics
import threading

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False


@dataclass
class ServiceMetric:
    """Individual service metric data point."""
    timestamp: datetime
    service_name: str
    metric_type: str  # 'response_time', 'success_rate', 'error_rate', etc.
    value: float
    metadata: Dict[str, Any] = None


@dataclass
class ServiceHealthStatus:
    """Current health status of a service."""
    service_name: str
    status: str  # 'healthy', 'degraded', 'unhealthy', 'unknown'
    last_check: datetime
    response_time_avg: float
    success_rate: float
    error_rate: float
    total_requests: int
    recent_errors: List[str]
    availability_score: float  # 0.0 to 1.0


@dataclass
class SystemPerformance:
    """Overall system performance metrics."""
    timestamp: datetime
    cpu_usage: float
    memory_usage: float
    active_tasks: int
    completed_tasks: int
    avg_response_time: float
    overall_success_rate: float
    throughput_per_minute: float


class ServiceStatsCollector:
    """Collects and analyzes service statistics."""
    
    def __init__(self, retention_hours: int = 24):
        self.retention_hours = retention_hours
        self.metrics: List[ServiceMetric] = []
        self.service_health: Dict[str, ServiceHealthStatus] = {}
        self.system_performance: List[SystemPerformance] = []
        
        # Real-time tracking
        self.active_requests = {}
        self.recent_completions = deque(maxlen=1000)
        
        # Alerts and thresholds
        self.thresholds = {
            'response_time_warn': 5.0,      # seconds
            'response_time_critical': 15.0,  # seconds
            'success_rate_warn': 0.8,        # 80%
            'success_rate_critical': 0.6,    # 60%
            'error_rate_warn': 0.1,          # 10%
            'error_rate_critical': 0.2,      # 20%
            'memory_usage_warn': 0.8,        # 80% of available
            'cpu_usage_warn': 0.9            # 90% usage
        }
        
        # Background thread for cleanup
        self._cleanup_thread = None
        self._running = True
        self._start_cleanup_thread()
    
    def _start_cleanup_thread(self):
        """Start background thread for data cleanup."""
        def cleanup_loop():
            while self._running:
                try:
                    self._cleanup_old_data()
                    time.sleep(300)  # Cleanup every 5 minutes
                except Exception as e:
                    logging.error(f"Cleanup error: {e}")
        
        self._cleanup_thread = threading.Thread(target=cleanup_loop, daemon=True)
        self._cleanup_thread.start()
    
    def record_request_start(self, request_id: str, service_name: str, task_description: str = ""):
        """Record the start of a service request."""
        self.active_requests[request_id] = {
            'service_name': service_name,
            'start_time': datetime.now(),
            'task_description': task_description
        }
    
    def record_request_completion(self, 
                                request_id: str, 
                                success: bool, 
                                error: str = None,
                                metadata: Dict[str, Any] = None):
        """Record the completion of a service request."""
        if request_id not in self.active_requests:
            return
        
        request_data = self.active_requests.pop(request_id)
        end_time = datetime.now()
        response_time = (end_time - request_data['start_time']).total_seconds()
        
        service_name = request_data['service_name']
        
        # Record metrics
        self._add_metric(service_name, 'response_time', response_time, metadata)
        self._add_metric(service_name, 'success' if success else 'failure', 1.0, metadata)
        
        if error:
            self._add_metric(service_name, 'error', 1.0, {'error': error})
        
        # Track recent completions for throughput calculation
        self.recent_completions.append({
            'timestamp': end_time,
            'service_name': service_name,
            'success': success,
            'response_time': response_time
        })
        
        # Update service health
        self._update_service_health(service_name)
    
    def _add_metric(self, service_name: str, metric_type: str, value: float, metadata: Dict[str, Any] = None):
        """Add a metric data point."""
        metric = ServiceMetric(
            timestamp=datetime.now(),
            service_name=service_name,
            metric_type=metric_type,
            value=value,
            metadata=metadata or {}
        )
        self.metrics.append(metric)
    
    def _update_service_health(self, service_name: str):
        """Update health status for a service."""
        now = datetime.now()
        cutoff = now - timedelta(minutes=15)  # Last 15 minutes
        
        # Get recent metrics for this service
        recent_metrics = [
            m for m in self.metrics 
            if m.service_name == service_name and m.timestamp > cutoff
        ]
        
        if not recent_metrics:
            return
        
        # Calculate metrics
        response_times = [m.value for m in recent_metrics if m.metric_type == 'response_time']
        successes = [m for m in recent_metrics if m.metric_type == 'success']
        failures = [m for m in recent_metrics if m.metric_type == 'failure']
        errors = [m for m in recent_metrics if m.metric_type == 'error']
        
        total_requests = len(successes) + len(failures)
        success_rate = len(successes) / total_requests if total_requests > 0 else 0.0
        error_rate = len(errors) / total_requests if total_requests > 0 else 0.0
        avg_response_time = statistics.mean(response_times) if response_times else 0.0
        
        # Determine status
        status = 'healthy'
        if (avg_response_time > self.thresholds['response_time_critical'] or 
            success_rate < self.thresholds['success_rate_critical'] or
            error_rate > self.thresholds['error_rate_critical']):
            status = 'unhealthy'
        elif (avg_response_time > self.thresholds['response_time_warn'] or 
              success_rate < self.thresholds['success_rate_warn'] or
              error_rate > self.thresholds['error_rate_warn']):
            status = 'degraded'
        
        # Calculate availability score
        availability_score = min(1.0, success_rate + (1.0 - error_rate) * 0.5)
        
        # Recent errors
        recent_errors = [
            m.metadata.get('error', 'Unknown error') 
            for m in errors[-5:]  # Last 5 errors
        ]
        
        # Update health status
        self.service_health[service_name] = ServiceHealthStatus(
            service_name=service_name,
            status=status,
            last_check=now,
            response_time_avg=avg_response_time,
            success_rate=success_rate,
            error_rate=error_rate,
            total_requests=total_requests,
            recent_errors=recent_errors,
            availability_score=availability_score
        )
    
    def get_service_health(self, service_name: str = None) -> Dict[str, ServiceHealthStatus]:
        """Get health status for services."""
        if service_name:
            return {service_name: self.service_health.get(service_name)}
        return self.service_health.copy()
    
    def get_performance_insights(self) -> Dict[str, Any]:
        """Get actionable performance insights."""
        insights = {
            'timestamp': datetime.now().isoformat(),
            'recommendations': [],
            'alerts': [],
            'optimizations': [],
            'trends': {},
            'summary': {}
        }
        
        # Service-specific insights
        for service_name, health in self.service_health.items():
            
            # Alerts
            if health.status == 'unhealthy':
                insights['alerts'].append({
                    'level': 'critical',
                    'service': service_name,
                    'message': f"Service {service_name} is unhealthy",
                    'details': {
                        'success_rate': health.success_rate,
                        'avg_response_time': health.response_time_avg,
                        'error_rate': health.error_rate
                    }
                })
            elif health.status == 'degraded':
                insights['alerts'].append({
                    'level': 'warning',
                    'service': service_name,
                    'message': f"Service {service_name} performance degraded",
                    'details': {
                        'success_rate': health.success_rate,
                        'avg_response_time': health.response_time_avg
                    }
                })
            
            # Recommendations
            if health.response_time_avg > self.thresholds['response_time_warn']:
                insights['recommendations'].append({
                    'type': 'performance',
                    'service': service_name,
                    'recommendation': f"Consider using faster service for {service_name} tasks",
                    'reason': f"Average response time is {health.response_time_avg:.2f}s"
                })
            
            if health.success_rate < self.thresholds['success_rate_warn']:
                insights['recommendations'].append({
                    'type': 'reliability',
                    'service': service_name,
                    'recommendation': f"Investigate {service_name} reliability issues",
                    'reason': f"Success rate is {health.success_rate:.1%}"
                })
            
            # Optimizations
            if health.success_rate > 0.95 and health.response_time_avg < 2.0:
                insights['optimizations'].append({
                    'type': 'preference',
                    'service': service_name,
                    'optimization': f"Prefer {service_name} for similar tasks",
                    'reason': "High reliability and fast response time"
                })
        
        # System-wide insights
        throughput = self._calculate_throughput()
        insights['summary'] = {
            'total_services': len(self.service_health),
            'healthy_services': len([h for h in self.service_health.values() if h.status == 'healthy']),
            'degraded_services': len([h for h in self.service_health.values() if h.status == 'degraded']),
            'unhealthy_services': len([h for h in self.service_health.values() if h.status == 'unhealthy']),
            'overall_throughput': throughput,
            'active_requests': len(self.active_requests)
        }
        
        # Trends
        insights['trends'] = self._calculate_trends()
        
        return insights
    
    def _calculate_throughput(self) -> float:
        """Calculate requests per minute."""
        now = datetime.now()
        one_minute_ago = now - timedelta(minutes=1)
        
        recent_completions = [
            c for c in self.recent_completions 
            if c['timestamp'] > one_minute_ago
        ]
        
        return len(recent_completions)
    
    def _calculate_trends(self) -> Dict[str, Any]:
        """Calculate performance trends."""
        trends = {}
        
        # Calculate trends for each service over time windows
        time_windows = [
            ('5min', timedelta(minutes=5)),
            ('15min', timedelta(minutes=15)),
            ('1hour', timedelta(hours=1))
        ]
        
        for service_name in self.service_health.keys():
            service_trends = {}
            
            for window_name, window_duration in time_windows:
                cutoff = datetime.now() - window_duration
                window_metrics = [
                    m for m in self.metrics 
                    if m.service_name == service_name and m.timestamp > cutoff
                ]
                
                if window_metrics:
                    response_times = [m.value for m in window_metrics if m.metric_type == 'response_time']
                    successes = len([m for m in window_metrics if m.metric_type == 'success'])
                    failures = len([m for m in window_metrics if m.metric_type == 'failure'])
                    
                    total = successes + failures
                    
                    service_trends[window_name] = {
                        'avg_response_time': statistics.mean(response_times) if response_times else 0,
                        'success_rate': successes / total if total > 0 else 0,
                        'total_requests': total
                    }
            
            trends[service_name] = service_trends
        
        return trends
    
    def get_optimization_suggestions(self) -> List[Dict[str, Any]]:
        """Get specific optimization suggestions."""
        suggestions = []
        
        # Service selection optimization
        service_performance = {}
        for service_name, health in self.service_health.items():
            service_performance[service_name] = {
                'score': health.availability_score * (1.0 / max(health.response_time_avg, 0.1)),
                'health': health
            }
        
        # Find best performing services
        if service_performance:
            best_service = max(service_performance.items(), key=lambda x: x[1]['score'])
            worst_service = min(service_performance.items(), key=lambda x: x[1]['score'])
            
            suggestions.append({
                'type': 'service_preference',
                'recommendation': f"Prefer {best_service[0]} over {worst_service[0]}",
                'reason': f"Better performance score ({best_service[1]['score']:.2f} vs {worst_service[1]['score']:.2f})",
                'confidence': min(1.0, abs(best_service[1]['score'] - worst_service[1]['score']) / 2.0)
            })
        
        # Load balancing suggestions
        active_by_service = defaultdict(int)
        for request in self.active_requests.values():
            active_by_service[request['service_name']] += 1
        
        if len(active_by_service) > 1:
            max_load = max(active_by_service.values())
            min_load = min(active_by_service.values())
            
            if max_load > min_load * 2:  # Significant imbalance
                overloaded = [s for s, load in active_by_service.items() if load == max_load][0]
                underloaded = [s for s, load in active_by_service.items() if load == min_load][0]
                
                suggestions.append({
                    'type': 'load_balancing',
                    'recommendation': f"Redistribute load from {overloaded} to {underloaded}",
                    'reason': f"Load imbalance detected ({max_load} vs {min_load} active requests)",
                    'confidence': 0.8
                })
        
        # Memory optimization
        if PSUTIL_AVAILABLE:
            memory_percent = psutil.virtual_memory().percent / 100
            if memory_percent > self.thresholds['memory_usage_warn']:
                suggestions.append({
                    'type': 'resource_optimization',
                    'recommendation': "Consider memory cleanup or compaction",
                    'reason': f"High memory usage detected ({memory_percent:.1%})",
                    'confidence': 0.9
                })
        
        return suggestions
    
    def _cleanup_old_data(self):
        """Remove old data based on retention policy."""
        cutoff = datetime.now() - timedelta(hours=self.retention_hours)
        
        # Clean old metrics
        self.metrics = [m for m in self.metrics if m.timestamp > cutoff]
        
        # Clean old system performance data
        self.system_performance = [p for p in self.system_performance if p.timestamp > cutoff]
        
        # Clean old completions
        while (self.recent_completions and 
               self.recent_completions[0]['timestamp'] < cutoff):
            self.recent_completions.popleft()
    
    def export_stats(self, file_path: str):
        """Export statistics to JSON file."""
        data = {
            'export_timestamp': datetime.now().isoformat(),
            'service_health': {
                name: asdict(health) for name, health in self.service_health.items()
            },
            'metrics_count': len(self.metrics),
            'active_requests': len(self.active_requests),
            'performance_insights': self.get_performance_insights(),
            'optimization_suggestions': self.get_optimization_suggestions()
        }
        
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
    
    def stop(self):
        """Stop the stats collector."""
        self._running = False
        if self._cleanup_thread:
            self._cleanup_thread.join(timeout=1)


class StatsDashboard:
    """Simple text-based dashboard for stats."""
    
    def __init__(self, stats_collector: ServiceStatsCollector):
        self.stats = stats_collector
    
    def display_dashboard(self):
        """Display current stats dashboard."""
        print("🔍 Service Statistics Dashboard")
        print("=" * 60)
        
        # Service health overview
        health_data = self.stats.get_service_health()
        
        print(f"\n📊 Service Health ({len(health_data)} services)")
        print("-" * 40)
        
        for service_name, health in health_data.items():
            status_emoji = {
                'healthy': '🟢',
                'degraded': '🟡', 
                'unhealthy': '🔴',
                'unknown': '⚪'
            }.get(health.status, '❓')
            
            print(f"{status_emoji} {service_name}")
            print(f"   Success Rate: {health.success_rate:.1%}")
            print(f"   Avg Response: {health.response_time_avg:.2f}s")
            print(f"   Total Requests: {health.total_requests}")
            
            if health.recent_errors:
                print(f"   Recent Errors: {len(health.recent_errors)}")
        
        # Performance insights
        insights = self.stats.get_performance_insights()
        
        print(f"\n⚡ System Summary")
        print("-" * 20)
        summary = insights['summary']
        print(f"Healthy Services: {summary['healthy_services']}/{summary['total_services']}")
        print(f"Throughput: {summary['overall_throughput']} req/min")
        print(f"Active Requests: {summary['active_requests']}")
        
        # Alerts
        if insights['alerts']:
            print(f"\n🚨 Alerts ({len(insights['alerts'])})")
            print("-" * 15)
            for alert in insights['alerts']:
                level_emoji = '🔴' if alert['level'] == 'critical' else '🟡'
                print(f"{level_emoji} {alert['message']}")
        
        # Recommendations
        if insights['recommendations']:
            print(f"\n💡 Recommendations ({len(insights['recommendations'])})")
            print("-" * 25)
            for rec in insights['recommendations'][:3]:  # Show top 3
                print(f"• {rec['recommendation']}")
                print(f"  Reason: {rec['reason']}")
        
        # Optimizations
        suggestions = self.stats.get_optimization_suggestions()
        if suggestions:
            print(f"\n🚀 Optimization Suggestions")
            print("-" * 30)
            for suggestion in suggestions[:2]:  # Show top 2
                confidence_bar = "█" * int(suggestion['confidence'] * 10)
                print(f"• {suggestion['recommendation']}")
                print(f"  Confidence: {confidence_bar} {suggestion['confidence']:.1%}")


# Demo and testing
async def demo_service_stats():
    """Demonstrate the service statistics system."""
    print("📈 Service Statistics System Demo")
    print("=" * 50)
    
    # Create stats collector
    stats = ServiceStatsCollector()
    
    # Simulate some service activity
    print("🔄 Simulating service activity...")
    
    services = ['claude_code', 'ollama_llama3.1', 'ollama_codellama']
    
    # Simulate requests
    for i in range(20):
        service = services[i % len(services)]
        request_id = f"req_{i:03d}"
        
        # Start request
        stats.record_request_start(request_id, service, f"Task {i}")
        
        # Simulate processing time and success rate
        await asyncio.sleep(0.1)  # Simulate work
        
        # Different success rates for different services
        if service == 'claude_code':
            success = i % 10 != 0  # 90% success
            response_time = 0.5 + (i % 3) * 0.5  # 0.5-2.0s
        elif service == 'ollama_llama3.1':
            success = i % 4 != 0  # 75% success
            response_time = 0.2 + (i % 2) * 0.3  # 0.2-0.8s
        else:  # ollama_codellama
            success = i % 5 != 0  # 80% success
            response_time = 0.3 + (i % 3) * 0.2  # 0.3-0.9s
        
        error = None if success else f"Simulated error {i}"
        
        # Complete request
        stats.record_request_completion(request_id, success, error)
    
    print("✅ Simulation complete\n")
    
    # Show dashboard
    dashboard = StatsDashboard(stats)
    dashboard.display_dashboard()
    
    # Export stats
    export_path = Path("mcp_agents/service_stats_export.json")
    stats.export_stats(str(export_path))
    print(f"\n💾 Stats exported to: {export_path}")
    
    # Cleanup
    stats.stop()


if __name__ == "__main__":
    asyncio.run(demo_service_stats())