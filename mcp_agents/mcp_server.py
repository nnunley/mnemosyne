#!/usr/bin/env python3
"""
MCP Server for Hybrid ReACT Agent System

Provides Model Context Protocol interface for the hybrid agent system
with ReACT reasoning, memory management, and service selection.
"""

import asyncio
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any, Sequence

# MCP imports
try:
    from mcp.server.models import InitializationOptions
    from mcp.server import NotificationOptions, Server
    from mcp.types import (
        Resource, Tool, TextContent, ImageContent, EmbeddedResource,
        LoggingLevel, CallToolResult, ListResourcesResult, ListToolsResult,
        ReadResourceResult
    )
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False
    print("⚠️  MCP not available - install with: pip install mcp")

from react_agent import ReACTAgent, ReACTStep
from memory_manager import MemoryManager
from resilient_service_wrapper import ResilientServiceWrapper

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HybridReACTMCPServer:
    """MCP Server for the Hybrid ReACT Agent System."""
    
    def __init__(self, workspace_dir: Path = None):
        self.workspace_dir = workspace_dir or Path("mcp_agents/workspace")
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.react_agent = ReACTAgent("mcp-server-agent")
        self.memory_manager = MemoryManager(self.workspace_dir / "memory")
        self.wrapper = ResilientServiceWrapper()
        
        # Server state
        self.server = None
        self.active_tasks = {}
        self.task_counter = 0
        
        logger.info(f"🤖 Hybrid ReACT MCP Server initialized at {self.workspace_dir}")
    
    def create_server(self) -> Server:
        """Create and configure the MCP server."""
        if not MCP_AVAILABLE:
            raise ImportError("MCP not available - install with: pip install mcp")
        
        server = Server("hybrid-react-agent")
        
        # Register handlers
        server.list_resources = self.list_resources
        server.read_resource = self.read_resource
        server.list_tools = self.list_tools
        server.call_tool = self.call_tool
        
        self.server = server
        return server
    
    async def list_resources(self) -> ListResourcesResult:
        """List available resources."""
        resources = [
            Resource(
                uri="memory://current_context",
                name="Current Context Summary",
                description="Summary of current conversation context and memory",
                mimeType="text/plain"
            ),
            Resource(
                uri="memory://statistics",
                name="Memory Statistics",
                description="Memory manager statistics and performance metrics",
                mimeType="application/json"
            ),
            Resource(
                uri="health://services",
                name="Service Health Report",
                description="Health status of all available services",
                mimeType="application/json"
            ),
            Resource(
                uri="reasoning://active_traces",
                name="Active Reasoning Traces",
                description="Current reasoning traces for active tasks",
                mimeType="application/json"
            ),
            Resource(
                uri="logs://session",
                name="Current Session Log",
                description="Log of current session activities",
                mimeType="text/plain"
            )
        ]
        
        return ListResourcesResult(resources=resources)
    
    async def read_resource(self, uri: str) -> ReadResourceResult:
        """Read a specific resource."""
        try:
            if uri == "memory://current_context":
                content = self.memory_manager.get_context_summary()
                return ReadResourceResult(
                    contents=[TextContent(type="text", text=content)]
                )
            
            elif uri == "memory://statistics":
                stats = self.memory_manager.get_memory_stats()
                return ReadResourceResult(
                    contents=[TextContent(type="text", text=json.dumps(stats, indent=2))]
                )
            
            elif uri == "health://services":
                health = self.wrapper.get_health_report()
                return ReadResourceResult(
                    contents=[TextContent(type="text", text=json.dumps(health, indent=2))]
                )
            
            elif uri == "reasoning://active_traces":
                active_traces = {}
                for task_id, task_info in self.active_tasks.items():
                    if 'reasoning_trace' in task_info:
                        active_traces[task_id] = [
                            {
                                'step_type': trace.step_type.value,
                                'content': trace.content,
                                'timestamp': trace.timestamp.isoformat()
                            }
                            for trace in task_info['reasoning_trace']
                        ]
                
                return ReadResourceResult(
                    contents=[TextContent(type="text", text=json.dumps(active_traces, indent=2))]
                )
            
            elif uri == "logs://session":
                session_log_path = self.memory_manager.session_log_path
                if session_log_path.exists():
                    with open(session_log_path, 'r') as f:
                        content = f.read()
                    return ReadResourceResult(
                        contents=[TextContent(type="text", text=content)]
                    )
                else:
                    return ReadResourceResult(
                        contents=[TextContent(type="text", text="No session log available")]
                    )
            
            else:
                return ReadResourceResult(
                    contents=[TextContent(type="text", text=f"Resource not found: {uri}")]
                )
        
        except Exception as e:
            logger.error(f"Error reading resource {uri}: {e}")
            return ReadResourceResult(
                contents=[TextContent(type="text", text=f"Error reading resource: {str(e)}")]
            )
    
    async def list_tools(self) -> ListToolsResult:
        """List available tools."""
        tools = [
            Tool(
                name="execute_task",
                description="Execute a task using ReACT reasoning and optimal service selection",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "task_description": {
                            "type": "string",
                            "description": "Description of the task to execute"
                        },
                        "context": {
                            "type": "object",
                            "description": "Additional context for the task",
                            "properties": {
                                "complexity": {
                                    "type": "number",
                                    "description": "Task complexity (0.0-1.0)",
                                    "minimum": 0.0,
                                    "maximum": 1.0
                                },
                                "urgency": {
                                    "type": "number", 
                                    "description": "Task urgency (0.0-1.0)",
                                    "minimum": 0.0,
                                    "maximum": 1.0
                                },
                                "preferred_service": {
                                    "type": "string",
                                    "description": "Preferred service to use",
                                    "enum": ["claude_code", "ollama_llama3.1", "ollama_codellama", "ollama_mistral"]
                                }
                            },
                            "additionalProperties": True
                        }
                    },
                    "required": ["task_description"]
                }
            ),
            Tool(
                name="get_reasoning_trace",
                description="Get the reasoning trace for a specific task",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "task_id": {
                            "type": "string",
                            "description": "ID of the task to get reasoning trace for"
                        }
                    },
                    "required": ["task_id"]
                }
            ),
            Tool(
                name="analyze_service_performance",
                description="Analyze service performance and provide recommendations",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "time_window_hours": {
                            "type": "number",
                            "description": "Time window in hours to analyze (default: 24)",
                            "default": 24
                        }
                    }
                }
            ),
            Tool(
                name="compact_memory",
                description="Manually trigger memory compaction",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "force": {
                            "type": "boolean",
                            "description": "Force compaction even if threshold not met",
                            "default": False
                        }
                    }
                }
            ),
            Tool(
                name="get_memory_context",
                description="Get current memory context and key learnings",
                inputSchema={
                    "type": "object",
                    "properties": {}
                }
            )
        ]
        
        return ListToolsResult(tools=tools)
    
    async def call_tool(self, name: str, arguments: Dict[str, Any]) -> CallToolResult:
        """Call a specific tool."""
        try:
            if name == "execute_task":
                return await self._execute_task_tool(arguments)
            
            elif name == "get_reasoning_trace":
                return await self._get_reasoning_trace_tool(arguments)
            
            elif name == "analyze_service_performance":
                return await self._analyze_service_performance_tool(arguments)
            
            elif name == "compact_memory":
                return await self._compact_memory_tool(arguments)
            
            elif name == "get_memory_context":
                return await self._get_memory_context_tool(arguments)
            
            else:
                return CallToolResult(
                    content=[TextContent(type="text", text=f"Unknown tool: {name}")]
                )
        
        except Exception as e:
            logger.error(f"Error calling tool {name}: {e}")
            return CallToolResult(
                content=[TextContent(type="text", text=f"Error executing tool: {str(e)}")]
            )
    
    async def _execute_task_tool(self, arguments: Dict[str, Any]) -> CallToolResult:
        """Execute a task with ReACT reasoning."""
        task_description = arguments["task_description"]
        context = arguments.get("context", {})
        
        # Generate task ID
        task_id = f"mcp_task_{self.task_counter:04d}"
        self.task_counter += 1
        
        # Initialize task tracking
        self.active_tasks[task_id] = {
            'task_description': task_description,
            'context': context,
            'start_time': datetime.now(),
            'status': 'running',
            'reasoning_trace': []
        }
        
        try:
            # Execute with ReACT reasoning
            result = await self.react_agent.execute_task_with_reasoning(
                task_description, context
            )
            
            # Update task tracking
            self.active_tasks[task_id].update({
                'status': 'completed',
                'result': result,
                'reasoning_trace': result['reasoning_trace'],
                'end_time': datetime.now()
            })
            
            # Record in memory manager
            await self.memory_manager.record_interaction(
                interaction_id=task_id,
                user_input=task_description,
                task_analysis=result['task_result'].get('task_analysis', context),
                reasoning_trace=result['reasoning_trace'],
                execution_result=result['task_result']
            )
            
            # Format response
            response_parts = [
                f"Task completed: {task_description}",
                f"Task ID: {task_id}",
                f"Service used: {result.get('service_used', 'unknown')}",
                f"Success: {result['task_result'].get('success', False)}",
                "",
                "Reasoning Summary:",
                result.get('reasoning_summary', 'No reasoning summary available'),
                "",
                "Result:",
                str(result['task_result'].get('response', 'No response'))
            ]
            
            return CallToolResult(
                content=[TextContent(type="text", text="\n".join(response_parts))]
            )
        
        except Exception as e:
            # Update task tracking
            self.active_tasks[task_id].update({
                'status': 'failed',
                'error': str(e),
                'end_time': datetime.now()
            })
            
            return CallToolResult(
                content=[TextContent(type="text", text=f"Task execution failed: {str(e)}")]
            )
    
    async def _get_reasoning_trace_tool(self, arguments: Dict[str, Any]) -> CallToolResult:
        """Get reasoning trace for a task."""
        task_id = arguments["task_id"]
        
        if task_id not in self.active_tasks:
            return CallToolResult(
                content=[TextContent(type="text", text=f"Task not found: {task_id}")]
            )
        
        task_info = self.active_tasks[task_id]
        reasoning_trace = task_info.get('reasoning_trace', [])
        
        if not reasoning_trace:
            return CallToolResult(
                content=[TextContent(type="text", text=f"No reasoning trace available for task {task_id}")]
            )
        
        # Format reasoning trace
        trace_lines = [f"Reasoning Trace for Task {task_id}:", "=" * 50]
        
        for i, trace in enumerate(reasoning_trace, 1):
            timestamp = trace.timestamp.strftime("%H:%M:%S")
            trace_lines.extend([
                f"\n{i}. {trace.step_type.value} [{timestamp}]",
                "─" * 40,
                trace.content
            ])
        
        return CallToolResult(
            content=[TextContent(type="text", text="\n".join(trace_lines))]
        )
    
    async def _analyze_service_performance_tool(self, arguments: Dict[str, Any]) -> CallToolResult:
        """Analyze service performance."""
        time_window_hours = arguments.get("time_window_hours", 24)
        
        # Get health report
        health_report = self.wrapper.get_health_report()
        
        # Get memory statistics
        memory_stats = self.memory_manager.get_memory_stats()
        
        # Analyze recent tasks
        cutoff_time = datetime.now() - timedelta(hours=time_window_hours)
        recent_tasks = [
            task for task in self.active_tasks.values()
            if task.get('start_time', datetime.min) > cutoff_time
        ]
        
        # Service usage analysis
        service_usage = {}
        for task in recent_tasks:
            result = task.get('result', {})
            task_result = result.get('task_result', {})
            service = task_result.get('execution_metadata', {}).get('service_used', 'unknown')
            
            if service not in service_usage:
                service_usage[service] = {'count': 0, 'successes': 0, 'total_time': 0}
            
            service_usage[service]['count'] += 1
            if task_result.get('success', False):
                service_usage[service]['successes'] += 1
            
            exec_time = task_result.get('execution_metadata', {}).get('total_execution_time', 0)
            service_usage[service]['total_time'] += exec_time
        
        # Generate recommendations
        recommendations = []
        for service, stats in service_usage.items():
            if stats['count'] > 0:
                success_rate = stats['successes'] / stats['count']
                avg_time = stats['total_time'] / stats['count']
                
                if success_rate < 0.6:
                    recommendations.append(f"⚠️  {service}: Low success rate ({success_rate:.1%})")
                elif success_rate > 0.9:
                    recommendations.append(f"✅ {service}: High reliability ({success_rate:.1%})")
                
                if avg_time > 10:
                    recommendations.append(f"🐌 {service}: Slow response time ({avg_time:.1f}s avg)")
                elif avg_time < 2:
                    recommendations.append(f"⚡ {service}: Fast response time ({avg_time:.1f}s avg)")
        
        # Format analysis
        analysis_lines = [
            f"Service Performance Analysis ({time_window_hours}h window)",
            "=" * 50,
            "",
            "Health Status:",
            json.dumps(health_report, indent=2),
            "",
            "Recent Usage:",
            json.dumps(service_usage, indent=2),
            "",
            "Memory Efficiency:",
            f"  Compression ratio: {memory_stats['compression_ratio']:.1%}",
            f"  Active interactions: {memory_stats['active_interactions']}",
            f"  Compacted segments: {memory_stats['compacted_segments']}",
            "",
            "Recommendations:"
        ]
        
        if recommendations:
            analysis_lines.extend(recommendations)
        else:
            analysis_lines.append("  No specific recommendations at this time.")
        
        return CallToolResult(
            content=[TextContent(type="text", text="\n".join(analysis_lines))]
        )
    
    async def _compact_memory_tool(self, arguments: Dict[str, Any]) -> CallToolResult:
        """Manually trigger memory compaction."""
        force = arguments.get("force", False)
        
        stats_before = self.memory_manager.get_memory_stats()
        
        if force or stats_before['active_tokens'] > self.memory_manager.compaction_threshold:
            await self.memory_manager._trigger_compaction()
            stats_after = self.memory_manager.get_memory_stats()
            
            result_lines = [
                "Memory compaction completed:",
                f"  Before: {stats_before['active_interactions']} interactions, {stats_before['active_tokens']} tokens",
                f"  After: {stats_after['active_interactions']} interactions, {stats_after['active_tokens']} tokens",
                f"  Saved: {stats_before['active_tokens'] - stats_after['active_tokens']} tokens",
                f"  Compression ratio: {stats_after['compression_ratio']:.1%}"
            ]
        else:
            result_lines = [
                "Memory compaction not needed:",
                f"  Current: {stats_before['active_tokens']} tokens",
                f"  Threshold: {self.memory_manager.compaction_threshold} tokens",
                "  Use force=true to compact anyway"
            ]
        
        return CallToolResult(
            content=[TextContent(type="text", text="\n".join(result_lines))]
        )
    
    async def _get_memory_context_tool(self, arguments: Dict[str, Any]) -> CallToolResult:
        """Get current memory context."""
        context_summary = self.memory_manager.get_context_summary()
        memory_stats = self.memory_manager.get_memory_stats()
        
        context_lines = [
            "Current Memory Context",
            "=" * 30,
            "",
            context_summary,
            "",
            "Memory Statistics:",
            f"  Total interactions: {memory_stats['total_interactions']}",
            f"  Active in memory: {memory_stats['active_interactions']}",
            f"  Compacted segments: {memory_stats['compacted_segments']}",
            f"  Compression ratio: {memory_stats['compression_ratio']:.1%}",
            f"  Memory efficiency: {memory_stats['memory_efficiency']:.1%}"
        ]
        
        return CallToolResult(
            content=[TextContent(type="text", text="\n".join(context_lines))]
        )


async def main():
    """Main entry point for the MCP server."""
    if not MCP_AVAILABLE:
        print("❌ MCP not available. Install with: pip install mcp")
        return
    
    # Create the hybrid server
    hybrid_server = HybridReaCTMCPServer()
    server = hybrid_server.create_server()
    
    print("🚀 Starting Hybrid ReACT MCP Server...")
    print("Available tools:")
    print("  • execute_task - Execute tasks with ReACT reasoning")
    print("  • get_reasoning_trace - View reasoning process")
    print("  • analyze_service_performance - Performance analysis")
    print("  • compact_memory - Manage memory compaction")
    print("  • get_memory_context - View current context")
    print("\nAvailable resources:")
    print("  • memory://current_context - Context summary")
    print("  • memory://statistics - Memory stats")
    print("  • health://services - Service health")
    print("  • reasoning://active_traces - Active reasoning")
    print("  • logs://session - Session logs")
    
    # Run the server
    from mcp.server.stdio import stdio_server
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            InitializationOptions(
                server_name="hybrid-react-agent",
                server_version="1.0.0",
                capabilities=server.get_capabilities(
                    notification_options=NotificationOptions(),
                    experimental_capabilities={}
                ),
            ),
        )


if __name__ == "__main__":
    asyncio.run(main())