#!/usr/bin/env python3
"""
Interactive TUI for Hybrid MCP Agent System

Provides a terminal user interface with react loop for real-time interaction
with the hybrid service architecture, including fallback management and monitoring.
"""

import asyncio
import curses
import json
import logging
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from enum import Enum
import threading
from queue import Queue, Empty

# Import our resilient wrapper, ReACT agent, and memory manager
from resilient_service_wrapper import ResilientServiceWrapper, ReactLoopConfig, ServiceHealth
from react_agent import ReACTAgent, ReACTStep, ReACTTrace
from memory_manager import MemoryManager


class UIMode(Enum):
    MAIN = "main"
    TASK_INPUT = "task_input"
    SERVICE_CONFIG = "service_config"
    LOGS = "logs"
    REASONING = "reasoning"
    HELP = "help"


@dataclass
class LogEntry:
    timestamp: datetime
    level: str
    message: str
    service: Optional[str] = None


class InteractiveTUI:
    """Interactive Terminal UI for hybrid MCP system."""
    
    def __init__(self):
        self.wrapper = ResilientServiceWrapper()
        self.react_agent = ReACTAgent("interactive-user-agent")
        self.memory_manager = MemoryManager()
        self.mode = UIMode.MAIN
        self.logs: List[LogEntry] = []
        self.active_tasks: Dict[str, Dict] = {}
        self.current_reasoning_trace: List[ReACTTrace] = []
        self.current_reasoning_task_id = None
        self.task_counter = 0
        self.current_input = ""
        self.input_cursor = 0
        self.scroll_offset = 0
        self.selected_service = None
        self.running = True
        
        # Setup logging to capture messages
        self.log_queue = Queue()
        self._setup_logging()
        
        # Statistics
        self.stats = {
            'total_tasks': 0,
            'successful_tasks': 0,
            'failed_tasks': 0,
            'total_execution_time': 0.0,
            'avg_response_time': 0.0
        }
    
    def _setup_logging(self):
        """Setup logging to capture messages for TUI display."""
        class QueueHandler(logging.Handler):
            def __init__(self, queue):
                super().__init__()
                self.queue = queue
            
            def emit(self, record):
                self.queue.put({
                    'timestamp': datetime.now(),
                    'level': record.levelname,
                    'message': record.getMessage(),
                    'service': getattr(record, 'service', None)
                })
        
        # Configure logging
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
        logger.addHandler(QueueHandler(self.log_queue))
    
    def add_log(self, level: str, message: str, service: str = None):
        """Add a log entry."""
        entry = LogEntry(
            timestamp=datetime.now(),
            level=level,
            message=message,
            service=service
        )
        self.logs.append(entry)
        
        # Keep only last 100 log entries
        if len(self.logs) > 100:
            self.logs = self.logs[-100:]
    
    async def run(self, stdscr):
        """Main TUI loop."""
        self.stdscr = stdscr
        curses.curs_set(1)  # Show cursor
        stdscr.timeout(100)  # Non-blocking input with 100ms timeout
        
        # Initialize colors
        curses.start_color()
        curses.init_pair(1, curses.COLOR_GREEN, curses.COLOR_BLACK)   # Success
        curses.init_pair(2, curses.COLOR_RED, curses.COLOR_BLACK)     # Error
        curses.init_pair(3, curses.COLOR_YELLOW, curses.COLOR_BLACK)  # Warning
        curses.init_pair(4, curses.COLOR_CYAN, curses.COLOR_BLACK)    # Info
        curses.init_pair(5, curses.COLOR_MAGENTA, curses.COLOR_BLACK) # Service
        curses.init_pair(6, curses.COLOR_WHITE, curses.COLOR_BLUE)    # Header
        
        self.add_log("INFO", "🚀 Interactive TUI started")
        
        while self.running:
            try:
                # Process log queue
                self._process_log_queue()
                
                # Handle input
                await self._handle_input()
                
                # Update display
                self._draw_screen()
                
                # Small delay to prevent CPU spinning
                await asyncio.sleep(0.05)
                
            except KeyboardInterrupt:
                self.running = False
            except Exception as e:
                self.add_log("ERROR", f"TUI error: {str(e)}")
    
    def _process_log_queue(self):
        """Process pending log messages."""
        try:
            while True:
                log_data = self.log_queue.get_nowait()
                self.add_log(
                    log_data['level'],
                    log_data['message'],
                    log_data.get('service')
                )
        except Empty:
            pass
    
    async def _handle_input(self):
        """Handle user input."""
        try:
            key = self.stdscr.getch()
            if key == -1:  # No input
                return
            
            if self.mode == UIMode.TASK_INPUT:
                await self._handle_task_input(key)
            elif self.mode in [UIMode.LOGS, UIMode.REASONING]:
                await self._handle_scrolling_input(key)
            else:
                await self._handle_main_input(key)
                
        except Exception as e:
            self.add_log("ERROR", f"Input error: {str(e)}")
    
    async def _handle_main_input(self, key):
        """Handle input in main mode."""
        if key == ord('q'):
            self.running = False
        elif key == ord('t'):
            self.mode = UIMode.TASK_INPUT
            self.current_input = ""
            self.input_cursor = 0
        elif key == ord('c'):
            self.mode = UIMode.SERVICE_CONFIG
        elif key == ord('l'):
            self.mode = UIMode.LOGS
        elif key == ord('n'):  # Changed 'r' to 'n' for reasoNing to avoid conflict
            self.mode = UIMode.REASONING
        elif key == ord('h'):
            self.mode = UIMode.HELP
        elif key == ord('r'):
            # Refresh health status
            health = self.wrapper.get_health_report()
            self.add_log("INFO", f"🔄 Health check: {health['success_rate']:.1%} success rate")
        elif key == ord('m'):
            # Show memory statistics
            stats = self.memory_manager.get_memory_stats()
            self.add_log("INFO", f"🧠 Memory: {stats['active_interactions']} active, {stats['compacted_segments']} compacted")
        elif key == curses.KEY_UP:
            self.scroll_offset = max(0, self.scroll_offset - 1)
        elif key == curses.KEY_DOWN:
            self.scroll_offset += 1
    
    async def _handle_task_input(self, key):
        """Handle input in task input mode."""
        if key == 27:  # ESC
            self.mode = UIMode.MAIN
            self.current_input = ""
        elif key == ord('\n') or key == 10:  # Enter
            if self.current_input.strip():
                await self._submit_task(self.current_input.strip())
            self.mode = UIMode.MAIN
            self.current_input = ""
        elif key == curses.KEY_BACKSPACE or key == 127:
            if self.input_cursor > 0:
                self.current_input = (
                    self.current_input[:self.input_cursor-1] + 
                    self.current_input[self.input_cursor:]
                )
                self.input_cursor -= 1
        elif key == curses.KEY_LEFT:
            self.input_cursor = max(0, self.input_cursor - 1)
        elif key == curses.KEY_RIGHT:
            self.input_cursor = min(len(self.current_input), self.input_cursor + 1)
        elif 32 <= key <= 126:  # Printable characters
            char = chr(key)
            self.current_input = (
                self.current_input[:self.input_cursor] + 
                char + 
                self.current_input[self.input_cursor:]
            )
            self.input_cursor += 1
    
    async def _handle_scrolling_input(self, key):
        """Handle input in scrolling views (logs, reasoning)."""
        if key == ord('q'):
            self.mode = UIMode.MAIN
            self.scroll_offset = 0  # Reset scroll
        elif key == curses.KEY_UP:
            self.scroll_offset = max(0, self.scroll_offset - 1)
        elif key == curses.KEY_DOWN:
            # Determine max scroll based on current mode
            if self.mode == UIMode.LOGS:
                max_scroll = max(0, len(self.logs) - 10)
            elif self.mode == UIMode.REASONING and self.current_reasoning_trace:
                max_scroll = max(0, len(self.current_reasoning_trace) - 5)
            else:
                max_scroll = 0
            
            self.scroll_offset = min(max_scroll, self.scroll_offset + 1)
    
    async def _submit_task(self, task_description: str):
        """Submit a task for execution using ReACT agent."""
        task_id = f"task_{self.task_counter:04d}"
        self.task_counter += 1
        
        self.add_log("INFO", f"📋 Submitting task: {task_description[:50]}...")
        
        # Record task start
        self.active_tasks[task_id] = {
            'description': task_description,
            'start_time': datetime.now(),
            'status': 'running'
        }
        
        # Set current reasoning trace for real-time display
        self.current_reasoning_task_id = task_id
        self.current_reasoning_trace = []
        
        self.stats['total_tasks'] += 1
        
        # Execute task asynchronously using ReACT agent
        asyncio.create_task(self._execute_task_with_react(task_id, task_description))
    
    def _analyze_task(self, description: str) -> Dict[str, Any]:
        """Analyze task to determine characteristics."""
        desc_lower = description.lower()
        
        # Complexity analysis
        complexity = 0.5  # Default
        if any(word in desc_lower for word in ['complex', 'advanced', 'algorithm', 'mathematical', 'research']):
            complexity = 0.8
        elif any(word in desc_lower for word in ['simple', 'quick', 'basic', 'test']):
            complexity = 0.3
        elif any(word in desc_lower for word in ['implement', 'analyze', 'debug', 'optimize']):
            complexity = 0.6
        
        # Urgency analysis
        urgency = 0.5  # Default
        if any(word in desc_lower for word in ['urgent', 'critical', 'immediate', 'asap']):
            urgency = 0.9
        elif any(word in desc_lower for word in ['quick', 'fast', 'now']):
            urgency = 0.7
        elif any(word in desc_lower for word in ['later', 'when', 'eventually']):
            urgency = 0.2
        
        # Context size estimation
        context_size = len(description) * 10  # Rough estimate
        if any(word in desc_lower for word in ['large', 'comprehensive', 'detailed', 'analysis']):
            context_size *= 3
        elif any(word in desc_lower for word in ['small', 'simple', 'quick']):
            context_size //= 2
        
        return {
            'complexity': complexity,
            'urgency': urgency,
            'context_size': context_size,
            'agent_id': 'user-interactive'
        }
    
    async def _execute_task_with_react(self, task_id: str, description: str):
        """Execute a task using the ReACT agent with real-time reasoning display."""
        try:
            start_time = time.time()
            
            # Create a callback to update reasoning trace in real-time
            original_methods = {
                '_add_thought': self.react_agent._add_thought,
                '_add_action': self.react_agent._add_action,
                '_add_observation': self.react_agent._add_observation,
                '_add_reflection': self.react_agent._add_reflection
            }
            
            async def trace_callback(step_type, content, metadata=None):
                """Callback to update reasoning trace in real-time."""
                trace = ReACTTrace(
                    step_type=step_type,
                    content=content,
                    timestamp=datetime.now(),
                    metadata=metadata
                )
                if self.current_reasoning_task_id == task_id:
                    self.current_reasoning_trace.append(trace)
            
            # Monkey patch the ReACT agent to capture reasoning in real-time
            async def add_thought_with_callback(content):
                await trace_callback(ReACTStep.THOUGHT, content)
                return await original_methods['_add_thought'](content)
            
            async def add_action_with_callback(content, metadata=None):
                await trace_callback(ReACTStep.ACTION, content, metadata)
                return await original_methods['_add_action'](content, metadata)
            
            async def add_observation_with_callback(content, metadata=None):
                await trace_callback(ReACTStep.OBSERVATION, content, metadata)
                return await original_methods['_add_observation'](content, metadata)
            
            async def add_reflection_with_callback(content):
                await trace_callback(ReACTStep.REFLECTION, content)
                return await original_methods['_add_reflection'](content)
            
            # Temporarily replace methods
            self.react_agent._add_thought = add_thought_with_callback
            self.react_agent._add_action = add_action_with_callback
            self.react_agent._add_observation = add_observation_with_callback
            self.react_agent._add_reflection = add_reflection_with_callback
            
            # Execute with ReACT reasoning
            result = await self.react_agent.execute_task_with_reasoning(description)
            
            # Restore original methods
            for method_name, original_method in original_methods.items():
                setattr(self.react_agent, method_name, original_method)
            
            execution_time = time.time() - start_time
            
            # Extract task result
            task_result = result['task_result']
            reasoning_trace = result['reasoning_trace']
            
            # Update task status
            self.active_tasks[task_id].update({
                'status': 'completed' if task_result['success'] else 'failed',
                'result': task_result,
                'reasoning_trace': reasoning_trace,
                'execution_time': execution_time,
                'end_time': datetime.now()
            })
            
            # Record interaction in memory manager
            await self.memory_manager.record_interaction(
                interaction_id=task_id,
                user_input=description,
                task_analysis=self._analyze_task(description),
                reasoning_trace=reasoning_trace,
                execution_result=task_result
            )
            
            # Update statistics
            if task_result['success']:
                self.stats['successful_tasks'] += 1
                self.add_log("INFO", f"✅ Task {task_id} completed successfully")
            else:
                self.stats['failed_tasks'] += 1
                self.add_log("ERROR", f"❌ Task {task_id} failed: {task_result.get('error', 'Unknown error')}")
            
            self.stats['total_execution_time'] += execution_time
            self.stats['avg_response_time'] = self.stats['total_execution_time'] / self.stats['total_tasks']
            
            # Log execution details
            metadata = task_result.get('execution_metadata', {})
            service_used = metadata.get('service_used', 'unknown')
            if metadata.get('fallback_used'):
                self.add_log("WARNING", f"🔄 Task {task_id} used fallback: {service_used}")
            else:
                self.add_log("INFO", f"🎯 Task {task_id} executed on {service_used}")
            
            # Clear current reasoning if this task just finished
            if self.current_reasoning_task_id == task_id:
                # Keep the trace for a moment, then clear
                await asyncio.sleep(2)
                if self.current_reasoning_task_id == task_id:
                    self.current_reasoning_task_id = None
            
        except Exception as e:
            self.active_tasks[task_id].update({
                'status': 'error',
                'error': str(e),
                'end_time': datetime.now()
            })
            self.stats['failed_tasks'] += 1
            self.add_log("ERROR", f"💥 Task {task_id} exception: {str(e)}")
            
            # Clear reasoning on error
            if self.current_reasoning_task_id == task_id:
                self.current_reasoning_task_id = None
    
    def _draw_screen(self):
        """Draw the main screen."""
        try:
            self.stdscr.clear()
            height, width = self.stdscr.getmaxyx()
            
            # Header
            self._draw_header()
            
            if self.mode == UIMode.MAIN:
                self._draw_main_view()
            elif self.mode == UIMode.TASK_INPUT:
                self._draw_task_input()
            elif self.mode == UIMode.LOGS:
                self._draw_logs_view()
            elif self.mode == UIMode.REASONING:
                self._draw_reasoning_view()
            elif self.mode == UIMode.HELP:
                self._draw_help_view()
            
            # Footer
            self._draw_footer()
            
            self.stdscr.refresh()
            
        except Exception as e:
            # Fallback error display
            self.stdscr.addstr(0, 0, f"Display error: {str(e)}")
            self.stdscr.refresh()
    
    def _draw_header(self):
        """Draw the header."""
        height, width = self.stdscr.getmaxyx()
        header = "🤖 Hybrid MCP Agent System - Interactive TUI"
        
        self.stdscr.attron(curses.color_pair(6))
        self.stdscr.addstr(0, 0, header.ljust(width)[:width])
        self.stdscr.attroff(curses.color_pair(6))
        
        # Mode indicator
        mode_text = f" Mode: {self.mode.value.upper()} "
        self.stdscr.addstr(1, width - len(mode_text), mode_text)
    
    def _draw_main_view(self):
        """Draw the main view."""
        height, width = self.stdscr.getmaxyx()
        y = 3
        
        # Service status
        self.stdscr.addstr(y, 0, "📊 Service Status:")
        y += 1
        
        health = self.wrapper.get_health_report()
        for service, status in health['services'].items():
            color = self._get_health_color(status['health'])
            icon = self._get_health_icon(status['health'])
            
            self.stdscr.attron(curses.color_pair(color))
            status_text = f"  {icon} {service}: {status['health']}"
            if status['failure_count'] > 0:
                status_text += f" ({status['failure_count']} failures)"
            self.stdscr.addstr(y, 0, status_text[:width-1])
            self.stdscr.attroff(curses.color_pair(color))
            y += 1
        
        y += 1
        
        # Statistics
        self.stdscr.addstr(y, 0, "📈 Statistics:")
        y += 1
        
        stats_text = [
            f"  Total tasks: {self.stats['total_tasks']}",
            f"  Successful: {self.stats['successful_tasks']} ({self.stats['successful_tasks']/max(1,self.stats['total_tasks'])*100:.1f}%)",
            f"  Failed: {self.stats['failed_tasks']}",
            f"  Avg response time: {self.stats['avg_response_time']:.2f}s"
        ]
        
        for stat in stats_text:
            self.stdscr.addstr(y, 0, stat[:width-1])
            y += 1
        
        y += 1
        
        # Active tasks with reasoning status
        self.stdscr.addstr(y, 0, "🏃 Active Tasks:")
        y += 1
        
        active_tasks = [task for task in self.active_tasks.values() if task['status'] == 'running']
        if active_tasks:
            for task in active_tasks[-5:]:  # Show last 5
                elapsed = (datetime.now() - task['start_time']).total_seconds()
                task_text = f"  • {task['description'][:40]}... ({elapsed:.1f}s)"
                
                # Add reasoning indicator
                task_id = next((k for k, v in self.active_tasks.items() if v == task), None)
                if task_id == self.current_reasoning_task_id and self.current_reasoning_trace:
                    latest_step = self.current_reasoning_trace[-1]
                    task_text += f" [🧠 {latest_step.step_type.value}]"
                
                self.stdscr.addstr(y, 0, task_text[:width-1])
                y += 1
        else:
            self.stdscr.addstr(y, 0, "  No active tasks")
            y += 1
        
        # Current reasoning status
        if self.current_reasoning_task_id and self.current_reasoning_trace:
            y += 1
            self.stdscr.addstr(y, 0, "🧠 Current Reasoning:")
            y += 1
            latest_step = self.current_reasoning_trace[-1]
            reasoning_text = f"  {latest_step.step_type.value}: {latest_step.content[:60]}..."
            self.stdscr.attron(curses.color_pair(4))  # Cyan
            self.stdscr.addstr(y, 0, reasoning_text[:width-1])
            self.stdscr.attroff(curses.color_pair(4))
            y += 1
        
        # Memory manager statistics
        memory_stats = self.memory_manager.get_memory_stats()
        y += 1
        self.stdscr.addstr(y, 0, "🧠 Memory Statistics:")
        y += 1
        
        memory_text = [
            f"  Active interactions: {memory_stats['active_interactions']}",
            f"  Compacted segments: {memory_stats['compacted_segments']}",
            f"  Compression ratio: {memory_stats['compression_ratio']:.1%}",
            f"  Memory efficiency: {memory_stats['memory_efficiency']:.1%}"
        ]
        
        for stat in memory_text:
            if y >= height - 3:
                break
            self.stdscr.addstr(y, 0, stat[:width-1])
            y += 1
        
        y += 1
        
        # Recent logs
        self.stdscr.addstr(y, 0, "📝 Recent Logs:")
        y += 1
        
        recent_logs = self.logs[-10:]  # Last 10 logs
        for log in recent_logs:
            if y >= height - 3:  # Leave space for footer
                break
            
            color = self._get_log_color(log.level)
            timestamp = log.timestamp.strftime("%H:%M:%S")
            log_text = f"  {timestamp} [{log.level}] {log.message}"
            
            self.stdscr.attron(curses.color_pair(color))
            self.stdscr.addstr(y, 0, log_text[:width-1])
            self.stdscr.attroff(curses.color_pair(color))
            y += 1
    
    def _draw_task_input(self):
        """Draw task input mode."""
        height, width = self.stdscr.getmaxyx()
        y = 3
        
        self.stdscr.addstr(y, 0, "📝 Enter Task Description:")
        y += 2
        
        prompt = "Task: "
        self.stdscr.addstr(y, 0, prompt)
        
        # Input field
        input_y, input_x = y, len(prompt)
        input_width = width - input_x - 1
        
        display_input = self.current_input
        if len(display_input) > input_width:
            # Scroll the input if it's too long
            start_pos = max(0, self.input_cursor - input_width + 5)
            display_input = display_input[start_pos:start_pos + input_width]
            cursor_pos = self.input_cursor - start_pos
        else:
            cursor_pos = self.input_cursor
        
        self.stdscr.addstr(input_y, input_x, display_input.ljust(input_width)[:input_width])
        
        # Position cursor
        if 0 <= cursor_pos < input_width:
            self.stdscr.move(input_y, input_x + cursor_pos)
        
        y += 3
        
        # Instructions
        instructions = [
            "Instructions:",
            "• Enter task description and press ENTER to submit",
            "• ESC to cancel and return to main view",
            "",
            "Examples:",
            "• Implement SEDD loss function",
            "• Debug Ray cluster configuration",
            "• Generate unit tests for validation",
            "• Analyze performance bottlenecks"
        ]
        
        for instruction in instructions:
            if y >= height - 3:
                break
            self.stdscr.addstr(y, 0, instruction[:width-1])
            y += 1
    
    def _draw_logs_view(self):
        """Draw logs view."""
        height, width = self.stdscr.getmaxyx()
        y = 3
        
        self.stdscr.addstr(y, 0, "📜 System Logs (Press 'q' to return):")
        y += 2
        
        # Show logs with scrolling
        display_logs = self.logs[self.scroll_offset:]
        max_logs = height - y - 3
        
        for i, log in enumerate(display_logs[:max_logs]):
            color = self._get_log_color(log.level)
            timestamp = log.timestamp.strftime("%H:%M:%S")
            log_text = f"{timestamp} [{log.level:5}] {log.message}"
            
            self.stdscr.attron(curses.color_pair(color))
            self.stdscr.addstr(y + i, 0, log_text[:width-1])
            self.stdscr.attroff(curses.color_pair(color))
        
        # Scroll indicator
        if len(self.logs) > max_logs:
            scroll_text = f"(Showing {self.scroll_offset + 1}-{min(len(self.logs), self.scroll_offset + max_logs)} of {len(self.logs)})"
            self.stdscr.addstr(height - 3, 0, scroll_text)
    
    def _draw_reasoning_view(self):
        """Draw reasoning view showing current and recent ReACT traces."""
        height, width = self.stdscr.getmaxyx()
        y = 3
        
        self.stdscr.addstr(y, 0, "🧠 ReACT Reasoning Trace (Press 'q' to return):")
        y += 2
        
        # Current reasoning trace
        if self.current_reasoning_task_id and self.current_reasoning_trace:
            self.stdscr.addstr(y, 0, f"Current Task: {self.current_reasoning_task_id}")
            y += 1
            self.stdscr.addstr(y, 0, "─" * min(40, width-1))
            y += 1
            
            # Show reasoning steps with scrolling
            display_traces = self.current_reasoning_trace[self.scroll_offset:]
            max_traces = height - y - 5
            
            for i, trace in enumerate(display_traces[:max_traces]):
                if y >= height - 3:
                    break
                
                # Step header
                timestamp = trace.timestamp.strftime("%H:%M:%S")
                step_header = f"{len(self.current_reasoning_trace) - len(display_traces) + i + 1}. {trace.step_type.value} [{timestamp}]"
                
                # Color by step type
                color = {
                    ReACTStep.THOUGHT: 4,      # Cyan
                    ReACTStep.ACTION: 3,       # Yellow  
                    ReACTStep.OBSERVATION: 1,  # Green
                    ReACTStep.REFLECTION: 5,   # Magenta
                    ReACTStep.FINAL_ANSWER: 2  # Red
                }.get(trace.step_type, 4)
                
                self.stdscr.attron(curses.color_pair(color))
                self.stdscr.addstr(y, 0, step_header[:width-1])
                self.stdscr.attroff(curses.color_pair(color))
                y += 1
                
                # Step content (wrapped)
                content_lines = trace.content.strip().split('\n')
                for line in content_lines[:3]:  # Limit to 3 lines per step
                    if y >= height - 3:
                        break
                    display_line = f"   {line}"
                    self.stdscr.addstr(y, 0, display_line[:width-1])
                    y += 1
                
                y += 1  # Space between steps
        
        else:
            # Show recent completed reasoning traces
            recent_tasks = [(k, v) for k, v in self.active_tasks.items() 
                          if v['status'] in ['completed', 'failed'] and 'reasoning_trace' in v]
            
            if recent_tasks:
                recent_tasks.sort(key=lambda x: x[1].get('end_time', datetime.min), reverse=True)
                
                self.stdscr.addstr(y, 0, "Recent Completed Tasks:")
                y += 1
                
                for task_id, task_data in recent_tasks[:3]:  # Show last 3 completed
                    if y >= height - 3:
                        break
                    
                    task_summary = f"{task_id}: {task_data['description'][:30]}..."
                    status_color = 1 if task_data['status'] == 'completed' else 2
                    
                    self.stdscr.attron(curses.color_pair(status_color))
                    self.stdscr.addstr(y, 0, task_summary[:width-1])
                    self.stdscr.attroff(curses.color_pair(status_color))
                    y += 1
                    
                    # Show key reasoning steps
                    reasoning_trace = task_data.get('reasoning_trace', [])
                    if reasoning_trace:
                        key_steps = [t for t in reasoning_trace 
                                   if t.step_type in [ReACTStep.THOUGHT, ReACTStep.FINAL_ANSWER]]
                        
                        for step in key_steps[:2]:  # Show first thought and final answer
                            if y >= height - 3:
                                break
                            step_text = f"   {step.step_type.value}: {step.content[:50]}..."
                            self.stdscr.addstr(y, 0, step_text[:width-1])
                            y += 1
                    
                    y += 1
            else:
                self.stdscr.addstr(y, 0, "No reasoning traces available.")
                y += 1
                self.stdscr.addstr(y, 0, "Submit a task to see ReACT reasoning in action!")
        
        # Scroll indicator for current reasoning
        if self.current_reasoning_trace and len(self.current_reasoning_trace) > height - 10:
            scroll_text = f"(Showing {self.scroll_offset + 1}-{min(len(self.current_reasoning_trace), self.scroll_offset + height - 10)} of {len(self.current_reasoning_trace)} steps, ↑/↓ to scroll)"
            self.stdscr.addstr(height - 3, 0, scroll_text[:width-1])
    
    def _draw_help_view(self):
        """Draw help view."""
        height, width = self.stdscr.getmaxyx()
        y = 3
        
        help_text = [
            "🔗 Help - Keyboard Commands:",
            "",
            "Main View:",
            "  t - Enter task input mode",
            "  l - View system logs",
            "  n - View ReACT reasoning trace",
            "  c - Service configuration (coming soon)",
            "  r - Refresh service health status",
            "  m - Show memory statistics",
            "  h - Show this help",
            "  q - Quit application",
            "",
            "Task Input Mode:",
            "  ENTER - Submit task",
            "  ESC - Cancel and return to main",
            "  Arrow keys - Navigate cursor",
            "",
            "Logs View:",
            "  ↑/↓ - Scroll through logs",
            "  q - Return to main view",
            "",
            "Reasoning View:",
            "  ↑/↓ - Scroll through reasoning steps",
            "  q - Return to main view",
            "",
            "About:",
            "This TUI provides real-time interaction with the hybrid",
            "MCP agent system. Tasks are automatically routed to the",
            "optimal service (Claude Code or local Ollama models)",
            "with intelligent fallback on failures.",
            "",
            "The system learns from successes and failures to",
            "improve service selection over time."
        ]
        
        for line in help_text:
            if y >= height - 3:
                break
            self.stdscr.addstr(y, 0, line[:width-1])
            y += 1
    
    def _draw_footer(self):
        """Draw the footer."""
        height, width = self.stdscr.getmaxyx()
        
        if self.mode == UIMode.MAIN:
            footer = "Commands: [t]ask [l]ogs [n]reasoNing [h]elp [r]efresh [m]emory [q]uit"
        elif self.mode == UIMode.TASK_INPUT:
            footer = "ENTER=Submit ESC=Cancel"
        elif self.mode == UIMode.LOGS:
            footer = "↑/↓=Scroll [q]=Return"
        elif self.mode == UIMode.REASONING:
            footer = "↑/↓=Scroll [q]=Return"
        else:
            footer = "[q]=Return to main"
        
        self.stdscr.attron(curses.color_pair(6))
        self.stdscr.addstr(height - 1, 0, footer.ljust(width)[:width])
        self.stdscr.attroff(curses.color_pair(6))
    
    def _get_health_color(self, health: str) -> int:
        """Get color for health status."""
        return {
            'healthy': 1,    # Green
            'degraded': 3,   # Yellow
            'unhealthy': 2,  # Red
            'unknown': 4     # Cyan
        }.get(health, 4)
    
    def _get_health_icon(self, health: str) -> str:
        """Get icon for health status."""
        return {
            'healthy': '🟢',
            'degraded': '🟡',
            'unhealthy': '🔴',
            'unknown': '⚪'
        }.get(health, '⚪')
    
    def _get_log_color(self, level: str) -> int:
        """Get color for log level."""
        return {
            'ERROR': 2,    # Red
            'WARNING': 3,  # Yellow
            'INFO': 4,     # Cyan
            'DEBUG': 4     # Cyan
        }.get(level, 4)


async def main():
    """Main entry point."""
    tui = InteractiveTUI()
    
    def run_tui(stdscr):
        return asyncio.run(tui.run(stdscr))
    
    try:
        curses.wrapper(run_tui)
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    asyncio.run(main())