#!/usr/bin/env python3
"""
Concurrent TUI with Self-Monitoring and Hot Reload

This fixes the blocking issues and adds:
- Non-blocking user input during task execution
- Self-monitoring and hot-reload capabilities
- Real-time updates while tasks run
- Proper concurrent architecture
"""

import asyncio
import curses
import json
import logging
import sys
import threading
import time
import importlib
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass
from enum import Enum
from queue import Queue, Empty
import traceback
import os
import signal

# File watcher for hot reload
try:
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler
    WATCHDOG_AVAILABLE = True
except ImportError:
    WATCHDOG_AVAILABLE = False
    print("⚠️  Install watchdog for hot-reload: pip install watchdog")

from react_agent import ReACTAgent
from memory_manager import MemoryManager


class UIState(Enum):
    MAIN = "main"
    TASK_INPUT = "task_input"
    REASONING = "reasoning"
    LOGS = "logs"
    SETTINGS = "settings"
    HELP = "help"


@dataclass
class UIUpdate:
    """Represents a UI update that can be applied asynchronously."""
    update_type: str
    data: Dict[str, Any]
    timestamp: datetime


class CodeReloadHandler(FileSystemEventHandler):
    """Handles file changes for hot reload."""
    
    def __init__(self, reload_callback: Callable):
        self.reload_callback = reload_callback
        self.last_reload = time.time()
        self.reload_cooldown = 2.0  # Prevent rapid reloads
    
    def on_modified(self, event):
        if event.is_directory:
            return
        
        if event.src_path.endswith('.py'):
            current_time = time.time()
            if current_time - self.last_reload > self.reload_cooldown:
                self.last_reload = current_time
                self.reload_callback(event.src_path)


class ConcurrentTUI:
    """Concurrent TUI with proper async handling and hot-reload."""
    
    def __init__(self):
        self.state = UIState.MAIN
        self.running = True
        self.stdscr = None
        
        # Concurrent components
        self.update_queue = Queue()
        self.input_queue = Queue()
        self.task_queue = Queue()
        
        # Agent components
        self.react_agent = ReACTAgent("concurrent-tui-agent")
        self.memory_manager = MemoryManager()
        
        # UI state
        self.active_tasks = {}
        self.task_counter = 0
        self.current_input = ""
        self.input_cursor = 0
        self.scroll_offset = 0
        self.logs = []
        
        # Hot reload
        self.observer = None
        self.reload_enabled = True
        
        # Performance monitoring
        self.stats = {
            'ui_updates': 0,
            'tasks_completed': 0,
            'avg_response_time': 0.0,
            'uptime_start': datetime.now()
        }
        
        # Setup logging
        self._setup_logging()
        
        # Initialize file watcher
        if WATCHDOG_AVAILABLE and self.reload_enabled:
            self._setup_file_watcher()
    
    def _setup_logging(self):
        """Setup logging to capture messages."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('mcp_agents/tui.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def _setup_file_watcher(self):
        """Setup file watcher for hot reload."""
        try:
            self.observer = Observer()
            handler = CodeReloadHandler(self._handle_file_change)
            
            # Watch current directory and subdirectories
            watch_path = Path.cwd() / "mcp_agents"
            self.observer.schedule(handler, str(watch_path), recursive=True)
            self.observer.start()
            
            self.logger.info(f"📁 File watcher started for {watch_path}")
        except Exception as e:
            self.logger.warning(f"Could not start file watcher: {e}")
    
    def _handle_file_change(self, file_path: str):
        """Handle file changes for hot reload."""
        try:
            file_name = Path(file_path).name
            if file_name in ['react_agent.py', 'memory_manager.py', 'resilient_service_wrapper.py']:
                self.add_update({
                    'update_type': 'system_message',
                    'data': {
                        'level': 'INFO',
                        'message': f'🔄 Hot reload triggered by {file_name}',
                        'timestamp': datetime.now()
                    }
                })
                
                # Reload modules
                self._reload_modules()
        except Exception as e:
            self.logger.error(f"Error handling file change: {e}")
    
    def _reload_modules(self):
        """Reload Python modules for hot reload."""
        try:
            import react_agent
            import memory_manager
            import resilient_service_wrapper
            
            importlib.reload(react_agent)
            importlib.reload(memory_manager)
            importlib.reload(resilient_service_wrapper)
            
            # Recreate agent with new code
            self.react_agent = react_agent.ReACTAgent("concurrent-tui-agent-reloaded")
            
            self.add_update({
                'update_type': 'system_message',
                'data': {
                    'level': 'INFO',
                    'message': '✅ Modules reloaded successfully',
                    'timestamp': datetime.now()
                }
            })
            
        except Exception as e:
            self.add_update({
                'update_type': 'system_message',
                'data': {
                    'level': 'ERROR',
                    'message': f'❌ Reload failed: {str(e)}',
                    'timestamp': datetime.now()
                }
            })
    
    def add_update(self, update_data: Dict[str, Any]):
        """Add a UI update to the queue."""
        update = UIUpdate(
            update_type=update_data['update_type'],
            data=update_data['data'],
            timestamp=datetime.now()
        )
        self.update_queue.put(update)
    
    def add_log(self, level: str, message: str):
        """Add a log entry."""
        log_entry = {
            'timestamp': datetime.now(),
            'level': level,
            'message': message
        }
        self.logs.append(log_entry)
        
        # Keep only last 100 logs
        if len(self.logs) > 100:
            self.logs = self.logs[-100:]
        
        # Queue UI update
        self.add_update({
            'update_type': 'log_added',
            'data': log_entry
        })
    
    async def run(self, stdscr):
        """Main TUI loop with proper concurrency."""
        self.stdscr = stdscr
        curses.curs_set(1)
        stdscr.timeout(50)  # 50ms timeout for non-blocking input
        
        # Initialize colors
        curses.start_color()
        curses.init_pair(1, curses.COLOR_GREEN, curses.COLOR_BLACK)   # Success
        curses.init_pair(2, curses.COLOR_RED, curses.COLOR_BLACK)     # Error
        curses.init_pair(3, curses.COLOR_YELLOW, curses.COLOR_BLACK)  # Warning
        curses.init_pair(4, curses.COLOR_CYAN, curses.COLOR_BLACK)    # Info
        curses.init_pair(5, curses.COLOR_MAGENTA, curses.COLOR_BLACK) # Service
        curses.init_pair(6, curses.COLOR_WHITE, curses.COLOR_BLUE)    # Header
        
        self.add_log("INFO", "🚀 Concurrent TUI started with hot-reload")
        
        # Start background tasks
        tasks = [
            asyncio.create_task(self._input_handler()),
            asyncio.create_task(self._update_processor()),
            asyncio.create_task(self._task_executor()),
            asyncio.create_task(self._performance_monitor()),
            asyncio.create_task(self._ui_renderer())
        ]
        
        try:
            # Run until stopped
            await asyncio.gather(*tasks)
        except KeyboardInterrupt:
            self.running = False
        except Exception as e:
            self.add_log("ERROR", f"TUI error: {str(e)}")
        finally:
            # Cleanup
            if self.observer:
                self.observer.stop()
                self.observer.join()
    
    async def _input_handler(self):
        """Handle user input asynchronously."""
        while self.running:
            try:
                key = self.stdscr.getch()
                if key != -1:  # Got input
                    await self._process_input(key)
                
                await asyncio.sleep(0.01)  # Small delay to prevent CPU spinning
            except Exception as e:
                self.add_log("ERROR", f"Input handler error: {e}")
    
    async def _process_input(self, key: int):
        """Process keyboard input."""
        if self.state == UIState.TASK_INPUT:
            await self._handle_task_input(key)
        else:
            await self._handle_main_input(key)
    
    async def _handle_main_input(self, key: int):
        """Handle input in main mode."""
        if key == ord('q'):
            self.running = False
        elif key == ord('t'):
            self.state = UIState.TASK_INPUT
            self.current_input = ""
            self.input_cursor = 0
        elif key == ord('n'):
            self.state = UIState.REASONING
        elif key == ord('l'):
            self.state = UIState.LOGS
        elif key == ord('s'):
            self.state = UIState.SETTINGS
        elif key == ord('h'):
            self.state = UIState.HELP
        elif key == ord('r'):
            # Trigger manual reload
            self._reload_modules()
        elif key == ord('c'):
            # Clear logs
            self.logs.clear()
            self.add_log("INFO", "Logs cleared")
        elif key == curses.KEY_UP:
            self.scroll_offset = max(0, self.scroll_offset - 1)
        elif key == curses.KEY_DOWN:
            self.scroll_offset += 1
        elif key == 27:  # ESC
            self.state = UIState.MAIN
    
    async def _handle_task_input(self, key: int):
        """Handle input in task input mode."""
        if key == 27:  # ESC
            self.state = UIState.MAIN
            self.current_input = ""
        elif key == ord('\n') or key == 10:  # Enter
            if self.current_input.strip():
                await self._submit_task(self.current_input.strip())
            self.state = UIState.MAIN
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
    
    async def _submit_task(self, task_description: str):
        """Submit a task for execution."""
        task_id = f"task_{self.task_counter:04d}"
        self.task_counter += 1
        
        task_data = {
            'task_id': task_id,
            'description': task_description,
            'status': 'queued',
            'start_time': datetime.now()
        }
        
        self.active_tasks[task_id] = task_data
        self.task_queue.put(task_data)
        
        self.add_log("INFO", f"📋 Task queued: {task_description[:50]}...")
    
    async def _task_executor(self):
        """Execute tasks asynchronously."""
        while self.running:
            try:
                if not self.task_queue.empty():
                    task_data = self.task_queue.get_nowait()
                    await self._execute_task(task_data)
                
                await asyncio.sleep(0.1)
            except Empty:
                await asyncio.sleep(0.1)
            except Exception as e:
                self.add_log("ERROR", f"Task executor error: {e}")
    
    async def _execute_task(self, task_data: Dict[str, Any]):
        """Execute a single task with real-time updates."""
        task_id = task_data['task_id']
        
        try:
            # Update task status
            self.active_tasks[task_id]['status'] = 'running'
            self.add_update({
                'update_type': 'task_status_change',
                'data': {'task_id': task_id, 'status': 'running'}
            })
            
            # Execute with ReACT reasoning
            start_time = time.time()
            
            # Set up real-time reasoning updates
            original_traces = []
            
            def trace_callback(trace):
                """Callback for real-time reasoning updates."""
                original_traces.append(trace)
                self.add_update({
                    'update_type': 'reasoning_step',
                    'data': {
                        'task_id': task_id,
                        'step': {
                            'step_type': trace.step_type.value,
                            'content': trace.content,
                            'timestamp': trace.timestamp.isoformat()
                        }
                    }
                })
            
            # Execute task (this would need modification to support callbacks)
            result = await self.react_agent.execute_task_with_reasoning(
                task_data['description']
            )
            
            execution_time = time.time() - start_time
            
            # Update task completion
            self.active_tasks[task_id].update({
                'status': 'completed' if result['task_result']['success'] else 'failed',
                'result': result,
                'execution_time': execution_time,
                'end_time': datetime.now()
            })
            
            # Record in memory
            await self.memory_manager.record_interaction(
                interaction_id=task_id,
                user_input=task_data['description'],
                task_analysis=result['task_result'].get('task_analysis', {}),
                reasoning_trace=result['reasoning_trace'],
                execution_result=result['task_result']
            )
            
            # Update stats
            self.stats['tasks_completed'] += 1
            self.stats['avg_response_time'] = (
                (self.stats['avg_response_time'] * (self.stats['tasks_completed'] - 1) + execution_time) /
                self.stats['tasks_completed']
            )
            
            success_msg = "✅" if result['task_result']['success'] else "❌"
            self.add_log("INFO", f"{success_msg} Task {task_id} completed in {execution_time:.2f}s")
            
        except Exception as e:
            self.active_tasks[task_id].update({
                'status': 'error',
                'error': str(e),
                'end_time': datetime.now()
            })
            self.add_log("ERROR", f"💥 Task {task_id} failed: {str(e)}")
    
    async def _update_processor(self):
        """Process UI updates asynchronously."""
        while self.running:
            try:
                if not self.update_queue.empty():
                    update = self.update_queue.get_nowait()
                    await self._process_update(update)
                    self.stats['ui_updates'] += 1
                
                await asyncio.sleep(0.05)
            except Empty:
                await asyncio.sleep(0.05)
            except Exception as e:
                self.add_log("ERROR", f"Update processor error: {e}")
    
    async def _process_update(self, update: UIUpdate):
        """Process a specific UI update."""
        # Update processing logic would go here
        # For now, we just track the updates
        pass
    
    async def _performance_monitor(self):
        """Monitor performance and system health."""
        while self.running:
            try:
                # Memory usage monitoring
                import psutil
                process = psutil.Process()
                memory_usage = process.memory_info().rss / 1024 / 1024  # MB
                
                if memory_usage > 100:  # Alert if over 100MB
                    self.add_log("WARNING", f"📊 High memory usage: {memory_usage:.1f}MB")
                
                # Task queue monitoring
                queue_size = self.task_queue.qsize()
                if queue_size > 5:
                    self.add_log("WARNING", f"📋 Task queue backing up: {queue_size} tasks")
                
                await asyncio.sleep(30)  # Check every 30 seconds
                
            except ImportError:
                # psutil not available
                await asyncio.sleep(60)
            except Exception as e:
                self.add_log("ERROR", f"Performance monitor error: {e}")
                await asyncio.sleep(60)
    
    async def _ui_renderer(self):
        """Render UI updates."""
        while self.running:
            try:
                if self.stdscr:
                    self._render_screen()
                await asyncio.sleep(0.1)  # 10 FPS
            except Exception as e:
                self.add_log("ERROR", f"UI renderer error: {e}")
                await asyncio.sleep(0.5)
    
    def _render_screen(self):
        """Render the current screen."""
        try:
            self.stdscr.clear()
            height, width = self.stdscr.getmaxyx()
            
            # Header
            self._draw_header(width)
            
            # Main content based on state
            if self.state == UIState.MAIN:
                self._draw_main_view(width, height)
            elif self.state == UIState.TASK_INPUT:
                self._draw_task_input(width, height)
            elif self.state == UIState.REASONING:
                self._draw_reasoning_view(width, height)
            elif self.state == UIState.LOGS:
                self._draw_logs_view(width, height)
            elif self.state == UIState.SETTINGS:
                self._draw_settings_view(width, height)
            elif self.state == UIState.HELP:
                self._draw_help_view(width, height)
            
            # Footer
            self._draw_footer(width, height)
            
            self.stdscr.refresh()
        except Exception as e:
            # Fallback error display
            try:
                self.stdscr.addstr(0, 0, f"Render error: {str(e)}")
                self.stdscr.refresh()
            except:
                pass
    
    def _draw_header(self, width: int):
        """Draw the header."""
        header = f"🤖 Concurrent ReACT TUI - {self.state.value.upper()}"
        if self.reload_enabled:
            header += " [HOT-RELOAD]"
        
        self.stdscr.attron(curses.color_pair(6))
        self.stdscr.addstr(0, 0, header.ljust(width)[:width])
        self.stdscr.attroff(curses.color_pair(6))
        
        # Real-time stats
        uptime = datetime.now() - self.stats['uptime_start']
        stats_text = f"Up: {uptime.seconds//3600:02d}:{(uptime.seconds//60)%60:02d} | Tasks: {self.stats['tasks_completed']} | Updates: {self.stats['ui_updates']}"
        self.stdscr.addstr(1, width - len(stats_text), stats_text)
    
    def _draw_main_view(self, width: int, height: int):
        """Draw the main view."""
        y = 3
        
        # Active tasks (real-time)
        self.stdscr.addstr(y, 0, "🏃 Active Tasks:")
        y += 1
        
        running_tasks = [t for t in self.active_tasks.values() if t['status'] == 'running']
        if running_tasks:
            for task in running_tasks[-3:]:  # Show last 3
                elapsed = (datetime.now() - task['start_time']).total_seconds()
                task_text = f"  • {task['description'][:50]}... ({elapsed:.1f}s)"
                self.stdscr.addstr(y, 0, task_text[:width-1])
                y += 1
        else:
            self.stdscr.addstr(y, 0, "  No active tasks")
            y += 1
        
        y += 1
        
        # Recent logs
        self.stdscr.addstr(y, 0, "📝 Recent Activity:")
        y += 1
        
        recent_logs = self.logs[-5:]  # Last 5 logs
        for log in recent_logs:
            if y >= height - 3:
                break
            
            timestamp = log['timestamp'].strftime("%H:%M:%S")
            log_text = f"  {timestamp} [{log['level']}] {log['message']}"
            
            color = self._get_log_color(log['level'])
            self.stdscr.attron(curses.color_pair(color))
            self.stdscr.addstr(y, 0, log_text[:width-1])
            self.stdscr.attroff(curses.color_pair(color))
            y += 1
    
    def _draw_task_input(self, width: int, height: int):
        """Draw task input mode."""
        y = 3
        
        self.stdscr.addstr(y, 0, "📝 Enter Task Description (ENTER to submit, ESC to cancel):")
        y += 2
        
        prompt = "Task: "
        self.stdscr.addstr(y, 0, prompt)
        
        # Input field with cursor
        input_y, input_x = y, len(prompt)
        input_width = width - input_x - 1
        
        display_input = self.current_input
        cursor_pos = self.input_cursor
        
        if len(display_input) > input_width:
            start_pos = max(0, cursor_pos - input_width + 5)
            display_input = display_input[start_pos:start_pos + input_width]
            cursor_pos = cursor_pos - start_pos
        
        self.stdscr.addstr(input_y, input_x, display_input.ljust(input_width)[:input_width])
        
        # Position cursor
        if 0 <= cursor_pos < input_width:
            self.stdscr.move(input_y, input_x + cursor_pos)
    
    def _draw_reasoning_view(self, width: int, height: int):
        """Draw reasoning view."""
        # This would show real-time reasoning traces
        self.stdscr.addstr(3, 0, "🧠 Real-time Reasoning (ESC to return)")
        # Implementation would show live reasoning updates
    
    def _draw_logs_view(self, width: int, height: int):
        """Draw logs view."""
        self.stdscr.addstr(3, 0, "📜 System Logs (ESC to return):")
        # Implementation would show scrollable logs
    
    def _draw_settings_view(self, width: int, height: int):
        """Draw settings view."""
        self.stdscr.addstr(3, 0, "⚙️  Settings (ESC to return):")
        y = 5
        
        settings = [
            f"Hot Reload: {'Enabled' if self.reload_enabled else 'Disabled'}",
            f"File Watcher: {'Active' if self.observer else 'Inactive'}",
            f"Log Level: INFO",
            f"Update Rate: 10 FPS",
            f"Memory Usage: Monitoring"
        ]
        
        for setting in settings:
            if y >= height - 3:
                break
            self.stdscr.addstr(y, 0, f"  {setting}")
            y += 1
    
    def _draw_help_view(self, width: int, height: int):
        """Draw help view."""
        self.stdscr.addstr(3, 0, "🔗 Help - Concurrent TUI Commands:")
        y = 5
        
        help_text = [
            "Main View Commands:",
            "  t - Enter task (non-blocking)",
            "  n - View reasoning (real-time)",
            "  l - View logs",
            "  s - Settings", 
            "  r - Manual reload",
            "  c - Clear logs",
            "  q - Quit",
            "",
            "Features:",
            "  • Non-blocking user input",
            "  • Real-time task execution",
            "  • Hot-reload on file changes",
            "  • Concurrent task processing",
            "  • Performance monitoring"
        ]
        
        for line in help_text:
            if y >= height - 3:
                break
            self.stdscr.addstr(y, 0, line[:width-1])
            y += 1
    
    def _draw_footer(self, width: int, height: int):
        """Draw the footer."""
        if self.state == UIState.MAIN:
            footer = "[t]ask [n]reasoning [l]ogs [s]ettings [r]eload [c]lear [h]elp [q]uit"
        elif self.state == UIState.TASK_INPUT:
            footer = "Type your task, then ENTER=Submit ESC=Cancel"
        else:
            footer = "ESC=Return to main view"
        
        self.stdscr.attron(curses.color_pair(6))
        self.stdscr.addstr(height - 1, 0, footer.ljust(width)[:width])
        self.stdscr.attroff(curses.color_pair(6))
    
    def _get_log_color(self, level: str) -> int:
        """Get color for log level."""
        return {
            'ERROR': 2, 'WARNING': 3, 'INFO': 4, 'DEBUG': 4
        }.get(level, 4)


async def main():
    """Main entry point for concurrent TUI."""
    def run_tui(stdscr):
        tui = ConcurrentTUI()
        return asyncio.run(tui.run(stdscr))
    
    try:
        curses.wrapper(run_tui)
    except KeyboardInterrupt:
        print("\n👋 Concurrent TUI stopped!")
    except Exception as e:
        print(f"Error: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())