#!/usr/bin/env python3
"""
Interactive Reasoning Trace Viewer

Provides an expandable/collapsible view of the ReACT agent's reasoning process,
allowing users to drill down into specific steps and see full prompts/responses.
"""

import asyncio
import curses
import json
from datetime import datetime
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from enum import Enum

from react_agent import ReACTAgent, ReACTStep, ReACTTrace


class ViewMode(Enum):
    COLLAPSED = "collapsed"
    EXPANDED = "expanded"
    FULL = "full"


@dataclass
class TraceNode:
    """Represents a node in the reasoning trace tree."""
    trace: ReACTTrace
    index: int
    expanded: bool = False
    view_mode: ViewMode = ViewMode.COLLAPSED
    children: List['TraceNode'] = None
    
    def __post_init__(self):
        if self.children is None:
            self.children = []


class InteractiveReasoningViewer:
    """Interactive viewer for ReACT reasoning traces."""
    
    def __init__(self, reasoning_traces: List[ReACTTrace]):
        self.traces = reasoning_traces
        self.nodes = self._build_nodes()
        self.current_index = 0
        self.scroll_offset = 0
        self.screen_height = 24
        self.screen_width = 80
        
    def _build_nodes(self) -> List[TraceNode]:
        """Build hierarchical node structure with iterations as parents."""
        nodes = []
        current_iteration = None
        iteration_count = 0
        
        for i, trace in enumerate(self.traces):
            # Check if this starts a new iteration
            if trace.step_type == ReACTStep.THOUGHT and 'ITERATION' in trace.content:
                iteration_count += 1
                # Create iteration parent node
                iteration_trace = ReACTTrace(
                    step_type=ReACTStep.THOUGHT,
                    content=f"🔄 ITERATION {iteration_count}",
                    timestamp=trace.timestamp,
                    metadata={'is_iteration_header': True, 'iteration_num': iteration_count}
                )
                current_iteration = TraceNode(trace=iteration_trace, index=len(nodes))
                nodes.append(current_iteration)
            
            # Create regular node
            node = TraceNode(trace=trace, index=i)
            
            # Add as child to current iteration if we're in one
            if current_iteration and not (trace.step_type == ReACTStep.THOUGHT and 'ITERATION' in trace.content):
                current_iteration.children.append(node)
            else:
                # Top-level node (pre-iteration or iteration header)
                if not (trace.step_type == ReACTStep.THOUGHT and 'ITERATION' in trace.content):
                    nodes.append(node)
        
        return nodes
    
    def run(self, stdscr):
        """Main interactive loop."""
        curses.curs_set(0)  # Hide cursor
        stdscr.timeout(100)  # Non-blocking input
        
        # Colors
        curses.start_color()
        curses.init_pair(1, curses.COLOR_GREEN, curses.COLOR_BLACK)   # Success
        curses.init_pair(2, curses.COLOR_RED, curses.COLOR_BLACK)     # Error
        curses.init_pair(3, curses.COLOR_YELLOW, curses.COLOR_BLACK)  # Warning
        curses.init_pair(4, curses.COLOR_CYAN, curses.COLOR_BLACK)    # Info
        curses.init_pair(5, curses.COLOR_MAGENTA, curses.COLOR_BLACK) # Highlight
        curses.init_pair(6, curses.COLOR_WHITE, curses.COLOR_BLUE)    # Header
        
        while True:
            self.screen_height, self.screen_width = stdscr.getmaxyx()
            
            # Clear and draw
            stdscr.clear()
            self._draw_header(stdscr)
            self._draw_trace_list(stdscr)
            self._draw_footer(stdscr)
            stdscr.refresh()
            
            # Handle input
            key = stdscr.getch()
            if key == ord('q'):
                break
            elif key == curses.KEY_UP:
                self.current_index = max(0, self.current_index - 1)
                self._ensure_visible()
            elif key == curses.KEY_DOWN:
                self.current_index = min(len(self.nodes) - 1, self.current_index + 1)
                self._ensure_visible()
            elif key == ord(' ') or key == ord('\n'):
                # Toggle expand/collapse
                if self.current_index < len(self.nodes):
                    node = self.nodes[self.current_index]
                    if node.view_mode == ViewMode.COLLAPSED:
                        node.view_mode = ViewMode.EXPANDED
                    elif node.view_mode == ViewMode.EXPANDED:
                        node.view_mode = ViewMode.FULL
                    else:
                        node.view_mode = ViewMode.COLLAPSED
            elif key == ord('e'):
                # Expand all
                for node in self.nodes:
                    node.view_mode = ViewMode.EXPANDED
            elif key == ord('c'):
                # Collapse all
                for node in self.nodes:
                    node.view_mode = ViewMode.COLLAPSED
            elif key == ord('f'):
                # Toggle full view for current
                if self.current_index < len(self.nodes):
                    node = self.nodes[self.current_index]
                    node.view_mode = ViewMode.FULL if node.view_mode != ViewMode.FULL else ViewMode.EXPANDED
            elif key == curses.KEY_PPAGE:  # Page up
                self.scroll_offset = max(0, self.scroll_offset - 10)
            elif key == curses.KEY_NPAGE:  # Page down
                self.scroll_offset += 10
    
    def _ensure_visible(self):
        """Ensure current item is visible."""
        visible_height = self.screen_height - 6  # Header + footer
        if self.current_index < self.scroll_offset:
            self.scroll_offset = self.current_index
        elif self.current_index >= self.scroll_offset + visible_height:
            self.scroll_offset = self.current_index - visible_height + 1
    
    def _draw_header(self, stdscr):
        """Draw the header."""
        header = "🧠 Interactive ReACT Reasoning Viewer"
        stdscr.attron(curses.color_pair(6))
        stdscr.addstr(0, 0, header.ljust(self.screen_width))
        stdscr.attroff(curses.color_pair(6))
        
        # Stats
        stats = f"Steps: {len(self.nodes)} | Current: {self.current_index + 1}"
        stdscr.addstr(1, self.screen_width - len(stats) - 1, stats)
    
    def _draw_trace_list(self, stdscr):
        """Draw the trace list with hierarchy."""
        y = 3
        visible_height = self.screen_height - 6
        node_index = 0
        
        # Flatten nodes for display based on expansion state
        display_nodes = []
        for node in self.nodes:
            display_nodes.append((node, 0))  # (node, indent_level)
            
            # If this is an iteration header and it's expanded, show children
            if node.trace.metadata and node.trace.metadata.get('is_iteration_header'):
                if node.view_mode != ViewMode.COLLAPSED:
                    for child in node.children:
                        display_nodes.append((child, 1))
        
        # Draw visible nodes
        for i in range(self.scroll_offset, min(len(display_nodes), self.scroll_offset + visible_height)):
            if y >= self.screen_height - 2:
                break
            
            node, indent_level = display_nodes[i]
            is_current = i == self.current_index
            
            # Draw based on view mode
            lines_used = self._draw_node(stdscr, y, node, is_current, indent_level)
            y += lines_used
    
    def _draw_node(self, stdscr, y: int, node: TraceNode, is_current: bool, indent_level: int = 0) -> int:
        """Draw a single node and return lines used."""
        trace = node.trace
        lines_used = 0
        indent = "  " * indent_level
        
        # Step emoji
        step_emoji = {
            'Thought': '💭',
            'Action': '⚡',
            'Observation': '👁️',
            'Reflection': '🤔',
            'Final Answer': '🎯'
        }.get(trace.step_type.value, '❓')
        
        # View mode indicator
        mode_indicator = {
            ViewMode.COLLAPSED: '▶',
            ViewMode.EXPANDED: '▼',
            ViewMode.FULL: '▼▼'
        }.get(node.view_mode, '?')
        
        # Header line formatting
        if trace.metadata and trace.metadata.get('is_iteration_header'):
            # Special formatting for iteration headers
            iteration_num = trace.metadata.get('iteration_num', 0)
            child_count = len(node.children)
            header = f"{indent}{mode_indicator} 🔄 ITERATION {iteration_num} ({child_count} steps)"
            
            if is_current:
                stdscr.attron(curses.color_pair(3) | curses.A_BOLD)  # Yellow for iterations
            else:
                stdscr.attron(curses.color_pair(3))
        else:
            # Regular step formatting
            header = f"{indent}{mode_indicator if not indent else '  '} {node.index + 1}. {step_emoji} {trace.step_type.value} [{trace.timestamp.strftime('%H:%M:%S')}]"
            
            if is_current:
                stdscr.attron(curses.color_pair(5) | curses.A_BOLD)
        
        try:
            stdscr.addstr(y, 0, header[:self.screen_width - 1])
        except:
            pass
            
        if trace.metadata and trace.metadata.get('is_iteration_header'):
            stdscr.attroff(curses.color_pair(3) | curses.A_BOLD if is_current else curses.color_pair(3))
        elif is_current:
            stdscr.attroff(curses.color_pair(5) | curses.A_BOLD)
        
        lines_used += 1
        
        # Content based on view mode
        if node.view_mode != ViewMode.COLLAPSED:
            # For iteration headers, show summary instead of full content
            if trace.metadata and trace.metadata.get('is_iteration_header'):
                if node.view_mode == ViewMode.EXPANDED and node.children:
                    # Show summary of iteration
                    summary_lines = []
                    
                    # Count step types
                    step_counts = {}
                    for child in node.children:
                        step_type = child.trace.step_type.value
                        step_counts[step_type] = step_counts.get(step_type, 0) + 1
                    
                    summary_lines.append(f"{indent}  Summary of iteration {trace.metadata.get('iteration_num', 0)}:")
                    for step_type, count in step_counts.items():
                        summary_lines.append(f"{indent}    • {count} {step_type} steps")
                    
                    # Show action taken
                    for child in node.children:
                        if child.trace.step_type.value == 'Action' and 'approach:' in child.trace.content:
                            lines = child.trace.content.split('\n')
                            for line in lines:
                                if 'approach:' in line:
                                    summary_lines.append(f"{indent}    • Action: {line.strip()}")
                                    break
                    
                    for line in summary_lines:
                        if y + lines_used < self.screen_height - 2:
                            try:
                                stdscr.addstr(y + lines_used, 0, line[:self.screen_width - 1])
                            except:
                                pass
                            lines_used += 1
                    
                    # Note about children
                    if y + lines_used < self.screen_height - 2:
                        stdscr.addstr(y + lines_used, 0, f"{indent}  (Showing {len(node.children)} child steps below)")
                        lines_used += 1
            else:
                # Regular content display
                content_lines = trace.content.strip().split('\n')
            
                if node.view_mode == ViewMode.EXPANDED:
                    # Show limited content
                    max_lines = 10
                    if 'PROMPT BEING SENT' in trace.content:
                    # Show prompt section
                    prompt_start = None
                    prompt_end = None
                    for idx, line in enumerate(content_lines):
                        if 'PROMPT BEING SENT' in line:
                            prompt_start = idx
                        elif prompt_start is not None and '=' * 10 in line:
                            if prompt_end is None:
                                prompt_end = idx
                    
                    if prompt_start is not None:
                        preview_lines = content_lines[prompt_start:prompt_start + 5]
                        for line in preview_lines:
                            if y + lines_used < self.screen_height - 2:
                                try:
                                    stdscr.addstr(y + lines_used, 2, f"  {line[:self.screen_width - 4]}")
                                except:
                                    pass
                                lines_used += 1
                        if len(content_lines) > prompt_start + 5:
                            if y + lines_used < self.screen_height - 2:
                                stdscr.addstr(y + lines_used, 2, "  ... (press SPACE for full view)")
                                lines_used += 1
                
                elif 'RESPONSE RECEIVED' in trace.content:
                    # Show response section
                    response_start = None
                    for idx, line in enumerate(content_lines):
                        if 'RESPONSE RECEIVED' in line:
                            response_start = idx
                            break
                    
                    if response_start is not None:
                        preview_lines = content_lines[response_start:response_start + 8]
                        for line in preview_lines:
                            if y + lines_used < self.screen_height - 2:
                                try:
                                    stdscr.addstr(y + lines_used, 2, f"  {line[:self.screen_width - 4]}")
                                except:
                                    pass
                                lines_used += 1
                        if len(content_lines) > response_start + 8:
                            if y + lines_used < self.screen_height - 2:
                                stdscr.addstr(y + lines_used, 2, "  ... (press SPACE for full view)")
                                lines_used += 1
                else:
                    # Show first few lines
                    for line in content_lines[:max_lines]:
                        if y + lines_used < self.screen_height - 2:
                            try:
                                stdscr.addstr(y + lines_used, 2, f"  {line[:self.screen_width - 4]}")
                            except:
                                pass
                            lines_used += 1
                    
                    if len(content_lines) > max_lines:
                        if y + lines_used < self.screen_height - 2:
                            remaining = len(content_lines) - max_lines
                            stdscr.addstr(y + lines_used, 2, f"  ... ({remaining} more lines, press SPACE for full)")
                            lines_used += 1
            
            else:  # FULL mode
                # Show all content with scrolling
                for line in content_lines:
                    if y + lines_used < self.screen_height - 2:
                        try:
                            # Color code certain lines
                            if 'PROMPT BEING SENT' in line or 'RESPONSE RECEIVED' in line:
                                stdscr.attron(curses.color_pair(4))
                                stdscr.addstr(y + lines_used, 2, f"  {line[:self.screen_width - 4]}")
                                stdscr.attroff(curses.color_pair(4))
                            elif '✓' in line:
                                stdscr.attron(curses.color_pair(1))
                                stdscr.addstr(y + lines_used, 2, f"  {line[:self.screen_width - 4]}")
                                stdscr.attroff(curses.color_pair(1))
                            elif '✗' in line or 'error' in line.lower():
                                stdscr.attron(curses.color_pair(2))
                                stdscr.addstr(y + lines_used, 2, f"  {line[:self.screen_width - 4]}")
                                stdscr.attroff(curses.color_pair(2))
                            else:
                                stdscr.addstr(y + lines_used, 2, f"  {line[:self.screen_width - 4]}")
                        except:
                            pass
                        lines_used += 1
        
        # Add separator
        if y + lines_used < self.screen_height - 2:
            try:
                stdscr.addstr(y + lines_used, 0, "─" * min(70, self.screen_width - 1))
            except:
                pass
            lines_used += 1
        
        return lines_used
    
    def _draw_footer(self, stdscr):
        """Draw the footer with controls."""
        footer = "[↑↓] Navigate [SPACE] Expand/Collapse [F] Full View [E] Expand All [C] Collapse All [Q] Quit"
        stdscr.attron(curses.color_pair(6))
        try:
            stdscr.addstr(self.screen_height - 1, 0, footer[:self.screen_width])
        except:
            pass
        stdscr.attroff(curses.color_pair(6))


async def demo_interactive_viewer():
    """Demonstrate the interactive reasoning viewer."""
    print("🔄 Generating reasoning trace for interactive viewing...")
    
    # Create an agent and run a task
    agent = ReACTAgent("demo-viewer-agent")
    
    task = """Build a Python class that:
    1. Implements a priority queue
    2. Has error handling
    3. Includes unit tests
    4. Is fully documented"""
    
    result = await agent.execute_task_with_reasoning(task, max_iterations=3)
    
    print(f"\n✅ Generated {len(result['reasoning_trace'])} reasoning steps")
    print("\n🖥️  Launching interactive viewer...")
    print("Use arrow keys to navigate, SPACE to expand/collapse, Q to quit")
    
    # Launch interactive viewer
    viewer = InteractiveReasoningViewer(result['reasoning_trace'])
    
    try:
        curses.wrapper(viewer.run)
    except KeyboardInterrupt:
        pass
    
    print("\n👋 Interactive viewer closed")


if __name__ == "__main__":
    asyncio.run(demo_interactive_viewer())