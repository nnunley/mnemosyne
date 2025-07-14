#!/usr/bin/env python3
"""
Interactive Reasoning Trace Viewer v2

Provides an expandable/collapsible view of the ReACT agent's reasoning process,
with iterations as top-level expandable items.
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
    """Interactive viewer for ReACT reasoning traces with iteration grouping."""
    
    def __init__(self, reasoning_traces: List[ReACTTrace]):
        self.traces = reasoning_traces
        self.nodes = self._build_hierarchical_nodes()
        self.display_nodes = []
        self.current_index = 0
        self.scroll_offset = 0
        self.screen_height = 24
        self.screen_width = 80
        self._update_display_nodes()
        
    def _build_hierarchical_nodes(self) -> List[TraceNode]:
        """Build hierarchical node structure with iterations as parents."""
        nodes = []
        current_iteration = None
        iteration_count = 0
        
        # Pre-iteration steps
        pre_iteration_node = TraceNode(
            trace=ReACTTrace(
                step_type=ReACTStep.THOUGHT,
                content="📋 PRE-ITERATION SETUP",
                timestamp=self.traces[0].timestamp if self.traces else datetime.now(),
                metadata={'is_section_header': True, 'section': 'pre-iteration'}
            ),
            index=-1
        )
        nodes.append(pre_iteration_node)
        
        for i, trace in enumerate(self.traces):
            # Check if this starts a new iteration
            if trace.step_type == ReACTStep.THOUGHT and 'ITERATION' in trace.content and '🔄' in trace.content:
                # Extract iteration number
                import re
                match = re.search(r'ITERATION (\d+)', trace.content)
                if match:
                    iteration_count = int(match.group(1))
                    
                    # Create iteration parent node
                    iteration_trace = ReACTTrace(
                        step_type=ReACTStep.THOUGHT,
                        content=f"🔄 ITERATION {iteration_count}",
                        timestamp=trace.timestamp,
                        metadata={'is_iteration_header': True, 'iteration_num': iteration_count}
                    )
                    current_iteration = TraceNode(trace=iteration_trace, index=i)
                    nodes.append(current_iteration)
                    # Don't add the iteration thought as a child - it's redundant
                    continue
            
            # Create regular node
            node = TraceNode(trace=trace, index=i)
            
            # Add to appropriate parent
            if current_iteration and trace.step_type != ReACTStep.FINAL_ANSWER:
                current_iteration.children.append(node)
            elif trace.step_type == ReACTStep.FINAL_ANSWER:
                # Final answer is always top-level
                nodes.append(node)
            else:
                # Pre-iteration steps
                pre_iteration_node.children.append(node)
        
        # Remove pre-iteration section if empty
        if not pre_iteration_node.children:
            nodes = [n for n in nodes if n != pre_iteration_node]
        
        return nodes
    
    def _update_display_nodes(self):
        """Update the flat list of nodes to display based on expansion state."""
        self.display_nodes = []
        
        for node in self.nodes:
            self.display_nodes.append((node, 0))  # (node, indent_level)
            
            # If expanded, show children
            if node.view_mode != ViewMode.COLLAPSED:
                for child in node.children:
                    self.display_nodes.append((child, 1))
    
    def run(self, stdscr):
        """Main interactive loop."""
        curses.curs_set(0)  # Hide cursor
        stdscr.timeout(100)  # Non-blocking input
        
        # Colors
        curses.start_color()
        curses.init_pair(1, curses.COLOR_GREEN, curses.COLOR_BLACK)   # Success
        curses.init_pair(2, curses.COLOR_RED, curses.COLOR_BLACK)     # Error
        curses.init_pair(3, curses.COLOR_YELLOW, curses.COLOR_BLACK)  # Iteration headers
        curses.init_pair(4, curses.COLOR_CYAN, curses.COLOR_BLACK)    # Info
        curses.init_pair(5, curses.COLOR_MAGENTA, curses.COLOR_BLACK) # Current selection
        curses.init_pair(6, curses.COLOR_WHITE, curses.COLOR_BLUE)    # Header/footer
        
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
                self.current_index = min(len(self.display_nodes) - 1, self.current_index + 1)
                self._ensure_visible()
            elif key == ord(' ') or key == ord('\n'):
                # Toggle expand/collapse
                if self.current_index < len(self.display_nodes):
                    node, _ = self.display_nodes[self.current_index]
                    
                    # Only allow expansion for nodes with children or content
                    if node.children or node.view_mode != ViewMode.COLLAPSED:
                        if node.view_mode == ViewMode.COLLAPSED:
                            node.view_mode = ViewMode.EXPANDED
                        elif node.view_mode == ViewMode.EXPANDED:
                            node.view_mode = ViewMode.FULL
                        else:
                            node.view_mode = ViewMode.COLLAPSED
                        self._update_display_nodes()
            elif key == ord('e'):
                # Expand all iterations
                for node in self.nodes:
                    if node.trace.metadata and node.trace.metadata.get('is_iteration_header'):
                        node.view_mode = ViewMode.EXPANDED
                self._update_display_nodes()
            elif key == ord('c'):
                # Collapse all
                for node in self.nodes:
                    node.view_mode = ViewMode.COLLAPSED
                self._update_display_nodes()
            elif key == ord('f'):
                # Toggle full view for current
                if self.current_index < len(self.display_nodes):
                    node, _ = self.display_nodes[self.current_index]
                    node.view_mode = ViewMode.FULL if node.view_mode != ViewMode.FULL else ViewMode.EXPANDED
                    self._update_display_nodes()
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
        header = "🧠 Interactive ReACT Reasoning Viewer - Iteration View"
        stdscr.attron(curses.color_pair(6))
        stdscr.addstr(0, 0, header.ljust(self.screen_width))
        stdscr.attroff(curses.color_pair(6))
        
        # Stats
        iteration_count = len([n for n in self.nodes if n.trace.metadata and n.trace.metadata.get('is_iteration_header')])
        stats = f"Iterations: {iteration_count} | Steps: {len(self.traces)} | Current: {self.current_index + 1}/{len(self.display_nodes)}"
        stdscr.addstr(1, self.screen_width - len(stats) - 1, stats)
    
    def _draw_trace_list(self, stdscr):
        """Draw the trace list with hierarchy."""
        y = 3
        visible_height = self.screen_height - 6
        
        # Draw visible nodes
        for i in range(self.scroll_offset, min(len(self.display_nodes), self.scroll_offset + visible_height)):
            if y >= self.screen_height - 2:
                break
            
            node, indent_level = self.display_nodes[i]
            is_current = i == self.current_index
            
            # Draw based on view mode
            lines_used = self._draw_node(stdscr, y, node, is_current, indent_level)
            y += lines_used
    
    def _draw_node(self, stdscr, y: int, node: TraceNode, is_current: bool, indent_level: int = 0) -> int:
        """Draw a single node and return lines used."""
        trace = node.trace
        lines_used = 0
        indent = "  " * indent_level
        
        # Determine node type and formatting
        is_iteration = trace.metadata and trace.metadata.get('is_iteration_header')
        is_section = trace.metadata and trace.metadata.get('is_section_header')
        
        # View mode indicator
        if node.children or (not is_iteration and not is_section):
            mode_indicator = {
                ViewMode.COLLAPSED: '▶',
                ViewMode.EXPANDED: '▼',
                ViewMode.FULL: '▼▼'
            }.get(node.view_mode, '?')
        else:
            mode_indicator = ' '
        
        # Format header line
        if is_iteration:
            iteration_num = trace.metadata.get('iteration_num', 0)
            child_count = len(node.children)
            
            # Summarize iteration content
            step_types = {}
            for child in node.children:
                step_type = child.trace.step_type.value
                step_types[step_type] = step_types.get(step_type, 0) + 1
            
            summary_parts = []
            for step_type, count in step_types.items():
                summary_parts.append(f"{count} {step_type}")
            summary = ", ".join(summary_parts) if summary_parts else "Empty"
            
            header = f"{indent}{mode_indicator} 🔄 ITERATION {iteration_num} ({summary})"
            color = curses.color_pair(3) | (curses.A_BOLD if is_current else 0)
        
        elif is_section:
            header = f"{mode_indicator} {trace.content}"
            color = curses.color_pair(4) | (curses.A_BOLD if is_current else 0)
        
        else:
            # Regular step
            step_emoji = {
                'Thought': '💭',
                'Action': '⚡',
                'Observation': '👁️',
                'Reflection': '🤔',
                'Final Answer': '🎯'
            }.get(trace.step_type.value, '❓')
            
            # Create concise header
            timestamp = trace.timestamp.strftime('%H:%M:%S')
            header = f"{indent}{mode_indicator} {step_emoji} {trace.step_type.value} [{timestamp}]"
            
            # Add brief content preview for collapsed items
            if node.view_mode == ViewMode.COLLAPSED:
                content_preview = trace.content.strip().split('\n')[0]
                if len(content_preview) > 50:
                    content_preview = content_preview[:47] + "..."
                header += f" - {content_preview}"
            
            color = curses.color_pair(5) | curses.A_BOLD if is_current else 0
        
        # Draw header
        try:
            if color:
                stdscr.attron(color)
            stdscr.addstr(y, 0, header[:self.screen_width - 1])
            if color:
                stdscr.attroff(color)
        except:
            pass
        
        lines_used += 1
        
        # Draw content if expanded
        if node.view_mode != ViewMode.COLLAPSED and not is_iteration:
            content_lines = trace.content.strip().split('\n')
            
            if node.view_mode == ViewMode.EXPANDED:
                # Show key parts of content
                if 'PROMPT BEING SENT' in trace.content:
                    # Show prompt preview
                    for i, line in enumerate(content_lines):
                        if 'PROMPT BEING SENT' in line:
                            start_idx = i
                            break
                    else:
                        start_idx = 0
                    
                    for i in range(start_idx, min(start_idx + 8, len(content_lines))):
                        if y + lines_used < self.screen_height - 2:
                            try:
                                line = content_lines[i]
                                if '=' * 10 in line:
                                    stdscr.attron(curses.color_pair(4))
                                stdscr.addstr(y + lines_used, len(indent) + 2, line[:self.screen_width - len(indent) - 3])
                                if '=' * 10 in line:
                                    stdscr.attroff(curses.color_pair(4))
                            except:
                                pass
                            lines_used += 1
                    
                    if len(content_lines) > start_idx + 8:
                        if y + lines_used < self.screen_height - 2:
                            stdscr.addstr(y + lines_used, len(indent) + 2, "... (press SPACE for full view)")
                            lines_used += 1
                
                elif 'RESPONSE RECEIVED' in trace.content:
                    # Show response preview
                    for i, line in enumerate(content_lines):
                        if 'RESPONSE RECEIVED' in line:
                            start_idx = i
                            break
                    else:
                        start_idx = 0
                    
                    for i in range(start_idx, min(start_idx + 10, len(content_lines))):
                        if y + lines_used < self.screen_height - 2:
                            try:
                                line = content_lines[i]
                                if '=' * 10 in line:
                                    stdscr.attron(curses.color_pair(4))
                                stdscr.addstr(y + lines_used, len(indent) + 2, line[:self.screen_width - len(indent) - 3])
                                if '=' * 10 in line:
                                    stdscr.attroff(curses.color_pair(4))
                            except:
                                pass
                            lines_used += 1
                
                else:
                    # Show first 8 lines
                    for i in range(min(8, len(content_lines))):
                        if y + lines_used < self.screen_height - 2:
                            try:
                                stdscr.addstr(y + lines_used, len(indent) + 2, content_lines[i][:self.screen_width - len(indent) - 3])
                            except:
                                pass
                            lines_used += 1
                    
                    if len(content_lines) > 8:
                        if y + lines_used < self.screen_height - 2:
                            stdscr.addstr(y + lines_used, len(indent) + 2, f"... ({len(content_lines) - 8} more lines)")
                            lines_used += 1
            
            else:  # FULL mode
                # Show all content
                for line in content_lines:
                    if y + lines_used < self.screen_height - 2:
                        try:
                            # Color code certain lines
                            color = 0
                            if 'PROMPT BEING SENT' in line or 'RESPONSE RECEIVED' in line:
                                color = curses.color_pair(4)
                            elif '✓' in line:
                                color = curses.color_pair(1)
                            elif '✗' in line or 'error' in line.lower():
                                color = curses.color_pair(2)
                            
                            if color:
                                stdscr.attron(color)
                            stdscr.addstr(y + lines_used, len(indent) + 2, line[:self.screen_width - len(indent) - 3])
                            if color:
                                stdscr.attroff(color)
                        except:
                            pass
                        lines_used += 1
        
        # Add separator for top-level nodes
        if indent_level == 0 and y + lines_used < self.screen_height - 2:
            try:
                stdscr.addstr(y + lines_used, 0, "─" * min(70, self.screen_width - 1))
            except:
                pass
            lines_used += 1
        
        return lines_used
    
    def _draw_footer(self, stdscr):
        """Draw the footer with controls."""
        footer = "[↑↓] Navigate [SPACE] Toggle [E]xpand iterations [C]ollapse all [F]ull view [Q]uit"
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
    
    task = """Build a Python web scraper that:
    1. Handles rate limiting properly
    2. Has error handling for network failures
    3. Validates scraped data
    4. Includes unit tests"""
    
    result = await agent.execute_task_with_reasoning(task, max_iterations=3)
    
    print(f"\n✅ Generated {len(result['reasoning_trace'])} reasoning steps")
    print(f"📊 Completed in {result['iterations_used']} iterations")
    print("\n🖥️  Launching interactive viewer...")
    print("\nControls:")
    print("  ↑/↓     - Navigate between items")
    print("  SPACE   - Expand/collapse current item")
    print("  E       - Expand all iterations")
    print("  C       - Collapse all")
    print("  F       - Toggle full view")
    print("  Q       - Quit")
    
    # Launch interactive viewer
    viewer = InteractiveReasoningViewer(result['reasoning_trace'])
    
    try:
        curses.wrapper(viewer.run)
    except KeyboardInterrupt:
        pass
    
    print("\n👋 Interactive viewer closed")


if __name__ == "__main__":
    asyncio.run(demo_interactive_viewer())