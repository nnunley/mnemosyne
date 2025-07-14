#!/usr/bin/env python3
"""
Launcher for Hybrid ReACT Agent System

Provides multiple ways to interact with the system:
1. Interactive TUI - Terminal user interface with real-time reasoning
2. MCP Server - Model Context Protocol server for external integration
3. Direct API - Simple command-line interface
"""

import asyncio
import argparse
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(
        description="Hybrid ReACT Agent System Launcher",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python launch.py tui                    # Start interactive TUI
  python launch.py mcp                    # Start MCP server
  python launch.py api "implement SEDD"   # Execute single task
  python launch.py demo                   # Run demonstration
        """
    )
    
    parser.add_argument(
        "mode",
        choices=["tui", "mcp", "api", "demo"],
        help="Launch mode"
    )
    
    parser.add_argument(
        "task",
        nargs="?",
        help="Task description (for API mode)"
    )
    
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path("mcp_agents/workspace"),
        help="Workspace directory"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Configure logging
    import logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    if args.mode == "tui":
        launch_tui(args)
    elif args.mode == "mcp":
        launch_mcp_server(args)
    elif args.mode == "api":
        if not args.task:
            print("❌ Task description required for API mode")
            parser.print_help()
            sys.exit(1)
        asyncio.run(launch_api(args))
    elif args.mode == "demo":
        asyncio.run(launch_demo(args))


def launch_tui(args):
    """Launch the interactive TUI."""
    try:
        import curses
        from interactive_tui import InteractiveTUI
        
        print("🚀 Starting Interactive TUI...")
        print("Use 't' to enter tasks, 'n' for reasoning view, 'h' for help")
        
        def run_tui(stdscr):
            tui = InteractiveTUI()
            return asyncio.run(tui.run(stdscr))
        
        curses.wrapper(run_tui)
        
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    except ImportError as e:
        print(f"❌ Failed to import TUI components: {e}")
        print("Make sure all dependencies are installed")
    except Exception as e:
        print(f"❌ TUI error: {e}")


def launch_mcp_server(args):
    """Launch the MCP server."""
    try:
        from mcp_server import main as mcp_main
        
        print("🚀 Starting MCP Server...")
        print("Server will run on stdio - use with MCP-compatible clients")
        
        asyncio.run(mcp_main())
        
    except ImportError as e:
        print(f"❌ Failed to import MCP components: {e}")
        print("Install MCP with: pip install mcp")
    except Exception as e:
        print(f"❌ MCP server error: {e}")


async def launch_api(args):
    """Launch direct API mode."""
    try:
        from react_agent import ReACTAgent
        from memory_manager import MemoryManager
        
        print(f"🤖 Executing task: {args.task}")
        print("=" * 50)
        
        # Initialize components
        agent = ReACTAgent("cli-agent")
        memory_manager = MemoryManager(args.workspace / "memory")
        
        # Execute task
        result = await agent.execute_task_with_reasoning(args.task)
        
        # Display reasoning trace
        print("\n🧠 Reasoning Trace:")
        print(agent.get_reasoning_trace_formatted())
        
        # Display result
        print(f"\n📊 Result:")
        print(f"Service used: {result.get('service_used', 'unknown')}")
        print(f"Success: {result['task_result'].get('success', False)}")
        print(f"Response: {result['task_result'].get('response', 'No response')}")
        
        # Record in memory
        await memory_manager.record_interaction(
            interaction_id=f"cli_{args.task[:20]}",
            user_input=args.task,
            task_analysis=result['task_result'].get('task_analysis', {}),
            reasoning_trace=result['reasoning_trace'],
            execution_result=result['task_result']
        )
        
        print("\n✅ Task completed and recorded in memory")
        
    except Exception as e:
        print(f"❌ API execution error: {e}")


async def launch_demo(args):
    """Launch demonstration mode."""
    try:
        from react_agent import demo_react_agent
        from memory_manager import demo_memory_manager
        
        print("🎬 Running Hybrid ReACT Agent Demonstration")
        print("=" * 60)
        
        # Run ReACT agent demo
        print("\n🧠 ReACT Agent Demo:")
        await demo_react_agent()
        
        print("\n" + "="*60)
        
        # Run memory manager demo
        print("\n📚 Memory Manager Demo:")
        await demo_memory_manager()
        
        print("\n" + "="*60)
        print("Demo completed! Try 'python launch.py tui' for interactive mode")
        
    except Exception as e:
        print(f"❌ Demo error: {e}")


if __name__ == "__main__":
    main()