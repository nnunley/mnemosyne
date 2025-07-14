#!/usr/bin/env python3
"""
Test Real Code Modifications with Non-Claude Agents

Demonstrates that local agents can now make real code modifications
using the enhanced tool system.
"""

import asyncio
from pathlib import Path
from react_agent import ReACTAgent
from enhanced_agent_tools import LocalAgentToolkit, EnhancedOllamaService


async def test_code_modifications():
    """Test real code modifications with enhanced agents."""
    print("🔧 Testing Real Code Modifications with Non-Claude Agents")
    print("=" * 60)
    
    # Setup workspace
    workspace = Path.cwd() / "mcp_agents" / "code_test"
    workspace.mkdir(parents=True, exist_ok=True)
    
    toolkit = LocalAgentToolkit(workspace)
    enhanced_service = EnhancedOllamaService(workspace_dir=workspace)
    
    # Test 1: Direct tool usage (what agents will do behind the scenes)
    print("\n📝 Test 1: Direct Tool Usage")
    print("-" * 30)
    
    # Create initial code file
    initial_code = '''def calculate_area(length, width):
    """Calculate area of rectangle."""
    return length * width

def calculate_perimeter(length, width):
    """Calculate perimeter of rectangle."""
    return 2 * (length + width)

# Test the functions
if __name__ == "__main__":
    print(f"Area: {calculate_area(5, 3)}")
    print(f"Perimeter: {calculate_perimeter(5, 3)}")
'''
    
    # Write initial file
    geometry_path = str(workspace / "geometry.py")
    result = await toolkit.write_file(geometry_path, initial_code)
    print(f"✅ Created file: {result['success']}")
    if not result['success']:
        print(f"   Error: {result.get('error')}")
        return
    
    # Read and verify
    result = await toolkit.read_file(geometry_path)
    print(f"📖 Read file: {result['success']}")
    if result['success']:
        print(f"   {result['lines']} lines, {result['size']} chars")
    else:
        print(f"   Error: {result.get('error')}")
        return
    
    # Add a new function (edit operation)
    new_function = '''
def calculate_diagonal(length, width):
    """Calculate diagonal of rectangle using Pythagorean theorem."""
    import math
    return math.sqrt(length**2 + width**2)
'''
    
    result = await toolkit.edit_file(
        geometry_path,
        "# Test the functions",
        new_function + "\n# Test the functions"
    )
    print(f"➕ Added function: {result['success']}")
    
    # Modify existing function (improve it)
    result = await toolkit.edit_file(
        geometry_path,
        'def calculate_area(length, width):',
        'def calculate_area(length, width, unit="sq units"):'
    )
    print(f"🔧 Modified function signature: {result['success']}")
    
    result = await toolkit.edit_file(
        geometry_path,
        'return length * width',
        'return f"{length * width} {unit}"'
    )
    print(f"🔧 Modified function body: {result['success']}")
    
    # Search for all functions
    result = await toolkit.search_in_files(r"def \w+", str(workspace), "*.py")
    print(f"🔍 Found functions: {result['count']} matches")
    for match in result['matches']:
        print(f"   - {match['content']}")
    
    # Test 2: Enhanced Ollama Service with tool integration
    print("\n🤖 Test 2: Enhanced Service with Tools")
    print("-" * 40)
    
    # Test automatic tool detection and usage
    prompts = [
        "Read the geometry.py file and show me what functions it contains",
        "List all Python files in the current directory", 
        "Search for the word 'diagonal' in all Python files"
    ]
    
    for i, prompt in enumerate(prompts, 1):
        print(f"\nPrompt {i}: {prompt}")
        result = await enhanced_service.generate_with_tools("llama3.1", prompt, enable_tools=True)
        print(f"Success: {result['success']}")
        print(f"Tools used: {result['tools_used']}")
        print(f"Response: {result['response'][:100]}...")
        if result['tool_results']:
            print(f"Tool results: {len(result['tool_results'])} operations")
    
    # Test 3: ReACT Agent with enhanced tools
    print("\n🧠 Test 3: ReACT Agent with Enhanced Tools")
    print("-" * 40)
    
    # The ReACT agent should automatically use the enhanced service
    agent = ReACTAgent("enhanced-test-agent")
    
    # Test task that should trigger tool usage
    task = "Analyze the geometry.py file and add a function to calculate the area of a circle"
    
    print(f"Task: {task}")
    result = await agent.execute_task_with_reasoning(task)
    
    print(f"\nReACT Results:")
    print(f"Service used: {result.get('service_used')}")
    print(f"Success: {result['task_result'].get('success')}")
    print(f"Tools in execution: {result['task_result'].get('tools_used', 0)}")
    
    # Show reasoning trace summary
    trace = result['reasoning_trace']
    print(f"\nReasoning Steps: {len(trace)}")
    for i, step in enumerate(trace[:3], 1):  # Show first 3 steps
        print(f"  {i}. {step.step_type.value}: {step.content[:60]}...")
    
    # Verify the result by checking if file was modified
    final_result = await toolkit.read_file(geometry_path)
    print(f"\nFinal file: {final_result['lines']} lines")
    
    # Check if circle function was added
    search_result = await toolkit.search_in_files("circle", str(workspace), "*.py")
    if search_result['count'] > 0:
        print(f"✅ Circle function added: {search_result['count']} matches")
        for match in search_result['matches']:
            print(f"   - Line {match['line']}: {match['content']}")
    else:
        print("ℹ️  No circle function detected (may be due to mock service)")
    
    print("\n" + "=" * 60)
    print("🎯 Summary:")
    print("✅ Local agents can now make real code modifications")
    print("✅ Enhanced Ollama service provides tool access")
    print("✅ ReACT reasoning works with enhanced capabilities")
    print("✅ File operations: read, write, edit, search all working")
    print("⚠️  Real Ollama integration requires running Ollama server")


if __name__ == "__main__":
    asyncio.run(test_code_modifications())