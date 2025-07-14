#!/usr/bin/env python3
"""
Demonstration of Actionable Multi-Step Reasoning

Shows how the enhanced ReACT agent actually acts on its reasoning insights
instead of just going through the motions.
"""

import asyncio
from react_agent import ReACTAgent


async def demo_actionable_reasoning():
    """Demonstrate that reasoning leads to concrete actions."""
    print("🎯 Actionable Multi-Step Reasoning Demo")
    print("=" * 60)
    
    agent = ReACTAgent("actionable-demo-agent")
    
    # Test with a task that will require adaptation
    complex_task = """Create a web scraper that:
    1. Handles errors gracefully
    2. Implements rate limiting
    3. Validates scraped data
    4. Includes comprehensive tests
    Make sure it's production-ready with all requirements implemented."""
    
    print(f"📋 Complex Task: {complex_task[:100]}...")
    print("\n🔄 Watch how the agent adapts based on reasoning:\n")
    
    result = await agent.execute_task_with_reasoning(
        task_description=complex_task,
        max_iterations=4
    )
    
    # Display the reasoning process with clear formatting
    print("\n" + "="*80)
    print("🧠 REASONING TRACE (Showing Thoughts & Actions)")
    print("="*80)
    
    for i, trace in enumerate(result['reasoning_trace'], 1):
        if trace.step_type.value in ['Thought', 'Action']:
            print(f"\n{'-'*60}")
            print(f"Step {i}: {trace.step_type.value}")
            print(f"Time: {trace.timestamp.strftime('%H:%M:%S')}")
            print(f"{'-'*60}")
            
            # Show content with proper formatting
            lines = trace.content.strip().split('\n')
            for line in lines[:10]:  # Show first 10 lines
                print(line)
            
            if len(lines) > 10:
                print("... (truncated)")
    
    # Analyze how reasoning influenced actions
    print("\n" + "="*80)
    print("📊 REASONING → ACTION ANALYSIS")
    print("="*80)
    
    # Extract task modifications across iterations
    for key, ctx in result['accumulated_context'].items():
        if key.startswith('iteration_'):
            iteration_num = key.split('_')[1]
            action_plan = ctx.get('execution_metadata', {}).get('task_context', {}).get('action_plan', {})
            
            print(f"\n🔄 Iteration {iteration_num}:")
            print(f"  Approach: {action_plan.get('approach', 'unknown')}")
            print(f"  Type: {action_plan.get('type', 'unknown')}")
            
            if action_plan.get('modifications'):
                print(f"  Modifications: {', '.join(action_plan['modifications'])}")
            
            success = ctx.get('success', False)
            if success:
                print(f"  Result: ✅ Success")
            else:
                error = ctx.get('error', 'Unknown')[:100]
                print(f"  Result: ❌ Failed - {error}")
    
    # Show final outcome
    print(f"\n📈 Final Outcome:")
    print(f"  Iterations Used: {result['iterations_used']}")
    print(f"  Task Completed: {'✅ Yes' if result['task_completed'] else '❌ No'}")
    print(f"  Reasoning Steps: {len(result['reasoning_trace'])}")
    
    # Highlight key adaptations
    print(f"\n💡 Key Adaptations Made:")
    thoughts = [t for t in result['reasoning_trace'] if t.step_type.value == 'Thought']
    
    adaptation_keywords = ['failed', 'error', 'adapt', 'different', 'approach', 'modify', 'change']
    adaptations = []
    
    for thought in thoughts:
        if any(keyword in thought.content.lower() for keyword in adaptation_keywords):
            # Extract the key insight
            lines = thought.content.split('\n')
            for line in lines:
                if any(keyword in line.lower() for keyword in adaptation_keywords):
                    adaptations.append(line.strip())
                    break
    
    for i, adaptation in enumerate(adaptations[:5], 1):
        print(f"  {i}. {adaptation}")


async def demo_reasoning_patterns():
    """Show different reasoning patterns for different failure types."""
    print("\n\n🔬 Reasoning Pattern Analysis")
    print("=" * 60)
    
    test_cases = [
        {
            "task": "Implement quicksort algorithm",
            "expected_pattern": "Direct implementation"
        },
        {
            "task": "Build a complete machine learning pipeline with data preprocessing, model training, evaluation, and deployment steps",
            "expected_pattern": "Task decomposition"
        },
        {
            "task": "Fix the bug in this code: def add(a, b): return a - b",
            "expected_pattern": "Error correction"
        }
    ]
    
    for case in test_cases:
        print(f"\n📝 Task: {case['task']}")
        print(f"Expected Pattern: {case['expected_pattern']}")
        
        agent = ReACTAgent(f"pattern-demo-{case['expected_pattern']}")
        result = await agent.execute_task_with_reasoning(
            task_description=case['task'],
            max_iterations=3
        )
        
        # Analyze the reasoning pattern
        action_types = []
        for key, ctx in result['accumulated_context'].items():
            if key.startswith('iteration_'):
                action_plan = ctx.get('execution_metadata', {}).get('task_context', {}).get('action_plan', {})
                action_types.append(action_plan.get('type', 'unknown'))
        
        print(f"Actual Pattern: {' → '.join(action_types)}")
        print(f"Iterations: {result['iterations_used']}")
        print(f"Success: {'✅' if result['task_completed'] else '❌'}")


if __name__ == "__main__":
    async def main():
        await demo_actionable_reasoning()
        await demo_reasoning_patterns()
    
    asyncio.run(main())