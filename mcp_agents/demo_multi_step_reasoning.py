#!/usr/bin/env python3
"""
Demonstration of Multi-Step ReACT Reasoning

This demonstrates the enhanced ReACT agent that performs proper multi-step
reasoning loops instead of single linear sequences.
"""

import asyncio
import json
from datetime import datetime
from pathlib import Path

from react_agent import ReACTAgent


async def demo_multi_step_reasoning():
    """Demonstrate multi-step reasoning with complex tasks."""
    print("🧠 Multi-Step ReACT Reasoning Demonstration")
    print("=" * 60)
    
    agent = ReACTAgent("multi-step-demo-agent")
    
    # Test tasks that require multiple reasoning steps
    complex_tasks = [
        {
            "description": "Implement a complete diffusion model training pipeline with error handling, checkpointing, and distributed computing support",
            "expected_iterations": 3,
            "complexity": "High - requires decomposition"
        },
        {
            "description": "Create a neural network that initially fails, then debug and fix it",
            "expected_iterations": 2,
            "complexity": "Medium - requires iteration and improvement"
        },
        {
            "description": "Write a simple hello world function",
            "expected_iterations": 1,
            "complexity": "Low - should complete in one step"
        },
        {
            "description": "Design and implement a complete REST API with authentication, rate limiting, database integration, and comprehensive error handling",
            "expected_iterations": 4,
            "complexity": "Very High - complex multi-component system"
        }
    ]
    
    for i, task in enumerate(complex_tasks, 1):
        print(f"\n🎯 Task {i}: {task['description']}")
        print(f"📊 Expected complexity: {task['complexity']}")
        print(f"🔄 Expected iterations: {task['expected_iterations']}")
        print("=" * 80)
        
        start_time = datetime.now()
        
        # Execute with multi-step reasoning
        result = await agent.execute_task_with_reasoning(
            task_description=task['description'],
            max_iterations=5  # Allow up to 5 iterations
        )
        
        end_time = datetime.now()
        execution_time = (end_time - start_time).total_seconds()
        
        # Display results
        print(f"\n📊 Results Summary:")
        print(f"✅ Task completed: {result['task_completed']}")
        print(f"🔄 Iterations used: {result['iterations_used']}/{5}")
        print(f"⏱️  Total time: {execution_time:.2f}s")
        print(f"🤖 Final service used: {result.get('service_used', 'unknown')}")
        print(f"✅ Final success: {result['task_result'].get('success', False)}")
        
        if result['task_result'].get('response'):
            response_preview = result['task_result']['response'][:200]
            print(f"📝 Response preview: {response_preview}{'...' if len(result['task_result']['response']) > 200 else ''}")
        
        # Show the reasoning summary
        print(f"\n🧠 {result['reasoning_summary']}")
        
        # Detailed reasoning trace
        print(f"\n🔍 Detailed Reasoning Trace:")
        print("-" * 50)
        
        for j, trace in enumerate(result['reasoning_trace'], 1):
            timestamp = trace.timestamp.strftime("%H:%M:%S")
            step_emoji = {
                'Thought': '💭',
                'Action': '⚡',
                'Observation': '👁️',
                'Reflection': '🤔',
                'Final Answer': '🎯'
            }.get(trace.step_type.value, '❓')
            
            print(f"{j:2d}. {step_emoji} {trace.step_type.value} [{timestamp}]")
            
            # Show first few lines of content
            content_lines = trace.content.strip().split('\n')[:3]
            for line in content_lines:
                print(f"    {line}")
            
            if len(trace.content.strip().split('\n')) > 3:
                print("    ...")
            
            if trace.metadata:
                print(f"    📊 Metadata keys: {list(trace.metadata.keys())}")
            
            print()
        
        # Analysis
        print(f"📈 Multi-Step Analysis:")
        expected = task['expected_iterations']
        actual = result['iterations_used']
        
        if actual == expected:
            print(f"✅ Iteration count as expected: {actual}")
        elif actual > expected:
            print(f"🔄 More iterations than expected: {actual} vs {expected} (complex task required more steps)")
        else:
            print(f"⚡ Fewer iterations than expected: {actual} vs {expected} (task simpler than anticipated)")
        
        if result['task_completed']:
            print(f"🎯 Task successfully completed through iterative reasoning")
        else:
            print(f"⚠️  Task may be incomplete - might need more iterations or different approach")
        
        print("\n" + "="*100)
    
    print(f"\n🎉 Multi-Step Reasoning Demonstration Complete!")
    print("Key improvements demonstrated:")
    print("• Agents now perform multiple reasoning iterations until task completion")
    print("• Each iteration includes: Think → Plan → Act → Observe → Assess")
    print("• Failed attempts trigger alternative approaches and service switching")
    print("• Complex tasks are automatically decomposed into manageable steps")
    print("• Completion assessment prevents premature termination")


async def demo_reasoning_loop_details():
    """Show detailed breakdown of the reasoning loop mechanics."""
    print("\n🔬 Reasoning Loop Mechanics Demonstration")
    print("=" * 60)
    
    agent = ReACTAgent("loop-mechanics-demo")
    
    # Task designed to trigger multiple iterations
    complex_task = "Build a complete machine learning model that includes data preprocessing, feature engineering, model training, validation, hyperparameter tuning, and deployment preparation"
    
    print(f"🎯 Complex Task: {complex_task}")
    print("\n🔄 Following the reasoning loop mechanics:")
    
    result = await agent.execute_task_with_reasoning(
        task_description=complex_task,
        max_iterations=4
    )
    
    # Analyze the reasoning pattern
    reasoning_patterns = {}
    for trace in result['reasoning_trace']:
        step_type = trace.step_type.value
        if step_type not in reasoning_patterns:
            reasoning_patterns[step_type] = []
        reasoning_patterns[step_type].append(trace)
    
    print(f"\n📊 Reasoning Pattern Analysis:")
    for step_type, traces in reasoning_patterns.items():
        print(f"  {step_type}: {len(traces)} occurrences")
        
        # Show pattern for this step type
        if step_type == "Thought":
            iteration_thoughts = [t for t in traces if 'iteration' in t.content.lower()]
            print(f"    - Initial thoughts: {len(traces) - len(iteration_thoughts)}")
            print(f"    - Iteration thoughts: {len(iteration_thoughts)}")
        elif step_type == "Action":
            analysis_actions = [t for t in traces if 'analyz' in t.content.lower()]
            execution_actions = [t for t in traces if 'execut' in t.content.lower()]
            print(f"    - Analysis actions: {len(analysis_actions)}")
            print(f"    - Execution actions: {len(execution_actions)}")
    
    print(f"\n🔄 Loop Mechanics:")
    print(f"• Total iterations: {result['iterations_used']}")
    print(f"• Task completion: {result['task_completed']}")
    print(f"• Reasoning steps per iteration: ~{len(result['reasoning_trace']) // max(1, result['iterations_used'])}")
    
    # Show iteration breakdown
    if 'accumulated_context' in result:
        print(f"\n📝 Iteration Breakdown:")
        for key, value in result['accumulated_context'].items():
            if key.startswith('iteration_'):
                iteration_num = key.split('_')[1]
                success = value.get('success', False)
                service = value.get('execution_metadata', {}).get('service_used', 'unknown')
                print(f"  Iteration {iteration_num}: {'✅' if success else '❌'} using {service}")


if __name__ == "__main__":
    async def main():
        await demo_multi_step_reasoning()
        await demo_reasoning_loop_details()
    
    asyncio.run(main())