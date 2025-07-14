#!/usr/bin/env python3
"""
ReACT Agent for Hybrid MCP System

Implements ReACT (Reasoning + Acting) pattern for transparent decision-making
and action execution in the hybrid service architecture.
"""

import asyncio
import json
import re
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from enum import Enum

from resilient_service_wrapper import ResilientServiceWrapper, ReactLoopConfig


class ReACTStep(Enum):
    THOUGHT = "Thought"
    ACTION = "Action"
    OBSERVATION = "Observation"
    REFLECTION = "Reflection"
    FINAL_ANSWER = "Final Answer"


@dataclass
class ReACTTrace:
    """A single step in the ReACT reasoning trace."""
    step_type: ReACTStep
    content: str
    timestamp: datetime
    metadata: Dict[str, Any] = None


class ReACTAgent:
    """
    ReACT Agent that shows explicit reasoning and decision-making process
    when executing tasks in the hybrid MCP system.
    """
    
    def __init__(self, agent_id: str = "react-agent"):
        self.agent_id = agent_id
        self.wrapper = ResilientServiceWrapper()
        self.reasoning_traces: List[ReACTTrace] = []
        
        # Knowledge base for reasoning
        self.service_knowledge = {
            'claude_code': {
                'strengths': ['complex reasoning', 'large context', 'high accuracy', 'tool usage'],
                'weaknesses': ['slower response', 'cost', 'rate limits'],
                'best_for': ['research', 'architecture', 'complex analysis', 'mathematical proofs'],
                'context_limit': 200000,
                'typical_response_time': '3-8 seconds',
                'cost': 'moderate'
            },
            'ollama_llama3.1': {
                'strengths': ['fast response', 'no cost', 'good general knowledge'],
                'weaknesses': ['limited context', 'lower accuracy for complex tasks'],
                'best_for': ['quick tasks', 'simple questions', 'code review'],
                'context_limit': 4096,
                'typical_response_time': '0.5-2 seconds',
                'cost': 'free'
            },
            'ollama_codellama': {
                'strengths': ['code generation', 'debugging', 'fast response', 'no cost'],
                'weaknesses': ['limited context', 'not great for non-code tasks'],
                'best_for': ['coding', 'debugging', 'test generation', 'code explanation'],
                'context_limit': 8192,
                'typical_response_time': '1-3 seconds',
                'cost': 'free'
            },
            'ollama_mistral': {
                'strengths': ['reasoning', 'analysis', 'fast response', 'no cost'],
                'weaknesses': ['limited context', 'not specialized'],
                'best_for': ['analysis', 'reasoning tasks', 'problem solving'],
                'context_limit': 8192,
                'typical_response_time': '1-3 seconds',
                'cost': 'free'
            }
        }
        
        # Task analysis patterns
        self.task_patterns = {
            'complex_algorithm': {
                'keywords': ['algorithm', 'implement', 'mathematical', 'complex', 'advanced'],
                'complexity': 0.8,
                'requires_accuracy': True,
                'preferred_service': 'claude_code'
            },
            'code_generation': {
                'keywords': ['generate', 'create', 'write', 'code', 'function', 'class'],
                'complexity': 0.4,
                'requires_speed': True,
                'preferred_service': 'ollama_codellama'
            },
            'debugging': {
                'keywords': ['debug', 'fix', 'error', 'bug', 'issue', 'problem'],
                'complexity': 0.6,
                'requires_accuracy': True,
                'preferred_service': 'ollama_codellama'
            },
            'analysis': {
                'keywords': ['analyze', 'review', 'examine', 'study', 'investigate'],
                'complexity': 0.7,
                'requires_accuracy': True,
                'preferred_service': 'claude_code'
            },
            'quick_task': {
                'keywords': ['quick', 'simple', 'basic', 'fast', 'brief'],
                'complexity': 0.2,
                'requires_speed': True,
                'preferred_service': 'ollama_llama3.1'
            }
        }
    
    async def execute_task_with_reasoning(self, 
                                        task_description: str,
                                        user_context: Dict[str, Any] = None,
                                        max_iterations: int = 5) -> Dict[str, Any]:
        """
        Execute a task with full ReACT reasoning trace and iterative problem solving.
        
        This implements proper multi-step reasoning where the agent continues
        thinking and acting until the task is complete or max iterations reached.
        
        Returns both the task result and the reasoning process.
        """
        self.reasoning_traces = []  # Reset for new task
        user_context = user_context or {}
        
        # Initial setup
        current_iteration = 0
        task_completed = False
        final_result = None
        accumulated_context = user_context.copy()
        
        # Step 1: Initial Thought - Analyze the task
        await self._add_thought(
            f"I need to analyze this task: '{task_description}'\n"
            f"Let me break this down and determine the best approach.\n"
            f"I'll use iterative reasoning to ensure I complete this properly."
        )
        
        # Main reasoning loop
        while not task_completed and current_iteration < max_iterations:
            current_iteration += 1
            
            # Build iteration context
            iteration_context = f"🔄 ITERATION {current_iteration}/{max_iterations}:\n"
            
            if current_iteration == 1:
                iteration_context += "This is my first attempt at solving this task."
            else:
                # Summarize what happened in previous iterations
                prev_results = []
                for i in range(1, current_iteration):
                    prev_key = f'iteration_{i}'
                    if prev_key in accumulated_context:
                        prev_ctx = accumulated_context[prev_key]
                        if prev_ctx.get('success'):
                            prev_results.append(f"  • Iteration {i}: ✓ Partial success")
                        else:
                            prev_results.append(f"  • Iteration {i}: ✗ Failed - {prev_ctx.get('error', 'Unknown')[:50]}")
                
                iteration_context += f"Previous attempts:\n{chr(10).join(prev_results)}\n\nI need to adapt my approach based on these results."
            
            await self._add_thought(iteration_context)
            
            # Analyze what we need to do in this iteration
            if current_iteration == 1:
                # First iteration: analyze task
                task_analysis = await self._analyze_task_with_reasoning(task_description)
                accumulated_context['task_analysis'] = task_analysis
            else:
                # Subsequent iterations: analyze what went wrong/what's needed next
                task_analysis = await self._analyze_iteration_needs(
                    task_description, final_result, accumulated_context
                )
            
            # Decide on the action for this iteration
            action_plan = await self._plan_iteration_action(
                task_description, task_analysis, accumulated_context, current_iteration
            )
            
            # Execute the planned action
            iteration_result = await self._execute_iteration(
                task_description, action_plan, accumulated_context
            )
            
            # Update accumulated context
            accumulated_context[f'iteration_{current_iteration}'] = iteration_result
            
            # Evaluate if we're done
            completion_assessment = await self._assess_completion(
                task_description, iteration_result, accumulated_context
            )
            
            task_completed = completion_assessment['completed']
            final_result = iteration_result
            
            # If not completed, reflect on what to do next
            if not task_completed and current_iteration < max_iterations:
                await self._add_thought(
                    f"Task not yet complete. Assessment: {completion_assessment['reason']}\n"
                    f"I need to continue with another iteration."
                )
            elif not task_completed:
                await self._add_thought(
                    f"Reached maximum iterations ({max_iterations}). "
                    f"Task may be partially complete: {completion_assessment['reason']}"
                )
        
        # Final reflection and answer
        await self._reflect_on_full_reasoning_process(
            task_description, final_result, accumulated_context, current_iteration
        )
        
        await self._provide_final_answer(final_result)
        
        return {
            'task_result': final_result,
            'reasoning_trace': self.reasoning_traces,
            'service_used': final_result.get('execution_metadata', {}).get('service_used'),
            'reasoning_summary': self._generate_reasoning_summary(),
            'iterations_used': current_iteration,
            'task_completed': task_completed,
            'accumulated_context': accumulated_context
        }
    
    async def _add_thought(self, content: str):
        """Add a thought step to the reasoning trace."""
        # Make thoughts more visible with formatting
        formatted_content = f"💭 THINKING:\n{content}"
        
        self.reasoning_traces.append(ReACTTrace(
            step_type=ReACTStep.THOUGHT,
            content=formatted_content,
            timestamp=datetime.now()
        ))
    
    async def _add_action(self, content: str, metadata: Dict[str, Any] = None):
        """Add an action step to the reasoning trace."""
        self.reasoning_traces.append(ReACTTrace(
            step_type=ReACTStep.ACTION,
            content=content,
            timestamp=datetime.now(),
            metadata=metadata or {}
        ))
    
    async def _add_observation(self, content: str, metadata: Dict[str, Any] = None):
        """Add an observation step to the reasoning trace."""
        self.reasoning_traces.append(ReACTTrace(
            step_type=ReACTStep.OBSERVATION,
            content=content,
            timestamp=datetime.now(),
            metadata=metadata or {}
        ))
    
    async def _add_reflection(self, content: str):
        """Add a reflection step to the reasoning trace."""
        self.reasoning_traces.append(ReACTTrace(
            step_type=ReACTStep.REFLECTION,
            content=content,
            timestamp=datetime.now()
        ))
    
    async def _provide_final_answer(self, result: Dict[str, Any]):
        """Provide the final answer."""
        success = result.get('success', False)
        response = result.get('response', '')
        metadata = result.get('execution_metadata', {})
        
        final_content = f"""Task completed {'successfully' if success else 'with issues'}.
        
Result: {response[:200]}{'...' if len(response) > 200 else ''}

Execution Summary:
- Service used: {metadata.get('service_used', 'unknown')}
- Total time: {metadata.get('total_execution_time', 0):.2f}s
- Fallback used: {'Yes' if metadata.get('fallback_used') else 'No'}
- Success: {'Yes' if success else 'No'}"""
        
        self.reasoning_traces.append(ReACTTrace(
            step_type=ReACTStep.FINAL_ANSWER,
            content=final_content,
            timestamp=datetime.now()
        ))
    
    async def _analyze_task_with_reasoning(self, task_description: str) -> Dict[str, Any]:
        """Analyze task characteristics with explicit reasoning."""
        
        await self._add_action(
            "Analyzing task characteristics by examining keywords and patterns..."
        )
        
        # Pattern matching
        matched_patterns = []
        for pattern_name, pattern_info in self.task_patterns.items():
            keywords_found = [kw for kw in pattern_info['keywords'] 
                            if kw.lower() in task_description.lower()]
            if keywords_found:
                matched_patterns.append({
                    'pattern': pattern_name,
                    'keywords_found': keywords_found,
                    'info': pattern_info
                })
        
        # Determine characteristics
        if matched_patterns:
            # Use the pattern with most keyword matches
            best_pattern = max(matched_patterns, 
                             key=lambda p: len(p['keywords_found']))
            
            complexity = best_pattern['info'].get('complexity', 0.5)
            preferred_service = best_pattern['info'].get('preferred_service')
            
            observation = f"""Found matching patterns: {[p['pattern'] for p in matched_patterns]}
Best match: {best_pattern['pattern']} (keywords: {best_pattern['keywords_found']})
Estimated complexity: {complexity:.1f}
Suggested service: {preferred_service}"""
        else:
            # Default analysis
            complexity = 0.5
            preferred_service = 'claude_code'  # Default to most capable
            observation = "No specific patterns matched. Using default analysis."
        
        # Context size estimation
        context_size = len(task_description) * 15  # Rough estimate
        if any(word in task_description.lower() for word in ['large', 'comprehensive', 'detailed']):
            context_size *= 2
        
        # Urgency detection
        urgency = 0.5
        if any(word in task_description.lower() for word in ['urgent', 'quick', 'fast', 'immediate']):
            urgency = 0.8
        elif any(word in task_description.lower() for word in ['when possible', 'later', 'eventually']):
            urgency = 0.2
        
        task_analysis = {
            'complexity': complexity,
            'urgency': urgency,
            'context_size': context_size,
            'matched_patterns': matched_patterns,
            'preferred_service': preferred_service,
            'requires_accuracy': any(p['info'].get('requires_accuracy', False) 
                                   for p in matched_patterns),
            'requires_speed': any(p['info'].get('requires_speed', False) 
                                for p in matched_patterns)
        }
        
        await self._add_observation(observation, {'analysis': task_analysis})
        
        return task_analysis
    
    async def _reason_about_service_selection(self, task_analysis: Dict[str, Any]) -> str:
        """Reason about which service to use."""
        
        await self._add_thought(
            "Now I need to select the optimal service based on the task analysis.\n"
            f"Key factors:\n"
            f"- Complexity: {task_analysis['complexity']:.1f}\n"
            f"- Urgency: {task_analysis['urgency']:.1f}\n"
            f"- Context size: {task_analysis['context_size']} tokens\n"
            f"- Requires accuracy: {task_analysis['requires_accuracy']}\n"
            f"- Requires speed: {task_analysis['requires_speed']}\n"
            f"- Suggested service: {task_analysis['preferred_service']}"
        )
        
        # Get current service health
        health_report = self.wrapper.get_health_report()
        
        await self._add_action(
            "Checking current service health status..."
        )
        
        # Reasoning about each service
        service_reasoning = {}
        for service, knowledge in self.service_knowledge.items():
            health_status = health_report['services'].get(service, {})
            is_available = health_status.get('available', True)
            health = health_status.get('health', 'unknown')
            
            # Score calculation with reasoning
            score_factors = []
            total_score = 0.0
            
            # Complexity match
            if task_analysis['complexity'] > 0.7 and 'complex reasoning' in knowledge['strengths']:
                complexity_score = 0.4
                score_factors.append(f"High complexity task matches {service} strength (+0.4)")
            elif task_analysis['complexity'] < 0.4 and service.startswith('ollama'):
                complexity_score = 0.3
                score_factors.append(f"Simple task suitable for {service} (+0.3)")
            else:
                complexity_score = 0.1
                score_factors.append(f"Complexity match for {service} (+0.1)")
            
            total_score += complexity_score
            
            # Speed requirements
            if task_analysis['requires_speed'] and 'fast response' in knowledge['strengths']:
                speed_score = 0.3
                score_factors.append(f"Speed requirement matches {service} (+0.3)")
            elif task_analysis['requires_speed'] and service == 'claude_code':
                speed_score = -0.2
                score_factors.append(f"Speed requirement conflicts with {service} (-0.2)")
            else:
                speed_score = 0.0
            
            total_score += speed_score
            
            # Accuracy requirements
            if task_analysis['requires_accuracy'] and 'high accuracy' in knowledge['strengths']:
                accuracy_score = 0.3
                score_factors.append(f"Accuracy requirement matches {service} (+0.3)")
            else:
                accuracy_score = 0.0
            
            total_score += accuracy_score
            
            # Context size constraints
            if task_analysis['context_size'] > knowledge['context_limit']:
                context_score = -0.5
                score_factors.append(f"Context size exceeds {service} limit (-0.5)")
            else:
                context_score = 0.1
                score_factors.append(f"Context size within {service} limit (+0.1)")
            
            total_score += context_score
            
            # Health penalty
            if not is_available:
                health_score = -1.0
                score_factors.append(f"{service} not available (-1.0)")
            elif health == 'unhealthy':
                health_score = -0.5
                score_factors.append(f"{service} unhealthy (-0.5)")
            elif health == 'degraded':
                health_score = -0.2
                score_factors.append(f"{service} degraded (-0.2)")
            else:
                health_score = 0.0
            
            total_score += health_score
            
            service_reasoning[service] = {
                'total_score': total_score,
                'factors': score_factors,
                'available': is_available,
                'health': health
            }
        
        # Select best service
        available_services = {k: v for k, v in service_reasoning.items() 
                            if v['available']}
        
        if available_services:
            selected_service = max(available_services.items(), 
                                 key=lambda x: x[1]['total_score'])[0]
        else:
            selected_service = task_analysis['preferred_service']
        
        # Create detailed reasoning observation
        reasoning_details = []
        for service, reasoning in service_reasoning.items():
            reasoning_details.append(f"\n{service} (score: {reasoning['total_score']:.2f}):")
            for factor in reasoning['factors']:
                reasoning_details.append(f"  - {factor}")
        
        observation_content = f"""Service selection analysis completed.
{''.join(reasoning_details)}

Selected service: {selected_service}
Reasoning: {'Highest score among available services' if available_services else 'Fallback to preferred service'}"""
        
        await self._add_observation(
            observation_content,
            {'service_scores': service_reasoning, 'selected': selected_service}
        )
        
        return selected_service
    
    async def _execute_with_reasoning(self, 
                                    task_description: str,
                                    task_analysis: Dict[str, Any],
                                    selected_service: str) -> Dict[str, Any]:
        """Execute the task with reasoning about the process."""
        
        await self._add_action(
            f"Executing task using {selected_service}...\n"
            f"Expected response time: {self.service_knowledge[selected_service]['typical_response_time']}\n"
            f"Service strengths: {', '.join(self.service_knowledge[selected_service]['strengths'])}"
        )
        
        # Create context for the service wrapper
        context = {
            'complexity': task_analysis['complexity'],
            'urgency': task_analysis['urgency'],
            'context_size': task_analysis['context_size'],
            'agent_id': self.agent_id
        }
        
        # Execute with the resilient wrapper
        result = await self.wrapper.execute_with_fallback(
            task_description=task_description,
            task_context=context,
            preferred_service=selected_service
        )
        
        # Observe the execution results
        metadata = result.get('execution_metadata', {})
        actual_service = metadata.get('service_used', selected_service)
        execution_time = metadata.get('total_execution_time', 0)
        fallback_used = metadata.get('fallback_used', False)
        
        observation_content = f"""Task execution completed.
        
Results:
- Actual service used: {actual_service}
- Execution time: {execution_time:.2f}s
- Success: {result.get('success', False)}
- Fallback used: {'Yes' if fallback_used else 'No'}"""
        
        if fallback_used:
            services_attempted = metadata.get('services_attempted', [])
            observation_content += f"\n- Services attempted: {' → '.join(services_attempted)}"
        
        if not result.get('success', False):
            observation_content += f"\n- Error: {result.get('error', 'Unknown error')}"
        
        await self._add_observation(observation_content, {'execution_result': result})
        
        return result
    
    async def _reflect_on_outcome(self, result: Dict[str, Any], intended_service: str):
        """Reflect on the execution outcome and learn from it."""
        
        metadata = result.get('execution_metadata', {})
        actual_service = metadata.get('service_used', intended_service)
        success = result.get('success', False)
        fallback_used = metadata.get('fallback_used', False)
        execution_time = metadata.get('total_execution_time', 0)
        
        reflection_content = f"""Reflecting on task execution:

Service Selection Analysis:
- Intended service: {intended_service}
- Actual service: {actual_service}
- Service selection was {'optimal' if intended_service == actual_service else 'suboptimal'}

Execution Quality:
- Task completed: {'Successfully' if success else 'With errors'}
- Response time: {execution_time:.2f}s ({'Fast' if execution_time < 3 else 'Slow' if execution_time > 8 else 'Moderate'})
- Reliability: {'Good' if not fallback_used else 'Required fallback'}

Learning Points:"""
        
        # Generate learning insights
        if fallback_used:
            reflection_content += f"\n- Primary service ({intended_service}) failed, consider health monitoring"
        
        if not success:
            reflection_content += f"\n- Task failed, may need different approach or service"
        
        if execution_time > 10:
            reflection_content += f"\n- Long execution time, consider faster service for urgent tasks"
        
        if success and intended_service == actual_service:
            reflection_content += f"\n- Service selection was effective for this task type"
        
        await self._add_reflection(reflection_content)
    
    async def _analyze_iteration_needs(self, 
                                     task_description: str,
                                     previous_result: Dict[str, Any],
                                     accumulated_context: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze what needs to be done in the next iteration."""
        
        await self._add_action("Analyzing what went wrong and what needs to be done next...")
        
        # Check why the previous iteration didn't complete the task
        previous_success = previous_result.get('success', False) if previous_result else False
        previous_error = previous_result.get('error', '') if previous_result else ''
        
        # Determine the issue category
        if not previous_success:
            if 'timeout' in previous_error.lower():
                issue_type = 'timeout'
                suggested_action = 'try_different_service'
            elif 'service unavailable' in previous_error.lower():
                issue_type = 'service_unavailable'  
                suggested_action = 'use_fallback_service'
            elif 'complex' in previous_error.lower() or 'difficult' in previous_error.lower():
                issue_type = 'complexity'
                suggested_action = 'break_down_task'
            else:
                issue_type = 'generic_failure'
                suggested_action = 'retry_with_modifications'
        else:
            # Task succeeded but may need additional steps
            response = previous_result.get('response', '')
            if any(phrase in response.lower() for phrase in ['partial', 'incomplete', 'need more', 'additional']):
                issue_type = 'partial_completion'
                suggested_action = 'complete_remaining_parts'
            else:
                issue_type = 'verification_needed'
                suggested_action = 'verify_and_improve'
        
        analysis = {
            'issue_type': issue_type,
            'suggested_action': suggested_action,
            'complexity': accumulated_context.get('task_analysis', {}).get('complexity', 0.5),
            'previous_error': previous_error,
            'iteration_count': len([k for k in accumulated_context.keys() if k.startswith('iteration_')])
        }
        
        await self._add_observation(
            f"Iteration analysis completed:\n"
            f"- Issue type: {issue_type}\n"
            f"- Suggested action: {suggested_action}\n"
            f"- Previous error: {previous_error[:100]}{'...' if len(previous_error) > 100 else ''}\n"
            f"- Iteration count: {analysis['iteration_count']}"
        )
        
        return analysis
    
    async def _plan_iteration_action(self,
                                   task_description: str,
                                   task_analysis: Dict[str, Any],
                                   accumulated_context: Dict[str, Any],
                                   iteration: int) -> Dict[str, Any]:
        """Plan the action for this iteration based on learnings."""
        
        # Extract concrete insights from previous iterations
        previous_insights = []
        for key, ctx in accumulated_context.items():
            if key.startswith('iteration_'):
                if ctx.get('success'):
                    previous_insights.append(f"✓ Iteration succeeded: Got partial result")
                else:
                    error = ctx.get('error', 'Unknown error')[:100]
                    previous_insights.append(f"✗ Iteration failed: {error}")
        
        await self._add_thought(
            f"🎯 ACTION PLANNING for iteration {iteration}:\n\n"
            f"Previous iterations:\n{chr(10).join(previous_insights) if previous_insights else 'This is the first attempt'}\n\n"
            f"Task analysis suggests: {task_analysis.get('suggested_action', 'standard_execution')}\n"
            f"Issue type: {task_analysis.get('issue_type', 'none')}\n\n"
            f"I need to decide on a CONCRETE action that addresses the specific issues found."
        )
        
        suggested_action = task_analysis.get('suggested_action', 'standard_execution')
        
        if suggested_action == 'break_down_task':
            # Break complex task into smaller parts
            action_plan = {
                'type': 'decomposition',
                'approach': 'break_into_subtasks',
                'service_preference': 'claude_code',  # Use most capable for analysis
                'modifications': ['simplify_request', 'focus_on_core_requirement']
            }
        elif suggested_action == 'try_different_service':
            # Try a different service
            previous_services = [
                ctx.get('execution_metadata', {}).get('service_used')
                for k, ctx in accumulated_context.items() 
                if k.startswith('iteration_')
            ]
            available_services = list(self.service_knowledge.keys())
            unused_services = [s for s in available_services if s not in previous_services]
            
            action_plan = {
                'type': 'service_change',
                'approach': 'alternative_service',
                'service_preference': unused_services[0] if unused_services else 'claude_code',
                'modifications': ['retry_with_different_capabilities']
            }
        elif suggested_action == 'complete_remaining_parts':
            # Complete what was left undone
            action_plan = {
                'type': 'completion',
                'approach': 'finish_partial_work',
                'service_preference': accumulated_context.get('task_analysis', {}).get('preferred_service', 'claude_code'),
                'modifications': ['build_on_previous_work', 'focus_on_gaps']
            }
        elif suggested_action == 'verify_and_improve':
            # Verify and potentially improve the result
            action_plan = {
                'type': 'verification',
                'approach': 'quality_check_and_enhancement',
                'service_preference': 'claude_code',  # Use best for verification
                'modifications': ['verify_correctness', 'suggest_improvements']
            }
        else:
            # Standard execution or retry
            action_plan = {
                'type': 'standard',
                'approach': 'direct_execution',
                'service_preference': task_analysis.get('preferred_service', 'claude_code'),
                'modifications': []
            }
        
        await self._add_action(
            f"Action plan created:\n"
            f"- Type: {action_plan['type']}\n"
            f"- Approach: {action_plan['approach']}\n"
            f"- Preferred service: {action_plan['service_preference']}\n"
            f"- Modifications: {', '.join(action_plan['modifications']) if action_plan['modifications'] else 'none'}"
        )
        
        return action_plan
    
    async def _execute_iteration(self,
                               task_description: str,
                               action_plan: Dict[str, Any],
                               accumulated_context: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a single iteration of the reasoning loop."""
        
        # Modify the task description based on the action plan
        modified_task = await self._modify_task_for_iteration(
            task_description, action_plan, accumulated_context
        )
        
        await self._add_action(
            f"Executing iteration with approach: {action_plan['approach']}\n"
            f"PROMPT BEING SENT:\n"
            f"{'='*50}\n"
            f"{modified_task}\n"
            f"{'='*50}"
        )
        
        # Select service based on action plan
        selected_service = await self._select_service_for_iteration(action_plan, accumulated_context)
        
        # Execute with the resilient wrapper
        context = {
            'complexity': accumulated_context.get('task_analysis', {}).get('complexity', 0.5),
            'urgency': accumulated_context.get('task_analysis', {}).get('urgency', 0.5),
            'iteration': len([k for k in accumulated_context.keys() if k.startswith('iteration_')]) + 1,
            'agent_id': self.agent_id,
            'action_plan': action_plan
        }
        
        result = await self.wrapper.execute_with_fallback(
            task_description=modified_task,
            task_context=context,
            preferred_service=selected_service
        )
        
        # Ensure action plan is preserved in the result
        if 'execution_metadata' not in result:
            result['execution_metadata'] = {}
        if 'task_context' not in result['execution_metadata']:
            result['execution_metadata']['task_context'] = {}
        result['execution_metadata']['task_context']['action_plan'] = action_plan
        
        # Observe the results
        metadata = result.get('execution_metadata', {})
        actual_service = metadata.get('service_used', selected_service)
        execution_time = metadata.get('total_execution_time', 0)
        success = result.get('success', False)
        
        # Extract response preview
        response = result.get('response', '')
        response_preview = response[:500] + '...' if len(response) > 500 else response
        
        await self._add_observation(
            f"Iteration execution completed:\n"
            f"- Service used: {actual_service}\n"
            f"- Success: {success}\n"
            f"- Execution time: {execution_time:.2f}s\n"
            f"- Response length: {len(response)}\n"
            f"- Action plan type: {action_plan['type']}\n\n"
            f"RESPONSE RECEIVED:\n"
            f"{'='*50}\n"
            f"{response_preview}\n"
            f"{'='*50}"
        )
        
        return result
    
    async def _modify_task_for_iteration(self,
                                       original_task: str,
                                       action_plan: Dict[str, Any],
                                       accumulated_context: Dict[str, Any]) -> str:
        """Modify the task description based on the iteration's action plan and learnings."""
        
        approach = action_plan.get('approach', 'direct_execution')
        modifications = action_plan.get('modifications', [])
        
        # Extract insights from previous iterations
        previous_errors = []
        previous_successes = []
        partial_results = []
        
        for key, ctx in accumulated_context.items():
            if key.startswith('iteration_'):
                if ctx.get('success'):
                    previous_successes.append(ctx.get('response', '')[:500])
                else:
                    error = ctx.get('error', 'Unknown error')
                    previous_errors.append(error)
                
                # Look for partial results
                response = ctx.get('response', '')
                if response and 'partial' in response.lower():
                    partial_results.append(response)
        
        # Build context-aware task based on approach
        if approach == 'break_into_subtasks':
            # Identify specific areas that failed
            failure_analysis = ""
            if previous_errors:
                failure_analysis = f"\n\nPrevious attempts failed with: {previous_errors[-1][:200]}"
            
            modified_task = f"""The following task is too complex to complete in one step. Please analyze it and create a detailed implementation plan with specific subtasks:

Original task: {original_task}{failure_analysis}

Requirements:
1. Break this into 3-5 concrete, implementable subtasks
2. Order them by dependency
3. For each subtask, specify:
   - What needs to be done
   - Expected inputs/outputs
   - Key considerations
4. Start implementing the FIRST subtask only

Focus on making progress rather than perfection."""
            
        elif approach == 'alternative_service':
            # Provide context about what failed
            service_context = ""
            if previous_errors:
                if 'timeout' in str(previous_errors[-1]).lower():
                    service_context = "\n\nThe previous service timed out. Keep your response concise and focused."
                elif 'context' in str(previous_errors[-1]).lower():
                    service_context = "\n\nThe previous service hit context limits. Focus on the core requirement only."
            
            modified_task = f"""Please complete this task using your specific capabilities:{service_context}

Task: {original_task}

Important: Focus on delivering a working solution, even if simplified. Avoid overengineering."""
            
        elif approach == 'finish_partial_work':
            # Build on what was accomplished
            progress_summary = ""
            if previous_successes:
                progress_summary = f"\n\nWork completed so far:\n{previous_successes[-1][:500]}"
            
            gaps_to_fill = self._identify_gaps(original_task, previous_successes)
            
            modified_task = f"""Continue and complete the following task:{progress_summary}

Original requirement: {original_task}

Still needed:
{gaps_to_fill}

Build upon the existing work. Do not start from scratch."""
            
        elif approach == 'quality_check_and_enhancement':
            # Focus on specific quality aspects
            latest_result = None
            for key in sorted([k for k in accumulated_context.keys() if k.startswith('iteration_')], reverse=True):
                if accumulated_context[key].get('success'):
                    latest_result = accumulated_context[key].get('response', '')
                    break
            
            modified_task = f"""Review and enhance this implementation:

Task: {original_task}

Current implementation:
{latest_result[:1000] if latest_result else 'No implementation found'}

Please:
1. Verify correctness and completeness
2. Identify any missing requirements
3. Add error handling if missing
4. Improve code quality where needed
5. Provide the final, production-ready version"""
            
        else:
            # Direct execution with learned adaptations
            if previous_errors:
                # Learn from errors
                error_context = self._analyze_error_pattern(previous_errors)
                modified_task = f"{original_task}\n\nImportant: {error_context}"
            else:
                modified_task = original_task
                
            if 'simplify_request' in modifications:
                modified_task = f"Implement a minimal but working version of: {original_task}\n\nFocus on core functionality only."
            if 'retry_with_different_capabilities' in modifications:
                modified_task = f"Using your specific strengths, implement: {original_task}\n\nAdapt the approach to your capabilities."
        
        return modified_task
    
    def _identify_gaps(self, original_task: str, previous_successes: List[str]) -> str:
        """Identify what's missing from previous attempts."""
        # Simple heuristic-based gap analysis
        task_lower = original_task.lower()
        completed_content = ' '.join(previous_successes).lower()
        
        gaps = []
        
        # Check for common requirements
        if 'error handling' in task_lower and 'try' not in completed_content and 'except' not in completed_content:
            gaps.append("- Add comprehensive error handling")
        
        if 'test' in task_lower and 'def test' not in completed_content:
            gaps.append("- Add unit tests")
            
        if 'document' in task_lower and 'docstring' not in completed_content:
            gaps.append("- Add documentation and docstrings")
            
        if 'validate' in task_lower and 'validate' not in completed_content:
            gaps.append("- Add input validation")
            
        if 'complete' in task_lower:
            gaps.append("- Ensure all requirements are fully implemented")
            
        return '\n'.join(gaps) if gaps else "- Complete any remaining requirements\n- Ensure production readiness"
    
    def _analyze_error_pattern(self, errors: List[str]) -> str:
        """Analyze error patterns to provide guidance."""
        error_text = ' '.join(errors).lower()
        
        if 'timeout' in error_text:
            return "Previous attempt timed out. Keep implementation concise and avoid complex computations."
        elif 'memory' in error_text or 'oom' in error_text:
            return "Previous attempt had memory issues. Use efficient data structures and avoid loading large datasets."
        elif 'syntax' in error_text:
            return "Previous attempt had syntax errors. Ensure proper code formatting and syntax."
        elif 'import' in error_text:
            return "Previous attempt had import errors. Use only standard library imports unless specified."
        else:
            return "Previous attempts failed. Try a different approach or simplify the solution."
    
    async def _select_service_for_iteration(self,
                                          action_plan: Dict[str, Any],
                                          accumulated_context: Dict[str, Any]) -> str:
        """Select the best service for this iteration."""
        
        preferred = action_plan.get('service_preference', 'claude_code')
        
        # Check if we should avoid services that have already failed
        failed_services = []
        for key, ctx in accumulated_context.items():
            if key.startswith('iteration_') and not ctx.get('success'):
                service_used = ctx.get('execution_metadata', {}).get('service_used')
                if service_used:
                    failed_services.append(service_used)
        
        # If preferred service has failed, choose an alternative
        if preferred in failed_services:
            available_services = [s for s in self.service_knowledge.keys() if s not in failed_services]
            if available_services:
                preferred = available_services[0]
        
        await self._add_thought(
            f"Selected service: {preferred}\n"
            f"Failed services to avoid: {failed_services}\n"
            f"Service selection reasoning: {'Preferred service available' if preferred not in failed_services else 'Switched due to previous failures'}"
        )
        
        return preferred
    
    async def _assess_completion(self,
                               task_description: str,
                               iteration_result: Dict[str, Any],
                               accumulated_context: Dict[str, Any]) -> Dict[str, bool]:
        """Assess whether the task has been completed successfully."""
        
        # More detailed reasoning about completion
        await self._add_thought(
            "🤔 COMPLETION ASSESSMENT:\n"
            "Let me carefully evaluate if the task is truly complete.\n"
            "I need to check:\n"
            "1. Was the iteration successful?\n"
            "2. Does the response address all requirements?\n"
            "3. Is the implementation complete and functional?\n"
            "4. Are there any explicit indicators of incompleteness?"
        )
        
        success = iteration_result.get('success', False)
        response = iteration_result.get('response', '')
        response_lower = response.lower()
        
        # Basic success check
        if not success:
            await self._add_thought(
                f"❌ The iteration failed with error: {iteration_result.get('error', 'Unknown error')}\n"
                f"This means the task is NOT complete and needs another approach."
            )
            return {
                'completed': False,
                'reason': f"Iteration failed: {iteration_result.get('error', 'Unknown error')}"
            }
        
        # Parse task requirements
        task_requirements = self._extract_task_requirements(task_description)
        fulfilled_requirements = self._check_fulfilled_requirements(response, task_requirements)
        
        # Check for completion indicators in the response
        completion_indicators = [
            'completed', 'finished', 'done', 'successfully implemented',
            'task accomplished', 'ready to use', 'fully functional',
            'implementation complete', 'all requirements met'
        ]
        
        incompletion_indicators = [
            'partial', 'incomplete', 'needs more work', 'additional steps',
            'not finished', 'remaining tasks', 'todo', 'future work',
            'still need', 'not implemented', 'missing', 'placeholder'
        ]
        
        # Check for code/implementation patterns
        has_implementation = any(pattern in response for pattern in ['def ', 'class ', 'function ', 'import '])
        has_completion = any(indicator in response_lower for indicator in completion_indicators)
        has_incompletion = any(indicator in response_lower for indicator in incompletion_indicators)
        
        # Check response quality/length
        response_length = len(response)
        is_substantial = response_length > 200
        is_very_detailed = response_length > 1000
        
        # Detailed reasoning
        reasoning_points = []
        completion_score = 0.0
        
        if has_implementation:
            reasoning_points.append("✓ Contains actual implementation code")
            completion_score += 0.3
        else:
            reasoning_points.append("✗ No implementation code found")
            
        if is_substantial:
            reasoning_points.append("✓ Response is substantial in length")
            completion_score += 0.2
        else:
            reasoning_points.append("✗ Response seems too brief")
            
        if has_completion and not has_incompletion:
            reasoning_points.append("✓ Contains completion indicators without incompletion markers")
            completion_score += 0.3
        elif has_incompletion:
            reasoning_points.append("✗ Contains explicit incompletion indicators")
            completion_score -= 0.3
            
        requirement_ratio = fulfilled_requirements / max(1, len(task_requirements))
        if requirement_ratio > 0.8:
            reasoning_points.append(f"✓ Fulfills {fulfilled_requirements}/{len(task_requirements)} requirements")
            completion_score += 0.2
        else:
            reasoning_points.append(f"✗ Only fulfills {fulfilled_requirements}/{len(task_requirements)} requirements")
            
        # Make decision
        if completion_score >= 0.6:
            completion_status = {
                'completed': True,
                'reason': 'Task appears complete based on multiple positive indicators'
            }
            decision = "✅ COMPLETE"
        elif completion_score <= 0.0:
            completion_status = {
                'completed': False,
                'reason': 'Multiple indicators suggest task is incomplete'
            }
            decision = "❌ INCOMPLETE"
        else:
            # Check iteration count
            iteration_count = len([k for k in accumulated_context.keys() if k.startswith('iteration_')])
            if iteration_count >= 3 and completion_score > 0.3:
                completion_status = {
                    'completed': True,
                    'reason': 'Sufficient progress after multiple iterations'
                }
                decision = "✅ COMPLETE (sufficient progress)"
            else:
                completion_status = {
                    'completed': False,
                    'reason': 'Task needs more work to be considered complete'
                }
                decision = "🔄 NEEDS MORE WORK"
        
        # Final assessment thought
        await self._add_thought(
            f"📊 COMPLETION ANALYSIS:\n"
            f"{chr(10).join(reasoning_points)}\n\n"
            f"Completion Score: {completion_score:.2f}/1.0\n"
            f"Decision: {decision}\n"
            f"Reasoning: {completion_status['reason']}"
        )
        
        await self._add_observation(
            f"Completion assessment complete:\n"
            f"- Status: {'Complete' if completion_status['completed'] else 'Incomplete'}\n"
            f"- Score: {completion_score:.2f}\n"
            f"- Key factors: {', '.join(reasoning_points[:2])}"
        )
        
        return completion_status
    
    def _extract_task_requirements(self, task_description: str) -> List[str]:
        """Extract key requirements from task description."""
        requirements = []
        task_lower = task_description.lower()
        
        # Common requirement patterns
        if 'error handling' in task_lower:
            requirements.append('error_handling')
        if 'test' in task_lower:
            requirements.append('testing')
        if 'document' in task_lower:
            requirements.append('documentation')
        if 'validate' in task_lower or 'validation' in task_lower:
            requirements.append('validation')
        if 'complete' in task_lower:
            requirements.append('completeness')
        if 'implement' in task_lower or 'create' in task_lower or 'build' in task_lower:
            requirements.append('implementation')
            
        return requirements if requirements else ['implementation']
    
    def _check_fulfilled_requirements(self, response: str, requirements: List[str]) -> int:
        """Check how many requirements are fulfilled in the response."""
        fulfilled = 0
        response_lower = response.lower()
        
        for req in requirements:
            if req == 'error_handling' and ('try' in response_lower or 'except' in response_lower):
                fulfilled += 1
            elif req == 'testing' and ('test' in response_lower or 'assert' in response_lower):
                fulfilled += 1
            elif req == 'documentation' and ('"""' in response or "'''" in response):
                fulfilled += 1
            elif req == 'validation' and ('validate' in response_lower or 'check' in response_lower):
                fulfilled += 1
            elif req == 'implementation' and ('def ' in response or 'class ' in response):
                fulfilled += 1
            elif req == 'completeness':
                # This is more subjective
                if len(response) > 500:
                    fulfilled += 1
                    
        return fulfilled
    
    async def _reflect_on_full_reasoning_process(self,
                                               task_description: str,
                                               final_result: Dict[str, Any],
                                               accumulated_context: Dict[str, Any],
                                               iterations_used: int):
        """Reflect on the entire multi-step reasoning process."""
        
        iteration_count = len([k for k in accumulated_context.keys() if k.startswith('iteration_')])
        successful_iterations = len([
            k for k, v in accumulated_context.items() 
            if k.startswith('iteration_') and v.get('success', False)
        ])
        
        services_used = []
        for k, v in accumulated_context.items():
            if k.startswith('iteration_'):
                service = v.get('execution_metadata', {}).get('service_used')
                if service:
                    services_used.append(service)
        
        final_success = final_result.get('success', False) if final_result else False
        
        reflection_content = f"""Multi-step reasoning process completed.
        
Process Analysis:
- Total iterations: {iterations_used}
- Successful iterations: {successful_iterations}/{iteration_count}
- Services utilized: {list(set(services_used))}
- Final outcome: {'Success' if final_success else 'Incomplete/Failed'}

Reasoning Quality:
- Problem decomposition: {'Good' if iterations_used > 1 else 'Single-step approach'}
- Service adaptation: {'Effective' if len(set(services_used)) > 1 else 'Single service used'}
- Iterative improvement: {'Demonstrated' if successful_iterations > 1 else 'Limited'}

Learning Points:
- Multi-step reasoning {'was necessary' if iterations_used > 1 else 'was not required'} for this task
- Service selection strategy {'adapted well' if len(set(services_used)) > 1 else 'remained consistent'}
- {'Task completed successfully through iterative approach' if final_success else 'Task may require different approach or additional iterations'}"""
        
        await self._add_reflection(reflection_content)
    
    def _generate_reasoning_summary(self) -> str:
        """Generate a summary of the reasoning process."""
        thoughts = [trace for trace in self.reasoning_traces if trace.step_type == ReACTStep.THOUGHT]
        actions = [trace for trace in self.reasoning_traces if trace.step_type == ReACTStep.ACTION]
        observations = [trace for trace in self.reasoning_traces if trace.step_type == ReACTStep.OBSERVATION]
        reflections = [trace for trace in self.reasoning_traces if trace.step_type == ReACTStep.REFLECTION]
        
        # Count iterations by looking for iteration-specific thoughts
        iteration_thoughts = [t for t in thoughts if 'iteration' in t.content.lower()]
        iterations_used = len(iteration_thoughts)
        
        return f"""Multi-Step Reasoning Summary:
- {len(thoughts)} reasoning steps across {max(1, iterations_used)} iterations
- {len(actions)} actions taken
- {len(observations)} observations made
- {len(reflections)} reflection steps
- Decision process: Iterative Think → Act → Observe → Reflect loop
- Total reasoning trace: {len(self.reasoning_traces)} steps
- Approach: {'Multi-iteration reasoning' if iterations_used > 1 else 'Single-iteration completion'}"""
    
    def get_reasoning_trace_formatted(self, include_prompts: bool = True, max_lines_per_step: int = 50) -> str:
        """Get a formatted version of the reasoning trace for display."""
        formatted_lines = []
        
        for i, trace in enumerate(self.reasoning_traces, 1):
            timestamp = trace.timestamp.strftime("%H:%M:%S")
            
            # Use emojis for different step types
            step_emoji = {
                'Thought': '💭',
                'Action': '⚡',
                'Observation': '👁️',
                'Reflection': '🤔',
                'Final Answer': '🎯'
            }.get(trace.step_type.value, '❓')
            
            formatted_lines.append(f"\n{i}. {step_emoji} {trace.step_type.value} [{timestamp}]")
            formatted_lines.append("─" * 70)
            
            # Format content with proper indentation
            content_lines = trace.content.strip().split('\n')
            
            # Determine if we should show full content
            show_full = (trace.step_type.value in ['Thought', 'Action'] or 
                        (include_prompts and 'PROMPT BEING SENT' in trace.content) or
                        'RESPONSE RECEIVED' in trace.content)
            
            if show_full or len(content_lines) <= max_lines_per_step:
                for line in content_lines:
                    formatted_lines.append(f"   {line}")
            else:
                # Show truncated version
                for line in content_lines[:max_lines_per_step//2]:
                    formatted_lines.append(f"   {line}")
                formatted_lines.append("   ... (truncated) ...")
                for line in content_lines[-5:]:
                    formatted_lines.append(f"   {line}")
            
            if trace.metadata and trace.step_type.value == 'Action':
                # Show key metadata for actions
                if 'analysis' in trace.metadata:
                    analysis = trace.metadata['analysis']
                    formatted_lines.append(f"   📊 Analysis: complexity={analysis.get('complexity', 0):.1f}, preferred_service={analysis.get('preferred_service', 'unknown')}")
        
        return '\n'.join(formatted_lines)


# Example usage and testing
async def demo_react_agent():
    """Demonstrate the ReACT agent."""
    print("🧠 ReACT Agent Demo")
    print("=" * 50)
    
    agent = ReACTAgent()
    
    # Test with different types of tasks
    test_tasks = [
        "Implement a complex SEDD loss function with numerical stability",
        "Quick: Generate a simple unit test for matrix multiplication",
        "Debug the Ray cluster GPU allocation issue that's causing OOM errors"
    ]
    
    for i, task in enumerate(test_tasks, 1):
        print(f"\n🎯 Task {i}: {task}")
        print("=" * 60)
        
        result = await agent.execute_task_with_reasoning(task)
        
        # Show the reasoning trace
        print("\n🧠 Reasoning Trace:")
        print(agent.get_reasoning_trace_formatted())
        
        # Show summary
        print(f"\n📊 Summary:")
        print(f"Service used: {result['service_used']}")
        print(f"Success: {result['task_result'].get('success', False)}")
        print(result['reasoning_summary'])
        
        print("\n" + "="*80)


if __name__ == "__main__":
    asyncio.run(demo_react_agent())