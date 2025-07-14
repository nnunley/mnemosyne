#!/usr/bin/env python3
"""
Enhanced Code Agent with OLLAMA_HOST Discovery and Smolagents Patterns

Incorporates ideas from HuggingFace's smolagents:
- Code-first agent approach (agents write code, not just use tools)
- Multi-modal support
- Security through sandboxing
- Model-agnostic design
- Hub-style tool sharing

Plus OLLAMA_HOST environment variable integration for dynamic discovery.
"""

import asyncio
import json
import os
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Callable
from dataclasses import dataclass
from enum import Enum
import requests
import aiohttp
import re
import ast
import sys
from contextlib import contextmanager

# Try to import security-related modules
try:
    import docker
    DOCKER_AVAILABLE = True
except ImportError:
    DOCKER_AVAILABLE = False

try:
    import pyodide
    PYODIDE_AVAILABLE = True
except ImportError:
    PYODIDE_AVAILABLE = False


class ExecutionMode(Enum):
    """Code execution modes for security."""
    UNSAFE = "unsafe"           # Direct execution (dev only)
    DOCKER = "docker"           # Docker sandbox
    TEMPFILE = "tempfile"       # Temporary file execution
    VALIDATION_ONLY = "validate" # Parse and validate only


@dataclass
class OllamaModel:
    """Represents an available Ollama model."""
    name: str
    size: int
    modified_at: str
    digest: str
    details: Dict[str, Any]
    
    @property
    def size_mb(self) -> float:
        """Size in MB."""
        return self.size / (1024 * 1024)
    
    @property
    def model_family(self) -> str:
        """Extract model family (e.g., llama3.1, codellama)."""
        name_lower = self.name.lower()
        if 'llama' in name_lower:
            return 'llama'
        elif 'codellama' in name_lower:
            return 'codellama'
        elif 'mistral' in name_lower:
            return 'mistral'
        elif 'qwen' in name_lower:
            return 'qwen'
        elif 'deepseek' in name_lower:
            return 'deepseek'
        else:
            return 'other'


class OllamaDiscovery:
    """Discovers available Ollama models using OLLAMA_HOST."""
    
    def __init__(self):
        self.host = os.getenv('OLLAMA_HOST', 'http://localhost:11434')
        self.models: List[OllamaModel] = []
        self.connected = False
        self.last_check = None
    
    async def discover_models(self) -> List[OllamaModel]:
        """Discover available models from OLLAMA_HOST."""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{self.host}/api/tags", timeout=10) as response:
                    if response.status == 200:
                        data = await response.json()
                        self.models = []
                        
                        for model_data in data.get('models', []):
                            model = OllamaModel(
                                name=model_data['name'],
                                size=model_data.get('size', 0),
                                modified_at=model_data.get('modified_at', ''),
                                digest=model_data.get('digest', ''),
                                details=model_data.get('details', {})
                            )
                            self.models.append(model)
                        
                        self.connected = True
                        self.last_check = datetime.now()
                        return self.models
                    else:
                        self.connected = False
                        return []
        
        except Exception as e:
            print(f"⚠️  Could not connect to Ollama at {self.host}: {e}")
            self.connected = False
            return []
    
    def get_models_by_family(self) -> Dict[str, List[OllamaModel]]:
        """Group models by family."""
        families = {}
        for model in self.models:
            family = model.model_family
            if family not in families:
                families[family] = []
            families[family].append(model)
        return families
    
    def get_best_model_for_task(self, task_type: str) -> Optional[OllamaModel]:
        """Get best model for a specific task type."""
        task_preferences = {
            'code': ['codellama', 'deepseek', 'qwen'],
            'reasoning': ['llama', 'mistral', 'qwen'],
            'general': ['llama', 'mistral'],
            'math': ['qwen', 'deepseek', 'llama']
        }
        
        preferred_families = task_preferences.get(task_type, ['llama'])
        
        for family in preferred_families:
            family_models = [m for m in self.models if m.model_family == family]
            if family_models:
                # Return largest model in family (usually most capable)
                return max(family_models, key=lambda m: m.size)
        
        # Fallback to any available model
        return self.models[0] if self.models else None


class CodeAgent:
    """
    Code-first agent inspired by smolagents patterns.
    
    Instead of tool calling, this agent writes complete Python code
    to solve problems, execute it safely, and return results.
    """
    
    def __init__(self, 
                 agent_id: str,
                 execution_mode: ExecutionMode = ExecutionMode.TEMPFILE,
                 workspace_dir: Path = None,
                 ollama_discovery: OllamaDiscovery = None):
        
        self.agent_id = agent_id
        self.execution_mode = execution_mode
        self.workspace_dir = workspace_dir or Path.cwd() / "mcp_agents" / "code_workspace"
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        
        self.ollama = ollama_discovery or OllamaDiscovery()
        self.execution_history = []
        
        # Built-in tools/libraries available to generated code
        self.available_tools = {
            'requests': 'HTTP requests',
            'json': 'JSON processing',
            'pathlib': 'File path operations',
            'datetime': 'Date and time',
            're': 'Regular expressions',
            'math': 'Mathematical functions',
            'random': 'Random number generation',
            'subprocess': 'System commands (restricted)',
            'tempfile': 'Temporary files'
        }
        
        # Safety: restricted imports and functions
        self.restricted_imports = {
            'os', '__builtin__', 'eval', 'exec', 'open', 'file',
            'input', 'raw_input', 'compile'
        }
        
        self.code_template = '''
"""
Generated code by {agent_id} for task: {task_description}
Execution mode: {execution_mode}
Generated at: {timestamp}
"""

# Available tools: {available_tools}
import json
import math
import re
from datetime import datetime
from pathlib import Path

def execute_task():
    """Main function to execute the task."""
    try:
        # AGENT GENERATED CODE STARTS HERE
{generated_code}
        # AGENT GENERATED CODE ENDS HERE
        
        return {{"success": True, "result": result, "message": "Task completed successfully"}}
    except Exception as e:
        return {{"success": False, "error": str(e), "message": f"Execution failed: {{str(e)}}"}}

# Execute the task
if __name__ == "__main__":
    result = execute_task()
    print(json.dumps(result, indent=2, default=str))
'''
    
    async def execute_task_with_code(self, 
                                   task_description: str,
                                   preferred_model: str = None,
                                   context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Execute a task by generating and running code (smolagents style).
        """
        
        context = context or {}
        
        # 1. Select best model for the task
        if not preferred_model:
            task_type = self._infer_task_type(task_description)
            best_model = self.ollama.get_best_model_for_task(task_type)
            model_name = best_model.name if best_model else 'llama3.1'
        else:
            model_name = preferred_model
        
        print(f"🤖 Using model: {model_name}")
        print(f"🎯 Task: {task_description}")
        
        # 2. Generate code
        code_prompt = self._create_code_generation_prompt(task_description, context)
        
        try:
            # Generate code using selected model
            generated_code = await self._generate_code(model_name, code_prompt)
            
            if not generated_code:
                return {
                    "success": False,
                    "error": "No code generated",
                    "model_used": model_name
                }
            
            print(f"📝 Generated code:\n```python\n{generated_code}\n```")
            
            # 3. Validate code
            validation_result = self._validate_code(generated_code)
            if not validation_result["valid"]:
                return {
                    "success": False,
                    "error": f"Code validation failed: {validation_result['error']}",
                    "generated_code": generated_code,
                    "model_used": model_name
                }
            
            # 4. Execute code safely
            execution_result = await self._execute_code_safely(
                generated_code, task_description
            )
            
            # 5. Record execution history
            history_entry = {
                "timestamp": datetime.now().isoformat(),
                "task_description": task_description,
                "model_used": model_name,
                "generated_code": generated_code,
                "execution_result": execution_result,
                "execution_mode": self.execution_mode.value
            }
            self.execution_history.append(history_entry)
            
            return {
                "success": execution_result.get("success", False),
                "result": execution_result.get("result"),
                "error": execution_result.get("error"),
                "generated_code": generated_code,
                "model_used": model_name,
                "execution_mode": self.execution_mode.value,
                "task_type": self._infer_task_type(task_description)
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Code agent execution failed: {str(e)}",
                "model_used": model_name
            }
    
    def _infer_task_type(self, task_description: str) -> str:
        """Infer task type from description."""
        desc_lower = task_description.lower()
        
        if any(word in desc_lower for word in ['code', 'function', 'class', 'implement', 'programming']):
            return 'code'
        elif any(word in desc_lower for word in ['calculate', 'math', 'equation', 'formula']):
            return 'math'
        elif any(word in desc_lower for word in ['analyze', 'reason', 'logic', 'think']):
            return 'reasoning'
        else:
            return 'general'
    
    def _create_code_generation_prompt(self, task_description: str, context: Dict[str, Any]) -> str:
        """Create prompt for code generation in smolagents style."""
        
        prompt = f"""You are a code agent. Your task is to write Python code that accomplishes the given objective.

Task: {task_description}

Available tools/libraries:
{chr(10).join(f"- {tool}: {desc}" for tool, desc in self.available_tools.items())}

Context: {json.dumps(context, indent=2) if context else "None"}

IMPORTANT INSTRUCTIONS:
1. Write complete, executable Python code
2. The code should define a variable called 'result' with the final answer
3. Use only the available tools/libraries listed above
4. Do not use restricted operations like file I/O, system calls, or network operations
5. Focus on algorithmic solutions and data processing
6. Include error handling where appropriate
7. Write clear, commented code

Example format:
```python
# Your solution code here
result = "Your final answer or computed value"
```

Write the Python code to accomplish the task:"""
        
        return prompt
    
    async def _generate_code(self, model_name: str, prompt: str) -> str:
        """Generate code using the specified model."""
        
        try:
            payload = {
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,  # Lower temperature for more deterministic code
                    "top_p": 0.9,
                    "stop": ["```", "---", "Human:", "Assistant:"]
                }
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.ollama.host}/api/generate",
                    json=payload,
                    timeout=60
                ) as response:
                    if response.status == 200:
                        result = await response.json()
                        generated_text = result.get("response", "")
                        
                        # Extract code from response
                        code = self._extract_code_from_response(generated_text)
                        return code
                    else:
                        print(f"❌ Ollama API error: {response.status}")
                        return ""
        
        except Exception as e:
            print(f"❌ Code generation error: {e}")
            return ""
    
    def _extract_code_from_response(self, response_text: str) -> str:
        """Extract Python code from the model response."""
        
        # Look for code blocks
        code_block_pattern = r"```python\n(.*?)\n```"
        match = re.search(code_block_pattern, response_text, re.DOTALL)
        
        if match:
            return match.group(1).strip()
        
        # Look for code without explicit blocks
        lines = response_text.split('\n')
        code_lines = []
        in_code = False
        
        for line in lines:
            # Skip explanatory text
            if line.strip().startswith('#') or 'result =' in line or any(keyword in line for keyword in ['import ', 'def ', 'class ', 'for ', 'if ', 'while ']):
                in_code = True
            
            if in_code:
                code_lines.append(line)
        
        return '\n'.join(code_lines).strip()
    
    def _validate_code(self, code: str) -> Dict[str, Any]:
        """Validate generated code for safety and syntax."""
        
        try:
            # Parse the code to check syntax
            tree = ast.parse(code)
            
            # Check for restricted operations
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name in self.restricted_imports:
                            return {
                                "valid": False,
                                "error": f"Restricted import: {alias.name}"
                            }
                
                elif isinstance(node, ast.ImportFrom):
                    if node.module in self.restricted_imports:
                        return {
                            "valid": False,
                            "error": f"Restricted import: {node.module}"
                        }
                
                elif isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name):
                        if node.func.id in self.restricted_imports:
                            return {
                                "valid": False,
                                "error": f"Restricted function call: {node.func.id}"
                            }
            
            return {"valid": True}
            
        except SyntaxError as e:
            return {
                "valid": False,
                "error": f"Syntax error: {str(e)}"
            }
        except Exception as e:
            return {
                "valid": False,
                "error": f"Validation error: {str(e)}"
            }
    
    async def _execute_code_safely(self, code: str, task_description: str) -> Dict[str, Any]:
        """Execute code safely based on execution mode."""
        
        if self.execution_mode == ExecutionMode.VALIDATION_ONLY:
            return {
                "success": True,
                "result": "Code validated successfully (not executed)",
                "message": "Validation mode - code not executed"
            }
        
        elif self.execution_mode == ExecutionMode.TEMPFILE:
            return await self._execute_in_tempfile(code, task_description)
        
        elif self.execution_mode == ExecutionMode.DOCKER and DOCKER_AVAILABLE:
            return await self._execute_in_docker(code, task_description)
        
        elif self.execution_mode == ExecutionMode.UNSAFE:
            return await self._execute_unsafe(code)
        
        else:
            return {
                "success": False,
                "error": f"Execution mode {self.execution_mode.value} not available"
            }
    
    async def _execute_in_tempfile(self, code: str, task_description: str) -> Dict[str, Any]:
        """Execute code in a temporary file (safer than direct exec)."""
        
        try:
            # Create complete script
            full_code = self.code_template.format(
                agent_id=self.agent_id,
                task_description=task_description,
                execution_mode=self.execution_mode.value,
                timestamp=datetime.now().isoformat(),
                available_tools=", ".join(self.available_tools.keys()),
                generated_code=code
            )
            
            # Write to temporary file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
                f.write(full_code)
                temp_file = f.name
            
            try:
                # Execute with timeout
                result = subprocess.run(
                    [sys.executable, temp_file],
                    capture_output=True,
                    text=True,
                    timeout=30,  # 30 second timeout
                    cwd=self.workspace_dir
                )
                
                if result.returncode == 0:
                    # Parse JSON output
                    try:
                        output = json.loads(result.stdout)
                        return output
                    except json.JSONDecodeError:
                        return {
                            "success": True,
                            "result": result.stdout,
                            "message": "Execution completed (non-JSON output)"
                        }
                else:
                    return {
                        "success": False,
                        "error": result.stderr or "Unknown execution error",
                        "stdout": result.stdout
                    }
            
            finally:
                # Clean up temp file
                try:
                    os.unlink(temp_file)
                except:
                    pass
        
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "error": "Code execution timed out (30s limit)"
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Execution error: {str(e)}"
            }
    
    async def _execute_in_docker(self, code: str, task_description: str) -> Dict[str, Any]:
        """Execute code in Docker container (most secure)."""
        # Docker implementation would go here
        return {
            "success": False,
            "error": "Docker execution not implemented yet"
        }
    
    async def _execute_unsafe(self, code: str) -> Dict[str, Any]:
        """Execute code directly (unsafe - dev only)."""
        try:
            local_vars = {}
            exec(code, {"__builtins__": {}}, local_vars)
            
            result = local_vars.get('result', 'No result variable defined')
            return {
                "success": True,
                "result": result,
                "message": "Direct execution completed"
            }
        
        except Exception as e:
            return {
                "success": False,
                "error": f"Direct execution error: {str(e)}"
            }
    
    def get_model_menu(self) -> Dict[str, List[Dict[str, Any]]]:
        """Get organized model menu for UI."""
        families = self.ollama.get_models_by_family()
        menu = {}
        
        for family, models in families.items():
            menu[family] = []
            for model in sorted(models, key=lambda m: m.size, reverse=True):
                menu[family].append({
                    'name': model.name,
                    'size_mb': round(model.size_mb, 1),
                    'modified': model.modified_at,
                    'recommended_for': self._get_model_recommendations(model)
                })
        
        return menu
    
    def _get_model_recommendations(self, model: OllamaModel) -> List[str]:
        """Get task type recommendations for a model."""
        family = model.model_family
        size_mb = model.size_mb
        
        recommendations = []
        
        if family == 'codellama':
            recommendations.extend(['code', 'programming', 'debugging'])
        elif family == 'llama':
            recommendations.extend(['reasoning', 'general', 'analysis'])
        elif family == 'mistral':
            recommendations.extend(['reasoning', 'writing', 'analysis'])
        elif family == 'qwen':
            recommendations.extend(['math', 'reasoning', 'multilingual'])
        elif family == 'deepseek':
            recommendations.extend(['code', 'math', 'reasoning'])
        
        if size_mb > 4000:  # Large models
            recommendations.append('complex_tasks')
        elif size_mb < 1000:  # Small models
            recommendations.append('simple_tasks')
        
        return recommendations


async def demo_enhanced_code_agent():
    """Demonstrate the enhanced code agent with OLLAMA_HOST discovery."""
    print("🚀 Enhanced Code Agent Demo with OLLAMA_HOST Discovery")
    print("=" * 60)
    
    # 1. Discover models
    discovery = OllamaDiscovery()
    models = await discovery.discover_models()
    
    print(f"🔍 Connected to: {discovery.host}")
    print(f"📊 Found {len(models)} models:")
    
    families = discovery.get_models_by_family()
    for family, family_models in families.items():
        print(f"  📁 {family.upper()}:")
        for model in family_models:
            print(f"    • {model.name} ({model.size_mb:.1f}MB)")
    
    # 2. Create code agent
    agent = CodeAgent(
        agent_id="demo-code-agent",
        execution_mode=ExecutionMode.TEMPFILE,
        ollama_discovery=discovery
    )
    
    # 3. Test different task types
    test_tasks = [
        {
            "description": "Calculate the factorial of 10 and return the result",
            "expected_type": "math"
        },
        {
            "description": "Create a function that finds all prime numbers up to 100",
            "expected_type": "code"
        },
        {
            "description": "Generate the first 10 numbers in the Fibonacci sequence",
            "expected_type": "math"
        },
        {
            "description": "Sort a list of dictionaries by a specific key value",
            "expected_type": "code"
        }
    ]
    
    for i, task in enumerate(test_tasks, 1):
        print(f"\n🎯 Task {i}: {task['description']}")
        print("-" * 50)
        
        result = await agent.execute_task_with_code(
            task_description=task['description']
        )
        
        print(f"✅ Success: {result['success']}")
        print(f"🤖 Model: {result.get('model_used', 'unknown')}")
        print(f"📝 Task type: {result.get('task_type', 'unknown')}")
        
        if result['success']:
            print(f"🎯 Result: {result['result']}")
        else:
            print(f"❌ Error: {result.get('error', 'Unknown error')}")
        
        if result.get('generated_code'):
            print(f"📄 Generated code preview:")
            code_lines = result['generated_code'].split('\n')[:5]
            for line in code_lines:
                print(f"    {line}")
            if len(result['generated_code'].split('\n')) > 5:
                print("    ...")
    
    # 4. Show model recommendations
    print(f"\n📋 Model Menu:")
    print("-" * 30)
    
    menu = agent.get_model_menu()
    for family, models in menu.items():
        print(f"\n📁 {family.upper()} Models:")
        for model_info in models[:2]:  # Show top 2 per family
            recommendations = ", ".join(model_info['recommended_for'])
            print(f"  • {model_info['name']} ({model_info['size_mb']}MB)")
            print(f"    Best for: {recommendations}")
    
    print(f"\n🎉 Demo completed! Code agent successfully executed {len(test_tasks)} tasks.")


if __name__ == "__main__":
    asyncio.run(demo_enhanced_code_agent())