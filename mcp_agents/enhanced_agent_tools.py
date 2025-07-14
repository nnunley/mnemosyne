#!/usr/bin/env python3
"""
Enhanced Agent Tools for Real Code Modifications

Provides local agents (Ollama models) with real tool access for file operations,
code modifications, and system interactions.
"""

import asyncio
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import re

# Try to import Claude Code tools if available
try:
    # These would be the actual Claude Code tool implementations
    from tools import Read, Write, Edit, Bash, Glob, Grep
    CLAUDE_TOOLS_AVAILABLE = True
except ImportError:
    CLAUDE_TOOLS_AVAILABLE = False


class LocalAgentToolkit:
    """
    Toolkit that provides local agents with real tool capabilities
    for code modifications and file operations.
    """
    
    def __init__(self, workspace_dir: Path = None, safe_mode: bool = True):
        self.workspace_dir = workspace_dir or Path.cwd()
        self.safe_mode = safe_mode  # Restrict operations to workspace
        self.allowed_extensions = {'.py', '.js', '.ts', '.md', '.txt', '.json', '.yaml', '.yml'}
        
    async def read_file(self, file_path: str) -> Dict[str, Any]:
        """Read a file and return its contents."""
        try:
            path = Path(file_path)
            
            # Safety check
            if self.safe_mode and not self._is_safe_path(path):
                return {
                    'success': False,
                    'error': f'Access denied to path outside workspace: {file_path}'
                }
            
            if not path.exists():
                return {
                    'success': False,
                    'error': f'File not found: {file_path}'
                }
            
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            return {
                'success': True,
                'content': content,
                'lines': len(content.splitlines()),
                'size': len(content)
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'Error reading file: {str(e)}'
            }
    
    async def write_file(self, file_path: str, content: str, create_dirs: bool = True) -> Dict[str, Any]:
        """Write content to a file."""
        try:
            path = Path(file_path)
            
            # Safety checks
            if self.safe_mode and not self._is_safe_path(path):
                return {
                    'success': False,
                    'error': f'Access denied to path outside workspace: {file_path}'
                }
            
            if not self._is_allowed_extension(path):
                return {
                    'success': False,
                    'error': f'File type not allowed: {path.suffix}'
                }
            
            # Create directories if needed
            if create_dirs:
                path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(path, 'w', encoding='utf-8') as f:
                f.write(content)
            
            return {
                'success': True,
                'message': f'File written successfully: {file_path}',
                'size': len(content)
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'Error writing file: {str(e)}'
            }
    
    async def edit_file(self, file_path: str, old_string: str, new_string: str) -> Dict[str, Any]:
        """Edit a file by replacing old_string with new_string."""
        try:
            path = Path(file_path)
            
            # Safety check
            if self.safe_mode and not self._is_safe_path(path):
                return {
                    'success': False,
                    'error': f'Access denied to path outside workspace: {file_path}'
                }
            
            if not path.exists():
                return {
                    'success': False,
                    'error': f'File not found: {file_path}'
                }
            
            # Read current content
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Check if old_string exists
            if old_string not in content:
                return {
                    'success': False,
                    'error': f'String not found in file: {old_string[:50]}...'
                }
            
            # Perform replacement
            new_content = content.replace(old_string, new_string)
            
            # Write back
            with open(path, 'w', encoding='utf-8') as f:
                f.write(new_content)
            
            return {
                'success': True,
                'message': f'File edited successfully: {file_path}',
                'changes': content.count(old_string)
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'Error editing file: {str(e)}'
            }
    
    async def list_files(self, directory: str = ".", pattern: str = "*") -> Dict[str, Any]:
        """List files in a directory with optional pattern matching."""
        try:
            dir_path = Path(directory)
            
            # Safety check
            if self.safe_mode and not self._is_safe_path(dir_path):
                return {
                    'success': False,
                    'error': f'Access denied to directory outside workspace: {directory}'
                }
            
            if not dir_path.exists():
                return {
                    'success': False,
                    'error': f'Directory not found: {directory}'
                }
            
            # Use glob pattern matching
            files = list(dir_path.glob(pattern))
            
            # Filter and format results
            result_files = []
            for file_path in sorted(files):
                if file_path.is_file():
                    result_files.append({
                        'name': file_path.name,
                        'path': str(file_path),
                        'size': file_path.stat().st_size,
                        'extension': file_path.suffix
                    })
            
            return {
                'success': True,
                'files': result_files,
                'count': len(result_files)
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'Error listing files: {str(e)}'
            }
    
    async def run_command(self, command: str, timeout: int = 30) -> Dict[str, Any]:
        """Run a shell command (restricted in safe mode)."""
        try:
            if self.safe_mode:
                # Only allow safe commands in safe mode
                safe_commands = {'ls', 'cat', 'head', 'tail', 'grep', 'find', 'wc', 'python', 'node', 'npm'}
                cmd_parts = command.split()
                if not cmd_parts or cmd_parts[0] not in safe_commands:
                    return {
                        'success': False,
                        'error': f'Command not allowed in safe mode: {cmd_parts[0] if cmd_parts else "empty"}'
                    }
            
            # Run command with timeout
            process = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self.workspace_dir
            )
            
            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(), 
                    timeout=timeout
                )
            except asyncio.TimeoutError:
                process.kill()
                return {
                    'success': False,
                    'error': f'Command timed out after {timeout} seconds'
                }
            
            return {
                'success': process.returncode == 0,
                'returncode': process.returncode,
                'stdout': stdout.decode('utf-8'),
                'stderr': stderr.decode('utf-8')
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'Error running command: {str(e)}'
            }
    
    async def search_in_files(self, pattern: str, directory: str = ".", file_pattern: str = "*.py") -> Dict[str, Any]:
        """Search for a pattern in files."""
        try:
            dir_path = Path(directory)
            
            # Safety check
            if self.safe_mode and not self._is_safe_path(dir_path):
                return {
                    'success': False,
                    'error': f'Access denied to directory outside workspace: {directory}'
                }
            
            matches = []
            files = list(dir_path.glob(f"**/{file_pattern}"))
            
            for file_path in files:
                if file_path.is_file():
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            lines = f.readlines()
                        
                        for line_num, line in enumerate(lines, 1):
                            if re.search(pattern, line):
                                matches.append({
                                    'file': str(file_path),
                                    'line': line_num,
                                    'content': line.strip(),
                                    'match': pattern
                                })
                    except (UnicodeDecodeError, PermissionError):
                        continue  # Skip binary or inaccessible files
            
            return {
                'success': True,
                'matches': matches,
                'count': len(matches)
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'Error searching files: {str(e)}'
            }
    
    def _is_safe_path(self, path: Path) -> bool:
        """Check if path is within the allowed workspace."""
        try:
            resolved_path = path.resolve()
            workspace_resolved = self.workspace_dir.resolve()
            return str(resolved_path).startswith(str(workspace_resolved))
        except:
            return False
    
    def _is_allowed_extension(self, path: Path) -> bool:
        """Check if file extension is allowed."""
        return path.suffix.lower() in self.allowed_extensions


class EnhancedOllamaService:
    """
    Enhanced Ollama service with real tool access for code modifications.
    """
    
    def __init__(self, base_url: str = "http://localhost:11434", workspace_dir: Path = None):
        self.base_url = base_url
        self.toolkit = LocalAgentToolkit(workspace_dir)
        self.available_models = {}
        
        # Try to initialize with real Ollama connection
        try:
            import requests
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get('models', [])
                for model in models:
                    self.available_models[model['name']] = model
                self.connected = True
            else:
                self.connected = False
        except:
            self.connected = False
    
    async def generate_with_tools(self, 
                                 model: str, 
                                 prompt: str, 
                                 enable_tools: bool = True,
                                 **kwargs) -> Dict[str, Any]:
        """
        Generate response with optional tool usage.
        
        This method can analyze the prompt and decide whether to use tools
        for code modifications.
        """
        
        start_time = asyncio.get_event_loop().time()
        
        # Check if this is a code modification request
        tool_requests = self._extract_tool_requests(prompt)
        
        if enable_tools and tool_requests:
            # Execute tools first
            tool_results = []
            for tool_request in tool_requests:
                result = await self._execute_tool_request(tool_request)
                tool_results.append(result)
            
            # Generate response incorporating tool results
            enhanced_prompt = self._create_enhanced_prompt(prompt, tool_results)
            response = await self._generate_response(model, enhanced_prompt, **kwargs)
            
            # Add tool execution info to response
            response['tool_results'] = tool_results
            response['tools_used'] = len(tool_results)
        else:
            # Regular generation without tools
            response = await self._generate_response(model, prompt, **kwargs)
            response['tool_results'] = []
            response['tools_used'] = 0
        
        response['execution_time'] = asyncio.get_event_loop().time() - start_time
        return response
    
    def _extract_tool_requests(self, prompt: str) -> List[Dict[str, Any]]:
        """Extract tool requests from the prompt."""
        tool_requests = []
        
        # Look for common patterns that indicate tool usage
        patterns = {
            'read_file': r'(?:read|show|display|get)\s+(?:file|contents?)\s+[\'"`]?([^\'"`\s]+)[\'"`]?',
            'write_file': r'(?:write|create|save)\s+(?:file|to)\s+[\'"`]?([^\'"`\s]+)[\'"`]?',
            'edit_file': r'(?:edit|modify|change|replace)\s+(?:in\s+)?[\'"`]?([^\'"`\s]+)[\'"`]?',
            'list_files': r'(?:list|show|find)\s+(?:files|directory|dir)',
            'search': r'(?:search|find|grep)\s+[\'"`]?([^\'"`\s]+)[\'"`]?'
        }
        
        for tool_type, pattern in patterns.items():
            matches = re.finditer(pattern, prompt, re.IGNORECASE)
            for match in matches:
                if tool_type in ['read_file', 'write_file', 'edit_file']:
                    tool_requests.append({
                        'type': tool_type,
                        'file_path': match.group(1)
                    })
                elif tool_type == 'search':
                    tool_requests.append({
                        'type': 'search',
                        'pattern': match.group(1)
                    })
                elif tool_type == 'list_files':
                    tool_requests.append({
                        'type': 'list_files'
                    })
        
        return tool_requests
    
    async def _execute_tool_request(self, tool_request: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a specific tool request."""
        tool_type = tool_request['type']
        
        try:
            if tool_type == 'read_file':
                return await self.toolkit.read_file(tool_request['file_path'])
            
            elif tool_type == 'write_file':
                # For write operations, we need content from the prompt
                # This is a simplified approach - in practice, you'd parse content from prompt
                return {
                    'success': False,
                    'error': 'Write operations require content specification'
                }
            
            elif tool_type == 'edit_file':
                # Similar to write - would need to parse old/new strings from prompt
                return {
                    'success': False,
                    'error': 'Edit operations require old/new string specification'
                }
            
            elif tool_type == 'list_files':
                return await self.toolkit.list_files()
            
            elif tool_type == 'search':
                return await self.toolkit.search_in_files(tool_request['pattern'])
            
            else:
                return {
                    'success': False,
                    'error': f'Unknown tool type: {tool_type}'
                }
        
        except Exception as e:
            return {
                'success': False,
                'error': f'Tool execution error: {str(e)}'
            }
    
    def _create_enhanced_prompt(self, original_prompt: str, tool_results: List[Dict[str, Any]]) -> str:
        """Create an enhanced prompt incorporating tool results."""
        enhanced_parts = [original_prompt]
        
        if tool_results:
            enhanced_parts.append("\n\nTool Execution Results:")
            for i, result in enumerate(tool_results, 1):
                enhanced_parts.append(f"\nTool {i}: {json.dumps(result, indent=2)}")
        
        return "\n".join(enhanced_parts)
    
    async def _generate_response(self, model: str, prompt: str, **kwargs) -> Dict[str, Any]:
        """Generate the actual LLM response."""
        if self.connected:
            # Use real Ollama connection
            try:
                import aiohttp
                
                payload = {
                    'model': model,
                    'prompt': prompt,
                    'stream': False,
                    **kwargs
                }
                
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        f"{self.base_url}/api/generate",
                        json=payload
                    ) as response:
                        if response.status == 200:
                            result = await response.json()
                            return {
                                'success': True,
                                'response': result.get('response', ''),
                                'model_used': model,
                                'service': 'ollama_enhanced'
                            }
                        else:
                            return {
                                'success': False,
                                'error': f'Ollama API error: {await response.text()}'
                            }
            
            except Exception as e:
                return {
                    'success': False,
                    'error': f'Connection error: {str(e)}'
                }
        else:
            # Mock response for demonstration
            await asyncio.sleep(1.0)  # Simulate processing
            return {
                'success': True,
                'response': f"[Enhanced Ollama {model}] Processed request with tools: {prompt[:100]}...",
                'model_used': model,
                'service': 'ollama_enhanced'
            }


# Example usage and testing
async def demo_enhanced_tools():
    """Demonstrate enhanced tool capabilities."""
    print("🛠️  Enhanced Agent Tools Demo")
    print("=" * 50)
    
    # Initialize toolkit
    workspace = Path.cwd() / "mcp_agents" / "test_workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    
    toolkit = LocalAgentToolkit(workspace)
    
    # Test file operations
    print("\n📝 Testing File Operations:")
    
    # Create a test file
    test_content = '''def add_numbers(a, b):
    """Add two numbers together."""
    return a + b

def multiply_numbers(a, b):
    """Multiply two numbers."""
    return a * b
'''
    
    result = await toolkit.write_file(str(workspace / "test_functions.py"), test_content)
    print(f"Write result: {result}")
    
    # Read the file
    test_file_path = str(workspace / "test_functions.py")
    result = await toolkit.read_file(test_file_path)
    print(f"Read result: Success={result['success']}, Lines={result.get('lines', 0)}")
    
    # Edit the file
    result = await toolkit.edit_file(
        test_file_path,
        "def multiply_numbers(a, b):",
        "def multiply_numbers(x, y):"
    )
    print(f"Edit result: {result}")
    
    # Search in files
    result = await toolkit.search_in_files("def.*numbers", str(workspace), "*.py")
    print(f"Search result: Found {result.get('count', 0)} matches")
    
    # Test enhanced Ollama service
    print("\n🤖 Testing Enhanced Ollama Service:")
    
    service = EnhancedOllamaService(workspace_dir=workspace)
    
    # Test with tool usage
    prompt = "Show me the contents of test_functions.py and then explain what it does"
    result = await service.generate_with_tools("llama3.1", prompt)
    
    print(f"Service result: Success={result['success']}")
    print(f"Tools used: {result.get('tools_used', 0)}")
    print(f"Response: {result.get('response', '')[:100]}...")


if __name__ == "__main__":
    asyncio.run(demo_enhanced_tools())