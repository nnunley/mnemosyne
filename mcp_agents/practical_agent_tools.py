#!/usr/bin/env python3
"""
Practical Agent Tools Based on Claude Code's Capabilities

This implements the essential tools that agents actually need, based on
what Claude Code can do. Each tool is designed to be called from generated
code or directly by agents.
"""

import asyncio
import json
import subprocess
import tempfile
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import re
import os
import mimetypes
import hashlib

# Import parsing and processing tools
try:
    import ast
    import csv
    import sqlite3
    AST_AVAILABLE = True
except ImportError:
    AST_AVAILABLE = False

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False


class ToolResult:
    """Standardized tool result format."""
    
    def __init__(self, success: bool, data: Any = None, error: str = None, metadata: Dict = None):
        self.success = success
        self.data = data
        self.error = error
        self.metadata = metadata or {}
        self.timestamp = datetime.now()
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'success': self.success,
            'data': self.data,
            'error': self.error,
            'metadata': self.metadata,
            'timestamp': self.timestamp.isoformat()
        }


class FileOperations:
    """File operations - core functionality that agents need."""
    
    def __init__(self, workspace_dir: Path):
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
    
    def read_file(self, file_path: str, encoding: str = 'utf-8') -> ToolResult:
        """Read a file and return its contents."""
        try:
            path = self._resolve_path(file_path)
            
            if not path.exists():
                return ToolResult(False, error=f"File not found: {file_path}")
            
            # Handle different file types
            if path.suffix.lower() in ['.png', '.jpg', '.jpeg', '.gif', '.bmp']:
                return ToolResult(False, error="Binary image files not supported for reading")
            
            with open(path, 'r', encoding=encoding) as f:
                content = f.read()
            
            return ToolResult(
                True, 
                data={
                    'content': content,
                    'lines': len(content.splitlines()),
                    'size': len(content),
                    'encoding': encoding
                },
                metadata={'file_path': str(path), 'file_type': path.suffix}
            )
            
        except UnicodeDecodeError:
            # Try binary read for non-text files
            try:
                with open(path, 'rb') as f:
                    content = f.read()
                return ToolResult(
                    True,
                    data={
                        'content': content.hex(),
                        'size': len(content),
                        'encoding': 'binary'
                    },
                    metadata={'file_path': str(path), 'file_type': 'binary'}
                )
            except Exception as e:
                return ToolResult(False, error=f"Could not read file: {str(e)}")
        
        except Exception as e:
            return ToolResult(False, error=f"File read error: {str(e)}")
    
    def write_file(self, file_path: str, content: str, encoding: str = 'utf-8', create_dirs: bool = True) -> ToolResult:
        """Write content to a file."""
        try:
            path = self._resolve_path(file_path)
            
            if create_dirs:
                path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(path, 'w', encoding=encoding) as f:
                f.write(content)
            
            return ToolResult(
                True,
                data={
                    'file_path': str(path),
                    'size': len(content),
                    'lines': len(content.splitlines())
                },
                metadata={'operation': 'write', 'encoding': encoding}
            )
            
        except Exception as e:
            return ToolResult(False, error=f"File write error: {str(e)}")
    
    def edit_file(self, file_path: str, old_text: str, new_text: str) -> ToolResult:
        """Edit a file by replacing text."""
        try:
            # First read the file
            read_result = self.read_file(file_path)
            if not read_result.success:
                return read_result
            
            content = read_result.data['content']
            
            if old_text not in content:
                return ToolResult(False, error=f"Text not found in file: {old_text[:50]}...")
            
            # Replace text
            new_content = content.replace(old_text, new_text)
            
            # Write back
            write_result = self.write_file(file_path, new_content)
            if write_result.success:
                write_result.metadata['operation'] = 'edit'
                write_result.metadata['changes'] = content.count(old_text)
            
            return write_result
            
        except Exception as e:
            return ToolResult(False, error=f"File edit error: {str(e)}")
    
    def list_files(self, directory: str = ".", pattern: str = "*", recursive: bool = False) -> ToolResult:
        """List files in a directory."""
        try:
            dir_path = self._resolve_path(directory)
            
            if not dir_path.exists():
                return ToolResult(False, error=f"Directory not found: {directory}")
            
            if not dir_path.is_dir():
                return ToolResult(False, error=f"Not a directory: {directory}")
            
            # Use glob to find files
            if recursive:
                files = list(dir_path.rglob(pattern))
            else:
                files = list(dir_path.glob(pattern))
            
            file_info = []
            for file_path in sorted(files):
                if file_path.is_file():
                    stat = file_path.stat()
                    file_info.append({
                        'name': file_path.name,
                        'path': str(file_path.relative_to(self.workspace_dir)),
                        'size': stat.st_size,
                        'modified': datetime.fromtimestamp(stat.st_mtime).isoformat(),
                        'extension': file_path.suffix,
                        'mime_type': mimetypes.guess_type(file_path)[0]
                    })
            
            return ToolResult(
                True,
                data={'files': file_info, 'count': len(file_info)},
                metadata={'directory': str(dir_path), 'pattern': pattern, 'recursive': recursive}
            )
            
        except Exception as e:
            return ToolResult(False, error=f"List files error: {str(e)}")
    
    def search_in_files(self, pattern: str, directory: str = ".", file_pattern: str = "*.py", case_sensitive: bool = False) -> ToolResult:
        """Search for text patterns in files."""
        try:
            dir_path = self._resolve_path(directory)
            
            if not dir_path.exists():
                return ToolResult(False, error=f"Directory not found: {directory}")
            
            # Get files to search
            files = list(dir_path.rglob(file_pattern))
            
            matches = []
            flags = 0 if case_sensitive else re.IGNORECASE
            regex = re.compile(pattern, flags)
            
            for file_path in files:
                if file_path.is_file():
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            lines = f.readlines()
                        
                        for line_num, line in enumerate(lines, 1):
                            if regex.search(line):
                                matches.append({
                                    'file': str(file_path.relative_to(self.workspace_dir)),
                                    'line': line_num,
                                    'content': line.strip(),
                                    'match': pattern
                                })
                    except (UnicodeDecodeError, PermissionError):
                        continue  # Skip binary or inaccessible files
            
            return ToolResult(
                True,
                data={'matches': matches, 'count': len(matches)},
                metadata={'pattern': pattern, 'files_searched': len(files)}
            )
            
        except Exception as e:
            return ToolResult(False, error=f"Search error: {str(e)}")
    
    def _resolve_path(self, path: str) -> Path:
        """Resolve a path relative to workspace."""
        path_obj = Path(path)
        if path_obj.is_absolute():
            # Ensure it's within workspace
            try:
                resolved = path_obj.resolve()
                workspace_resolved = self.workspace_dir.resolve()
                if not str(resolved).startswith(str(workspace_resolved)):
                    raise ValueError("Path outside workspace")
                return resolved
            except:
                raise ValueError("Invalid absolute path")
        else:
            return self.workspace_dir / path_obj


class CommandOperations:
    """Command execution - based on Bash tool capabilities."""
    
    def __init__(self, workspace_dir: Path):
        self.workspace_dir = Path(workspace_dir)
        
        # Safe commands that are generally allowed
        self.safe_commands = {
            'ls', 'cat', 'head', 'tail', 'grep', 'find', 'wc', 'sort', 'uniq',
            'python', 'python3', 'node', 'npm', 'pip', 'git', 'curl', 'wget'
        }
    
    def run_command(self, command: str, timeout: int = 30, capture_output: bool = True) -> ToolResult:
        """Run a shell command safely."""
        try:
            # Basic safety check
            cmd_parts = command.split()
            if not cmd_parts:
                return ToolResult(False, error="Empty command")
            
            base_command = cmd_parts[0]
            if base_command not in self.safe_commands:
                return ToolResult(False, error=f"Command not allowed: {base_command}")
            
            # Run command
            if capture_output:
                result = subprocess.run(
                    command,
                    shell=True,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    cwd=self.workspace_dir
                )
                
                return ToolResult(
                    result.returncode == 0,
                    data={
                        'stdout': result.stdout,
                        'stderr': result.stderr,
                        'returncode': result.returncode
                    },
                    error=result.stderr if result.returncode != 0 else None,
                    metadata={'command': command, 'timeout': timeout}
                )
            else:
                # For commands that need interactive mode
                result = subprocess.run(
                    command,
                    shell=True,
                    timeout=timeout,
                    cwd=self.workspace_dir
                )
                
                return ToolResult(
                    result.returncode == 0,
                    data={'returncode': result.returncode},
                    error=f"Command failed with code {result.returncode}" if result.returncode != 0 else None,
                    metadata={'command': command, 'timeout': timeout}
                )
                
        except subprocess.TimeoutExpired:
            return ToolResult(False, error=f"Command timed out after {timeout} seconds")
        except Exception as e:
            return ToolResult(False, error=f"Command execution error: {str(e)}")


class CodeAnalysis:
    """Code analysis tools - based on what Claude Code can do."""
    
    def analyze_python_file(self, file_path: str) -> ToolResult:
        """Analyze a Python file for structure and complexity."""
        try:
            file_ops = FileOperations(Path.cwd())
            read_result = file_ops.read_file(file_path)
            
            if not read_result.success:
                return read_result
            
            code = read_result.data['content']
            
            # Parse AST
            tree = ast.parse(code)
            
            # Analyze structure
            analysis = {
                'functions': [],
                'classes': [],
                'imports': [],
                'complexity_score': 0,
                'lines_of_code': len([line for line in code.splitlines() if line.strip()]),
                'docstrings': []
            }
            
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    analysis['functions'].append({
                        'name': node.name,
                        'line': node.lineno,
                        'args': [arg.arg for arg in node.args.args],
                        'docstring': ast.get_docstring(node)
                    })
                    analysis['complexity_score'] += 1
                
                elif isinstance(node, ast.ClassDef):
                    analysis['classes'].append({
                        'name': node.name,
                        'line': node.lineno,
                        'methods': [n.name for n in node.body if isinstance(n, ast.FunctionDef)],
                        'docstring': ast.get_docstring(node)
                    })
                    analysis['complexity_score'] += 2
                
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        analysis['imports'].append({
                            'type': 'import',
                            'name': alias.name,
                            'alias': alias.asname,
                            'line': node.lineno
                        })
                
                elif isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        analysis['imports'].append({
                            'type': 'from_import',
                            'module': node.module,
                            'name': alias.name,
                            'alias': alias.asname,
                            'line': node.lineno
                        })
                
                # Count control flow for complexity
                elif isinstance(node, (ast.If, ast.For, ast.While, ast.Try)):
                    analysis['complexity_score'] += 1
            
            return ToolResult(
                True,
                data=analysis,
                metadata={'file_path': file_path, 'analysis_type': 'python_ast'}
            )
            
        except SyntaxError as e:
            return ToolResult(False, error=f"Python syntax error: {str(e)}")
        except Exception as e:
            return ToolResult(False, error=f"Code analysis error: {str(e)}")
    
    def find_code_patterns(self, directory: str = ".", pattern_type: str = "functions") -> ToolResult:
        """Find code patterns across files."""
        try:
            patterns = {
                'functions': r'def\s+(\w+)\s*\(',
                'classes': r'class\s+(\w+)\s*[\(:]',
                'imports': r'(?:from\s+\w+\s+)?import\s+(\w+)',
                'comments': r'#\s*(.*)',
                'todos': r'#\s*TODO\s*:?\s*(.*)',
                'fixmes': r'#\s*FIXME\s*:?\s*(.*)'
            }
            
            if pattern_type not in patterns:
                return ToolResult(False, error=f"Unknown pattern type: {pattern_type}")
            
            pattern = patterns[pattern_type]
            
            file_ops = FileOperations(Path(directory))
            search_result = file_ops.search_in_files(pattern, directory, "*.py")
            
            if not search_result.success:
                return search_result
            
            # Process matches to extract the captured groups
            processed_matches = []
            for match in search_result.data['matches']:
                regex_match = re.search(pattern, match['content'])
                if regex_match:
                    processed_matches.append({
                        'file': match['file'],
                        'line': match['line'],
                        'content': match['content'],
                        'captured': regex_match.group(1) if regex_match.groups() else match['content']
                    })
            
            return ToolResult(
                True,
                data={
                    'pattern_type': pattern_type,
                    'matches': processed_matches,
                    'count': len(processed_matches)
                },
                metadata={'directory': directory, 'pattern': pattern}
            )
            
        except Exception as e:
            return ToolResult(False, error=f"Pattern search error: {str(e)}")


class DataProcessing:
    """Data processing tools - useful for agents working with data."""
    
    def parse_json(self, data: Union[str, dict]) -> ToolResult:
        """Parse and validate JSON data."""
        try:
            if isinstance(data, str):
                parsed = json.loads(data)
            else:
                parsed = data
            
            # Analyze structure
            analysis = {
                'type': type(parsed).__name__,
                'size': len(str(parsed)),
                'keys': list(parsed.keys()) if isinstance(parsed, dict) else None,
                'length': len(parsed) if isinstance(parsed, (list, dict)) else None
            }
            
            return ToolResult(
                True,
                data={'parsed': parsed, 'analysis': analysis},
                metadata={'data_type': 'json'}
            )
            
        except json.JSONDecodeError as e:
            return ToolResult(False, error=f"JSON parse error: {str(e)}")
        except Exception as e:
            return ToolResult(False, error=f"Data processing error: {str(e)}")
    
    def parse_csv(self, file_path: str, has_header: bool = True) -> ToolResult:
        """Parse CSV file."""
        try:
            file_ops = FileOperations(Path.cwd())
            read_result = file_ops.read_file(file_path)
            
            if not read_result.success:
                return read_result
            
            content = read_result.data['content']
            
            # Parse CSV
            reader = csv.reader(content.splitlines())
            rows = list(reader)
            
            if not rows:
                return ToolResult(False, error="Empty CSV file")
            
            data = {
                'rows': rows,
                'row_count': len(rows),
                'column_count': len(rows[0]) if rows else 0
            }
            
            if has_header:
                data['headers'] = rows[0]
                data['data_rows'] = rows[1:]
                data['data_row_count'] = len(rows) - 1
            
            return ToolResult(
                True,
                data=data,
                metadata={'file_path': file_path, 'has_header': has_header}
            )
            
        except Exception as e:
            return ToolResult(False, error=f"CSV parse error: {str(e)}")
    
    def analyze_text(self, text: str) -> ToolResult:
        """Analyze text for basic statistics."""
        try:
            lines = text.splitlines()
            words = text.split()
            
            analysis = {
                'character_count': len(text),
                'word_count': len(words),
                'line_count': len(lines),
                'paragraph_count': len([p for p in text.split('\n\n') if p.strip()]),
                'avg_words_per_line': len(words) / len(lines) if lines else 0,
                'longest_line': max(len(line) for line in lines) if lines else 0,
                'unique_words': len(set(word.lower().strip('.,!?;:') for word in words)),
                'reading_time_minutes': len(words) / 200  # Assume 200 WPM reading speed
            }
            
            return ToolResult(
                True,
                data=analysis,
                metadata={'text_length': len(text)}
            )
            
        except Exception as e:
            return ToolResult(False, error=f"Text analysis error: {str(e)}")


class WebOperations:
    """Web operations - based on WebFetch capabilities."""
    
    def fetch_url(self, url: str, timeout: int = 30) -> ToolResult:
        """Fetch content from a URL."""
        if not REQUESTS_AVAILABLE:
            return ToolResult(False, error="requests library not available")
        
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            
            content_type = response.headers.get('content-type', '')
            
            data = {
                'content': response.text,
                'status_code': response.status_code,
                'headers': dict(response.headers),
                'content_type': content_type,
                'size': len(response.content)
            }
            
            return ToolResult(
                True,
                data=data,
                metadata={'url': url, 'timeout': timeout}
            )
            
        except requests.RequestException as e:
            return ToolResult(False, error=f"Web fetch error: {str(e)}")
        except Exception as e:
            return ToolResult(False, error=f"URL processing error: {str(e)}")


class ToolRegistry:
    """Registry of all available tools for agents."""
    
    def __init__(self, workspace_dir: Path = None):
        self.workspace_dir = workspace_dir or Path.cwd() / "agent_workspace"
        
        # Initialize tool categories
        self.file_ops = FileOperations(self.workspace_dir)
        self.cmd_ops = CommandOperations(self.workspace_dir)
        self.code_analysis = CodeAnalysis()
        self.data_processing = DataProcessing()
        self.web_ops = WebOperations()
        
        # Tool registry
        self.tools = {
            # File operations
            'read_file': self.file_ops.read_file,
            'write_file': self.file_ops.write_file,
            'edit_file': self.file_ops.edit_file,
            'list_files': self.file_ops.list_files,
            'search_in_files': self.file_ops.search_in_files,
            
            # Command operations
            'run_command': self.cmd_ops.run_command,
            
            # Code analysis
            'analyze_python_file': self.code_analysis.analyze_python_file,
            'find_code_patterns': self.code_analysis.find_code_patterns,
            
            # Data processing
            'parse_json': self.data_processing.parse_json,
            'parse_csv': self.data_processing.parse_csv,
            'analyze_text': self.data_processing.analyze_text,
            
            # Web operations
            'fetch_url': self.web_ops.fetch_url,
        }
    
    def get_tool(self, tool_name: str):
        """Get a tool by name."""
        return self.tools.get(tool_name)
    
    def list_tools(self) -> Dict[str, Dict[str, str]]:
        """List all available tools with descriptions."""
        tool_descriptions = {
            'read_file': {
                'category': 'File Operations',
                'description': 'Read content from a file',
                'params': 'file_path: str, encoding: str = "utf-8"'
            },
            'write_file': {
                'category': 'File Operations', 
                'description': 'Write content to a file',
                'params': 'file_path: str, content: str, encoding: str = "utf-8", create_dirs: bool = True'
            },
            'edit_file': {
                'category': 'File Operations',
                'description': 'Edit a file by replacing text',
                'params': 'file_path: str, old_text: str, new_text: str'
            },
            'list_files': {
                'category': 'File Operations',
                'description': 'List files in a directory',
                'params': 'directory: str = ".", pattern: str = "*", recursive: bool = False'
            },
            'search_in_files': {
                'category': 'File Operations',
                'description': 'Search for text patterns in files',
                'params': 'pattern: str, directory: str = ".", file_pattern: str = "*.py", case_sensitive: bool = False'
            },
            'run_command': {
                'category': 'Command Operations',
                'description': 'Run a shell command safely',
                'params': 'command: str, timeout: int = 30, capture_output: bool = True'
            },
            'analyze_python_file': {
                'category': 'Code Analysis',
                'description': 'Analyze Python file structure and complexity',
                'params': 'file_path: str'
            },
            'find_code_patterns': {
                'category': 'Code Analysis',
                'description': 'Find code patterns across files',
                'params': 'directory: str = ".", pattern_type: str = "functions"'
            },
            'parse_json': {
                'category': 'Data Processing',
                'description': 'Parse and validate JSON data',
                'params': 'data: Union[str, dict]'
            },
            'parse_csv': {
                'category': 'Data Processing',
                'description': 'Parse CSV file',
                'params': 'file_path: str, has_header: bool = True'
            },
            'analyze_text': {
                'category': 'Data Processing',
                'description': 'Analyze text for basic statistics',
                'params': 'text: str'
            },
            'fetch_url': {
                'category': 'Web Operations',
                'description': 'Fetch content from a URL',
                'params': 'url: str, timeout: int = 30'
            }
        }
        
        return tool_descriptions
    
    def execute_tool(self, tool_name: str, **kwargs) -> ToolResult:
        """Execute a tool with given parameters."""
        tool = self.get_tool(tool_name)
        if not tool:
            return ToolResult(False, error=f"Tool not found: {tool_name}")
        
        try:
            return tool(**kwargs)
        except Exception as e:
            return ToolResult(False, error=f"Tool execution error: {str(e)}")


async def demo_practical_tools():
    """Demonstrate the practical tool system."""
    print("🛠️  Practical Agent Tools Demo")
    print("=" * 50)
    
    # Initialize tool registry
    workspace = Path.cwd() / "tool_demo_workspace"
    registry = ToolRegistry(workspace)
    
    print(f"📁 Workspace: {workspace}")
    print(f"🔧 Available tools: {len(registry.tools)}")
    
    # Demo 1: File operations
    print("\n📝 Demo 1: File Operations")
    print("-" * 30)
    
    # Create a test file
    test_content = '''def fibonacci(n):
    """Generate Fibonacci sequence up to n."""
    if n <= 0:
        return []
    elif n == 1:
        return [0]
    elif n == 2:
        return [0, 1]
    
    fib = [0, 1]
    for i in range(2, n):
        fib.append(fib[i-1] + fib[i-2])
    return fib

# TODO: Add error handling
# FIXME: Optimize for large values
if __name__ == "__main__":
    print(fibonacci(10))
'''
    
    result = registry.execute_tool('write_file', file_path='fibonacci.py', content=test_content)
    print(f"Write file: {result.success}")
    
    # List files
    result = registry.execute_tool('list_files', pattern='*.py')
    print(f"Found files: {result.data['count'] if result.success else 'Error'}")
    
    # Search for patterns
    result = registry.execute_tool('search_in_files', pattern='def', file_pattern='*.py')
    print(f"Function definitions found: {result.data['count'] if result.success else 'Error'}")
    
    # Demo 2: Code analysis
    print("\n🔍 Demo 2: Code Analysis")
    print("-" * 30)
    
    result = registry.execute_tool('analyze_python_file', file_path='fibonacci.py')
    if result.success:
        analysis = result.data
        print(f"Functions: {len(analysis['functions'])}")
        print(f"Complexity score: {analysis['complexity_score']}")
        print(f"Lines of code: {analysis['lines_of_code']}")
    
    # Find TODO/FIXME comments
    result = registry.execute_tool('find_code_patterns', pattern_type='todos')
    print(f"TODO comments: {result.data['count'] if result.success else 'Error'}")
    
    result = registry.execute_tool('find_code_patterns', pattern_type='fixmes')
    print(f"FIXME comments: {result.data['count'] if result.success else 'Error'}")
    
    # Demo 3: Data processing
    print("\n📊 Demo 3: Data Processing")
    print("-" * 30)
    
    # Create JSON data
    json_data = {
        "name": "Test Project",
        "version": "1.0.0",
        "dependencies": ["numpy", "pandas"],
        "metadata": {"author": "Agent", "created": "2024-01-01"}
    }
    
    result = registry.execute_tool('parse_json', data=json_data)
    if result.success:
        analysis = result.data['analysis']
        print(f"JSON type: {analysis['type']}")
        print(f"Keys: {len(analysis['keys']) if analysis['keys'] else 0}")
    
    # Text analysis
    sample_text = test_content
    result = registry.execute_tool('analyze_text', text=sample_text)
    if result.success:
        analysis = result.data
        print(f"Words: {analysis['word_count']}")
        print(f"Lines: {analysis['line_count']}")
        print(f"Reading time: {analysis['reading_time_minutes']:.1f} minutes")
    
    # Demo 4: Command operations
    print("\n⚡ Demo 4: Command Operations")
    print("-" * 30)
    
    result = registry.execute_tool('run_command', command='python fibonacci.py')
    if result.success:
        print(f"Command output: {result.data['stdout'].strip()}")
    else:
        print(f"Command failed: {result.error}")
    
    # Show available tools
    print("\n📋 Available Tools:")
    print("-" * 20)
    
    tools = registry.list_tools()
    categories = {}
    for tool_name, info in tools.items():
        category = info['category']
        if category not in categories:
            categories[category] = []
        categories[category].append((tool_name, info['description']))
    
    for category, tool_list in categories.items():
        print(f"\n📁 {category}:")
        for tool_name, description in tool_list:
            print(f"  • {tool_name}: {description}")
    
    print(f"\n✅ Demo completed! Tool registry provides {len(registry.tools)} practical tools.")


if __name__ == "__main__":
    asyncio.run(demo_practical_tools())