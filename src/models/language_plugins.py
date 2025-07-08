"""
Plugin architecture for extensible tree-sitter language parser support.
Allows dynamic registration and loading of language parsers.
"""

import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Set, Type

import tree_sitter
from tree_sitter import Language, Parser

logger = logging.getLogger(__name__)


class LanguageParserPlugin(ABC):
    """Abstract base class for language parser plugins."""

    @property
    @abstractmethod
    def language_name(self) -> str:
        """Return the name of the language this plugin supports."""
        pass

    @property
    @abstractmethod
    def semantic_units(self) -> Set[str]:
        """Return set of semantic unit node types for this language."""
        pass

    @property
    @abstractmethod
    def atomic_units(self) -> Set[str]:
        """Return set of atomic unit node types for this language."""
        pass

    @abstractmethod
    def create_parser(self) -> Parser:
        """Create and return a configured tree-sitter parser for this language."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if the required tree-sitter library is available."""
        pass


class PythonParserPlugin(LanguageParserPlugin):
    """Plugin for Python language support."""

    @property
    def language_name(self) -> str:
        return "python"

    @property
    def semantic_units(self) -> Set[str]:
        return {
            "function_definition",
            "class_definition",
            "if_statement",
            "for_statement",
            "while_statement",
            "try_statement",
            "with_statement",
            "match_statement",
            "assignment",
            "call",
            "binary_operator",
            "list_comprehension",
            "dictionary_comprehension",
            "lambda",
            "decorator",
        }

    @property
    def atomic_units(self) -> Set[str]:
        return {
            "identifier",
            "string",
            "integer",
            "float",
            "none",
            "true",
            "false",
            "comment",
            "import_statement",
            "import_from_statement",
        }

    def create_parser(self) -> Parser:
        """Create Python parser."""
        if not self.is_available():
            raise ImportError("tree-sitter-python not available")

        from tree_sitter_python import language

        lang = tree_sitter.Language(language())
        parser = Parser(lang)
        logger.debug("Created Python parser")
        return parser

    def is_available(self) -> bool:
        """Check if tree-sitter-python is available."""
        try:
            import tree_sitter_python

            return True
        except ImportError:
            return False


class JavaScriptParserPlugin(LanguageParserPlugin):
    """Plugin for JavaScript language support."""

    @property
    def language_name(self) -> str:
        return "javascript"

    @property
    def semantic_units(self) -> Set[str]:
        return {
            "function_declaration",
            "class_declaration",
            "if_statement",
            "for_statement",
            "while_statement",
            "try_statement",
            "switch_statement",
            "arrow_function",
            "call_expression",
            "assignment_expression",
            "binary_expression",
            "object_expression",
            "array_expression",
            "variable_declaration",
        }

    @property
    def atomic_units(self) -> Set[str]:
        return {
            "identifier",
            "string",
            "number",
            "true",
            "false",
            "null",
            "undefined",
            "comment",
            "import_statement",
            "export_statement",
        }

    def create_parser(self) -> Parser:
        """Create JavaScript parser."""
        if not self.is_available():
            raise ImportError("tree-sitter-javascript not available")

        from tree_sitter_javascript import language

        lang = tree_sitter.Language(language())
        parser = Parser(lang)
        logger.debug("Created JavaScript parser")
        return parser

    def is_available(self) -> bool:
        """Check if tree-sitter-javascript is available."""
        try:
            import tree_sitter_javascript

            return True
        except ImportError:
            return False


class JavaParserPlugin(LanguageParserPlugin):
    """Plugin for Java language support."""

    @property
    def language_name(self) -> str:
        return "java"

    @property
    def semantic_units(self) -> Set[str]:
        return {
            "method_declaration",
            "class_declaration",
            "interface_declaration",
            "if_statement",
            "for_statement",
            "while_statement",
            "try_statement",
            "switch_statement",
            "assignment_expression",
            "method_invocation",
            "binary_expression",
            "object_creation_expression",
            "array_creation_expression",
            "lambda_expression",
        }

    @property
    def atomic_units(self) -> Set[str]:
        return {
            "identifier",
            "string_literal",
            "integer_literal",
            "floating_point_literal",
            "boolean_literal",
            "null_literal",
            "comment",
            "import_declaration",
            "package_declaration",
        }

    def create_parser(self) -> Parser:
        """Create Java parser."""
        if not self.is_available():
            raise ImportError("tree-sitter-java not available")

        from tree_sitter_java import language

        lang = tree_sitter.Language(language())
        parser = Parser(lang)
        logger.debug("Created Java parser")
        return parser

    def is_available(self) -> bool:
        """Check if tree-sitter-java is available."""
        try:
            import tree_sitter_java

            return True
        except ImportError:
            return False


class LanguageParserRegistry:
    """Registry for managing language parser plugins."""

    def __init__(self):
        self._plugins: Dict[str, Type[LanguageParserPlugin]] = {}
        self._instances: Dict[str, LanguageParserPlugin] = {}
        self._parsers: Dict[str, Parser] = {}

        # Register built-in plugins
        self.register_plugin(PythonParserPlugin)
        self.register_plugin(JavaScriptParserPlugin)
        self.register_plugin(JavaParserPlugin)

    def register_plugin(self, plugin_class: Type[LanguageParserPlugin]):
        """Register a language parser plugin class."""
        # Create temporary instance to get language name
        temp_instance = plugin_class()
        language = temp_instance.language_name

        self._plugins[language] = plugin_class
        logger.debug(f"Registered plugin for {language}")

    def get_available_languages(self) -> List[str]:
        """Get list of languages that have available parsers."""
        available = []
        for language, plugin_class in self._plugins.items():
            plugin = self._get_plugin_instance(language)
            if plugin and plugin.is_available():
                available.append(language)
        return available

    def get_all_registered_languages(self) -> List[str]:
        """Get list of all registered languages (available or not)."""
        return list(self._plugins.keys())

    def is_language_available(self, language: str) -> bool:
        """Check if a language parser is available."""
        plugin = self._get_plugin_instance(language)
        return plugin is not None and plugin.is_available()

    def get_parser(self, language: str) -> Optional[Parser]:
        """Get parser for a language, creating it if necessary."""
        if language in self._parsers:
            return self._parsers[language]

        plugin = self._get_plugin_instance(language)
        if plugin is None or not plugin.is_available():
            logger.warning(f"Parser for {language} not available")
            return None

        try:
            parser = plugin.create_parser()
            self._parsers[language] = parser
            logger.info(f"Created parser for {language}")
            return parser
        except Exception as e:
            logger.error(f"Failed to create parser for {language}: {e}")
            return None

    def get_semantic_units(self, language: str) -> Optional[Set[str]]:
        """Get semantic units for a language."""
        plugin = self._get_plugin_instance(language)
        return plugin.semantic_units if plugin else None

    def get_atomic_units(self, language: str) -> Optional[Set[str]]:
        """Get atomic units for a language."""
        plugin = self._get_plugin_instance(language)
        return plugin.atomic_units if plugin else None

    def clear_cache(self):
        """Clear cached parsers and plugin instances."""
        self._instances.clear()
        self._parsers.clear()
        logger.debug("Cleared plugin registry cache")

    def _get_plugin_instance(self, language: str) -> Optional[LanguageParserPlugin]:
        """Get or create plugin instance for language."""
        if language in self._instances:
            return self._instances[language]

        if language not in self._plugins:
            logger.warning(f"No plugin registered for {language}")
            return None

        try:
            plugin = self._plugins[language]()
            self._instances[language] = plugin
            return plugin
        except Exception as e:
            logger.error(f"Failed to create plugin instance for {language}: {e}")
            return None


# Global registry instance
_registry = LanguageParserRegistry()


def get_registry() -> LanguageParserRegistry:
    """Get the global language parser registry."""
    return _registry


def register_language_plugin(plugin_class: Type[LanguageParserPlugin]):
    """Register a custom language parser plugin."""
    _registry.register_plugin(plugin_class)


# Convenience functions
def get_available_languages() -> List[str]:
    """Get list of available languages."""
    return _registry.get_available_languages()


def is_language_available(language: str) -> bool:
    """Check if language is available."""
    return _registry.is_language_available(language)


def get_parser(language: str) -> Optional[Parser]:
    """Get parser for language."""
    return _registry.get_parser(language)


def get_semantic_units(language: str) -> Optional[Set[str]]:
    """Get semantic units for language."""
    return _registry.get_semantic_units(language)


def get_atomic_units(language: str) -> Optional[Set[str]]:
    """Get atomic units for language."""
    return _registry.get_atomic_units(language)
