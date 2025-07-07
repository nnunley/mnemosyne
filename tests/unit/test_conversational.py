"""
Unit tests for conversational interface functionality.
"""

import pytest
import torch
import tempfile
import json
from unittest.mock import Mock, patch

from src.models.mercury import MercuryModel
from src.conversational import ConversationalInterface, ConversationalCLI
from src.config import ModelConfig
from src.utils import ConversationalContext, IntelligentTextChunker, TextChunk


class MockTokenizer:
    """Mock tokenizer for testing."""
    
    def encode(self, text, return_tensors=None):
        """Mock encode method."""
        tokens = text.split()
        token_ids = [hash(token) % 1000 for token in tokens]
        if return_tensors == "pt":
            return torch.tensor([token_ids])
        return token_ids
    
    def decode(self, token_ids, skip_special_tokens=True):
        """Mock decode method."""
        if torch.is_tensor(token_ids):
            token_ids = token_ids.tolist()
        return " ".join([f"word_{tid}" for tid in token_ids])


@pytest.fixture
def mock_model():
    """Create a mock Mercury model."""
    config = ModelConfig()
    model = MercuryModel(config=config)
    return model


@pytest.fixture
def mock_tokenizer():
    """Create a mock tokenizer."""
    return MockTokenizer()


@pytest.fixture
def conversational_interface(mock_model, mock_tokenizer):
    """Create a conversational interface for testing."""
    return ConversationalInterface(
        model=mock_model,
        tokenizer=mock_tokenizer,
        max_context_length=1024,
        max_response_length=256,
        default_temperature=0.8,
        default_num_steps=20,
    )


class TestConversationalInterface:
    """Test conversational interface functionality."""
    
    def test_initialization(self, conversational_interface):
        """Test interface initialization."""
        assert conversational_interface.max_context_length == 1024
        assert conversational_interface.max_response_length == 256
        assert conversational_interface.default_temperature == 0.8
        assert conversational_interface.default_num_steps == 20
        assert isinstance(conversational_interface.context, ConversationalContext)
        assert isinstance(conversational_interface.chunker, IntelligentTextChunker)
    
    def test_settings_management(self, conversational_interface):
        """Test settings management."""
        # Get initial settings
        settings = conversational_interface.get_settings()
        assert "temperature" in settings
        assert "num_steps" in settings
        assert "use_chunking" in settings
        
        # Update settings
        conversational_interface.update_settings(
            temperature=0.7,
            num_steps=25,
            use_chunking=False,
        )
        
        # Check updated settings
        updated_settings = conversational_interface.get_settings()
        assert updated_settings["temperature"] == 0.7
        assert updated_settings["num_steps"] == 25
        assert updated_settings["use_chunking"] == False
    
    def test_invalid_setting_update(self, conversational_interface):
        """Test updating invalid settings."""
        with pytest.raises(ValueError, match="Unknown setting"):
            conversational_interface.update_settings(invalid_setting=42)
    
    def test_context_management(self, conversational_interface):
        """Test context management."""
        # Initially empty
        assert conversational_interface.get_context_summary() == "No conversation history"
        
        # Add some context manually
        conversational_interface.context.add_turn("Hello", "Hi there!")
        assert "1 turns" in conversational_interface.get_context_summary()
        
        # Clear context
        conversational_interface.clear_context()
        assert conversational_interface.get_context_summary() == "No conversation history"
    
    def test_chat_validation(self, conversational_interface):
        """Test chat input validation."""
        with pytest.raises(Exception):  # ValidationError
            conversational_interface.chat("")
        
        with pytest.raises(Exception):  # ValidationError
            conversational_interface.chat("   ")
    
    @patch.object(MercuryModel, 'conversational_generate')
    def test_chat_basic(self, mock_generate, conversational_interface):
        """Test basic chat functionality."""
        # Mock the model response
        mock_generate.return_value = "Hello! How can I help you?"
        
        response = conversational_interface.chat("Hello")
        
        # Check that model was called with correct parameters
        mock_generate.assert_called_once()
        call_args = mock_generate.call_args
        assert call_args[1]["user_input"] == "Hello"
        assert call_args[1]["tokenizer"] == conversational_interface.tokenizer
        assert call_args[1]["context"] == conversational_interface.context
        
        assert response == "Hello! How can I help you?"
    
    @patch.object(MercuryModel, 'generate_long_text')
    def test_generate_long_response(self, mock_generate, conversational_interface):
        """Test long response generation."""
        # Mock the model response - get the actual contextual prompt that will be generated
        user_input = "Tell me a long story"
        contextual_prompt = conversational_interface.context.get_context_for_generation(user_input)
        expected_response = "This is a long response that was generated."
        full_response = contextual_prompt + expected_response
        mock_generate.return_value = full_response
        
        response = conversational_interface.generate_long_response(
            user_input=user_input,
            target_length=1000,
            temperature=0.7,
        )
        
        # Check that model was called
        mock_generate.assert_called_once()
        call_args = mock_generate.call_args
        assert call_args[1]["target_length"] == 1000
        assert call_args[1]["temperature"] == 0.7
        
        # Response should be stripped of the contextual prompt
        assert response == expected_response
    
    def test_multi_turn_chat(self, conversational_interface):
        """Test multi-turn conversation."""
        # Mock the chat method
        with patch.object(conversational_interface, 'chat') as mock_chat:
            mock_chat.side_effect = ["Response 1", "Response 2", "Response 3"]
            
            turns = ["Hello", "How are you?", "Tell me about AI"]
            responses = conversational_interface.multi_turn_chat(turns)
            
            assert len(responses) == 3
            assert responses == ["Response 1", "Response 2", "Response 3"]
            assert mock_chat.call_count == 3
    
    def test_save_load_conversation(self, conversational_interface):
        """Test saving and loading conversation."""
        # Add some conversation history
        conversational_interface.context.add_turn("Hello", "Hi there!")
        conversational_interface.context.add_turn("How are you?", "I'm fine, thanks!")
        
        # Update settings
        conversational_interface.update_settings(temperature=0.7)
        
        # Save conversation
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            filepath = f.name
        
        conversational_interface.save_conversation(filepath)
        
        # Verify file was created and contains expected data
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        assert "settings" in data
        assert "history" in data
        assert data["settings"]["temperature"] == 0.7
        assert len(data["history"]) == 2
        
        # Clear context and settings
        conversational_interface.clear_context()
        conversational_interface.update_settings(temperature=1.0)
        
        # Load conversation
        conversational_interface.load_conversation(filepath)
        
        # Verify restoration
        assert conversational_interface.get_settings()["temperature"] == 0.7
        assert len(conversational_interface.context.conversation_history) == 2
    
    def test_parameter_overrides(self, conversational_interface):
        """Test parameter overrides in chat methods."""
        with patch.object(conversational_interface.model, 'conversational_generate') as mock_gen:
            mock_gen.return_value = "Test response"
            
            # Test with parameter overrides
            conversational_interface.chat(
                "Hello",
                temperature=0.5,
                num_steps=10,
                max_length=100,
                use_chunking=False,
            )
            
            call_args = mock_gen.call_args
            assert call_args[1]["temperature"] == 0.5
            assert call_args[1]["num_steps"] == 10
            assert call_args[1]["max_response_length"] == 100
            assert call_args[1]["use_chunking"] == False


class TestConversationalCLI:
    """Test conversational CLI functionality."""
    
    def test_initialization(self, conversational_interface):
        """Test CLI initialization."""
        cli = ConversationalCLI(conversational_interface)
        assert cli.interface == conversational_interface
        assert cli.running == False
    
    def test_help_command(self, conversational_interface, capsys):
        """Test help command."""
        cli = ConversationalCLI(conversational_interface)
        cli._show_help()
        
        captured = capsys.readouterr()
        assert "Available commands:" in captured.out
        assert "exit" in captured.out
        assert "help" in captured.out
        assert "clear" in captured.out
    
    def test_status_command(self, conversational_interface, capsys):
        """Test status command."""
        cli = ConversationalCLI(conversational_interface)
        cli._show_status()
        
        captured = capsys.readouterr()
        assert "Status:" in captured.out
        assert "Settings:" in captured.out
    
    def test_settings_display(self, conversational_interface, capsys):
        """Test settings display."""
        cli = ConversationalCLI(conversational_interface)
        cli._handle_settings("settings")
        
        captured = capsys.readouterr()
        assert "Current settings:" in captured.out
        assert "temperature:" in captured.out
    
    def test_settings_update(self, conversational_interface, capsys):
        """Test settings update."""
        cli = ConversationalCLI(conversational_interface)
        cli._handle_settings("settings temperature=0.7")
        
        captured = capsys.readouterr()
        assert "Updated temperature = 0.7" in captured.out
        
        # Verify setting was actually updated
        assert conversational_interface.get_settings()["temperature"] == 0.7
    
    def test_settings_update_boolean(self, conversational_interface):
        """Test boolean settings update."""
        cli = ConversationalCLI(conversational_interface)
        cli._handle_settings("settings use_chunking=false")
        
        # Verify boolean conversion
        assert conversational_interface.get_settings()["use_chunking"] == False
    
    def test_settings_update_error(self, conversational_interface, capsys):
        """Test settings update error handling."""
        cli = ConversationalCLI(conversational_interface)
        cli._handle_settings("settings invalid_key=value")
        
        captured = capsys.readouterr()
        assert "Error updating setting:" in captured.out


class TestTextChunking:
    """Test text chunking functionality."""
    
    def test_chunk_creation(self):
        """Test TextChunk creation."""
        chunk = TextChunk(
            text="Hello world",
            start_idx=0,
            end_idx=11,
            context_before="",
            context_after="How are you?",
            chunk_id=0,
            total_chunks=2,
        )
        
        assert chunk.text == "Hello world"
        assert chunk.start_idx == 0
        assert chunk.end_idx == 11
        assert chunk.context_after == "How are you?"
        assert chunk.chunk_id == 0
        assert chunk.total_chunks == 2
    
    def test_contextual_text(self):
        """Test contextual text generation."""
        chunk = TextChunk(
            text="Hello world",
            start_idx=0,
            end_idx=11,
            context_before="Hi there! ",
            context_after=" How are you?",
            chunk_id=0,
            total_chunks=1,
        )
        
        contextual = chunk.get_contextual_text()
        assert contextual == "Hi there! Hello world How are you?"
    
    def test_chunk_representation(self):
        """Test chunk string representation."""
        chunk = TextChunk(
            text="Hello world",
            start_idx=0,
            end_idx=11,
            chunk_id=1,
            total_chunks=3,
        )
        
        repr_str = repr(chunk)
        assert "TextChunk" in repr_str
        assert "id=1/3" in repr_str
        assert "len=11" in repr_str
    
    def test_intelligent_chunker(self):
        """Test intelligent text chunker."""
        chunker = IntelligentTextChunker(
            max_chunk_size=50,
            overlap_size=10,
            context_size=5,
            preserve_sentences=True,
        )
        
        text = "This is a test. This is another sentence. And this is the third one."
        chunks = chunker.chunk_text(text)
        
        assert len(chunks) > 0
        assert all(isinstance(chunk, TextChunk) for chunk in chunks)
        assert all(chunk.total_chunks == len(chunks) for chunk in chunks)
    
    def test_short_text_chunking(self):
        """Test chunking of short text."""
        chunker = IntelligentTextChunker(max_chunk_size=100)
        
        text = "Short text"
        chunks = chunker.chunk_text(text)
        
        assert len(chunks) == 1
        assert chunks[0].text == text
        assert chunks[0].chunk_id == 0
        assert chunks[0].total_chunks == 1
    
    def test_chunk_merging(self):
        """Test chunk merging functionality."""
        chunker = IntelligentTextChunker()
        
        # Create test chunks
        chunks = [
            TextChunk("Hello ", 0, 6, chunk_id=0),
            TextChunk("world!", 6, 12, chunk_id=1),
        ]
        
        merged = chunker.merge_chunks(chunks)
        assert merged == "Hello world!"
    
    def test_sentence_boundary_detection(self):
        """Test sentence boundary detection."""
        chunker = IntelligentTextChunker(preserve_sentences=True)
        
        text = "First sentence. Second sentence! Third sentence?"
        boundaries = chunker._find_sentence_boundaries(text)
        
        assert 0 in boundaries  # Start
        assert len(text) in boundaries  # End
        assert len(boundaries) > 2  # Should find sentence endings
    
    def test_optimal_split_point(self):
        """Test optimal split point finding."""
        chunker = IntelligentTextChunker(preserve_sentences=True)
        
        text = "Short sentence. This is a longer sentence."
        preferred_split = 20
        
        actual_split = chunker._find_optimal_split_point(text, preferred_split)
        
        # Should prefer sentence boundary
        assert actual_split != preferred_split or actual_split == len("Short sentence. ")


class TestConversationalContext:
    """Test conversational context functionality."""
    
    def test_context_initialization(self):
        """Test context initialization."""
        context = ConversationalContext(
            max_context_length=1000,
            context_window_ratio=0.4,
        )
        
        assert context.max_context_length == 1000
        assert context.context_window_ratio == 0.4
        assert context.conversation_history == []
    
    def test_add_turn(self):
        """Test adding conversation turns."""
        context = ConversationalContext()
        
        context.add_turn("Hello", "Hi there!")
        context.add_turn("How are you?", "I'm fine, thanks!")
        
        assert len(context.conversation_history) == 2
        assert context.conversation_history[0]["user"] == "Hello"
        assert context.conversation_history[0]["assistant"] == "Hi there!"
        assert context.conversation_history[1]["user"] == "How are you?"
        assert context.conversation_history[1]["assistant"] == "I'm fine, thanks!"
    
    def test_context_for_generation(self):
        """Test context generation for prompts."""
        context = ConversationalContext(max_context_length=200)
        
        # Add conversation history
        context.add_turn("Hello", "Hi there!")
        context.add_turn("How are you?", "I'm fine, thanks!")
        
        # Generate context
        prompt = context.get_context_for_generation("What's the weather?")
        
        assert "User: Hello" in prompt
        assert "Assistant: Hi there!" in prompt
        assert "User: How are you?" in prompt
        assert "Assistant: I'm fine, thanks!" in prompt
        assert "User: What's the weather?" in prompt
        assert "Assistant: " in prompt
    
    def test_empty_context(self):
        """Test behavior with empty context."""
        context = ConversationalContext()
        
        prompt = context.get_context_for_generation("Hello")
        assert prompt == "Hello"
    
    def test_context_summary(self):
        """Test context summary generation."""
        context = ConversationalContext()
        
        # Empty context
        assert context.get_context_summary() == "No conversation history"
        
        # With history
        context.add_turn("Hello", "Hi there!")
        assert "1 turns" in context.get_context_summary()
        
        context.add_turn("How are you?", "Fine!")
        assert "2 turns" in context.get_context_summary()
    
    def test_clear_context(self):
        """Test context clearing."""
        context = ConversationalContext()
        
        context.add_turn("Hello", "Hi there!")
        assert len(context.conversation_history) == 1
        
        context.clear_context()
        assert len(context.conversation_history) == 0
        assert context.get_context_summary() == "No conversation history"