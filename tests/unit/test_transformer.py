import torch

from src.models.transformer import MercuryTransformer


class TestMercuryTransformer:
    """Test cases for Mercury Transformer backbone (minimal implementation)."""

    def test_init_with_defaults(self):
        """Test that MercuryTransformer initializes with reasonable defaults."""
        model = MercuryTransformer()
        assert model.vocab_size == 32000
        assert model.d_model == 512
        assert model.num_layers == 6
        assert model.num_heads == 8

    def test_init_with_custom_params(self):
        """Test initialization with custom parameters."""
        model = MercuryTransformer(
            vocab_size=16000, d_model=256, num_layers=4, num_heads=4
        )
        assert model.vocab_size == 16000
        assert model.d_model == 256
        assert model.num_layers == 4
        assert model.num_heads == 4

    def test_forward_pass_shape(self):
        """Test that forward pass returns correct shape."""
        model = MercuryTransformer(vocab_size=100, d_model=64, num_layers=2)

        # Create test input: batch_size=2, seq_len=10
        input_ids = torch.randint(0, 100, (2, 10))

        output = model(input_ids)

        # Output should be (batch_size, seq_len, vocab_size)
        assert output.shape == (2, 10, 100)

    def test_forward_pass_with_timestep(self):
        """Test forward pass with timestep conditioning for diffusion."""
        model = MercuryTransformer(vocab_size=100, d_model=64, num_layers=2)

        input_ids = torch.randint(0, 100, (2, 10))
        timesteps = torch.randint(0, 1000, (2,))

        output = model(input_ids, timesteps=timesteps)

        # Output shape should be same regardless of timestep
        assert output.shape == (2, 10, 100)

    def test_parameter_count(self):
        """Test that parameter count is reasonable for M2 hardware."""
        model = MercuryTransformer(vocab_size=32000, d_model=512, num_layers=6)

        total_params = sum(p.numel() for p in model.parameters())

        # Should be around 50M parameters for M2 compatibility
        assert total_params < 100_000_000  # Less than 100M
        assert total_params > 10_000_000  # More than 10M

    def test_embedding_layer_exists(self):
        """Test that embedding layer is properly initialized."""
        model = MercuryTransformer(vocab_size=100, d_model=64)

        # Should have token embeddings
        assert hasattr(model, "token_embeddings")
        assert model.token_embeddings.num_embeddings == 100
        assert model.token_embeddings.embedding_dim == 64

    def test_positional_encoding_exists(self):
        """Test that positional encoding is implemented."""
        model = MercuryTransformer(vocab_size=100, d_model=64)

        # Should have positional embeddings
        assert hasattr(model, "pos_embeddings")

    def test_timestep_embedding_exists(self):
        """Test that timestep embedding for diffusion is implemented."""
        model = MercuryTransformer(vocab_size=100, d_model=64)

        # Should have timestep embeddings for diffusion conditioning
        assert hasattr(model, "timestep_embeddings")

    def test_transformer_layers_exist(self):
        """Test that transformer layers are properly initialized."""
        model = MercuryTransformer(vocab_size=100, d_model=64, num_layers=3)

        # Should have transformer layers
        assert hasattr(model, "layers")
        assert len(model.layers) == 3

    def test_output_projection_exists(self):
        """Test that output projection layer exists."""
        model = MercuryTransformer(vocab_size=100, d_model=64)

        # Should have output projection to vocab size
        assert hasattr(model, "output_projection")


class TestTransformerLayer:
    """Test cases for individual Transformer layer."""

    def test_transformer_layer_init(self):
        """Test TransformerLayer initialization."""
        from src.models.transformer import TransformerLayer

        layer = TransformerLayer(d_model=64, num_heads=8)
        assert layer.d_model == 64
        assert layer.num_heads == 8

    def test_transformer_layer_forward(self):
        """Test TransformerLayer forward pass."""
        from src.models.transformer import TransformerLayer

        layer = TransformerLayer(d_model=64, num_heads=8)

        # Input: (batch_size, seq_len, d_model)
        x = torch.randn(2, 10, 64)

        output = layer(x)

        # Output should have same shape as input
        assert output.shape == (2, 10, 64)

    def test_attention_mechanism_exists(self):
        """Test that attention mechanism is implemented."""
        from src.models.transformer import TransformerLayer

        layer = TransformerLayer(d_model=64, num_heads=8)

        # Should have multi-head attention
        assert hasattr(layer, "self_attention")

    def test_feedforward_exists(self):
        """Test that feedforward network exists."""
        from src.models.transformer import TransformerLayer

        layer = TransformerLayer(d_model=64, num_heads=8)

        # Should have feedforward network
        assert hasattr(layer, "feedforward")
