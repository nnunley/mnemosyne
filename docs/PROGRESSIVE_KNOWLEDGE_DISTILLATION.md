# Progressive Knowledge Distillation: Eliminating SmolLM Dependency

## Overview

Use SmolLM as scaffolding during training, then progressively transfer its knowledge into your own architecture and remove it entirely.

## Phase 1: Parallel Architecture (Weeks 1-2)

```python
class ProgressiveDistillationSEDD(nn.Module):
    def __init__(self, tokenizer, hidden_size=768):
        super().__init__()
        
        # Your components
        self.tokenizer = tokenizer
        self.embeddings = nn.Embedding(len(tokenizer), hidden_size)
        self.student_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(hidden_size, 8, hidden_size*4),
            num_layers=6  # Start smaller than SmolLM
        )
        
        # Teacher (to be removed)
        self.teacher_model = AutoModel.from_pretrained("HuggingFaceTB/SmolLM2-135M")
        self.projection = nn.Linear(hidden_size, self.teacher_model.config.hidden_size)
        
        # Diffusion components
        self.diffusion_head = nn.Linear(hidden_size, len(tokenizer))
        
        # Distillation weight (1.0 = full teacher, 0.0 = independent)
        self.teacher_weight = 1.0
```

## Phase 2: Progressive Distillation (Weeks 3-4)

```python
def train_with_distillation(model, dataloader, phase="early"):
    for batch in dataloader:
        tokens = model.tokenizer(batch['text'])
        
        # Your model's processing
        your_embeddings = model.embeddings(tokens)
        your_hidden = model.student_transformer(your_embeddings)
        
        # Teacher's processing (frozen)
        with torch.no_grad():
            teacher_hidden = model.teacher_model(
                model.projection(your_embeddings)
            ).last_hidden_state
        
        # Progressive weighting
        if phase == "early":
            model.teacher_weight = 0.8  # 80% teacher, 20% student
        elif phase == "middle":
            model.teacher_weight = 0.5  # 50-50
        elif phase == "late":
            model.teacher_weight = 0.2  # 20% teacher, 80% student
        
        # Blend representations
        blended_hidden = (
            model.teacher_weight * teacher_hidden + 
            (1 - model.teacher_weight) * your_hidden
        )
        
        # Diffusion loss
        score = model.diffusion_head(blended_hidden)
        diffusion_loss = sedd_loss(score, tokens)
        
        # Knowledge distillation loss
        kd_loss = F.mse_loss(your_hidden, teacher_hidden)
        
        # Combined loss (reduce KD weight over time)
        total_loss = diffusion_loss + (model.teacher_weight * kd_loss)
        total_loss.backward()
```

## Phase 3: Architecture Growth (Weeks 5-6)

Gradually grow your transformer to match or exceed teacher capacity:

```python
class GrowingTransformer(nn.Module):
    def __init__(self, initial_layers=6, target_layers=12):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(hidden_size, 8, hidden_size*4)
            for _ in range(initial_layers)
        ])
        self.target_layers = target_layers
        
    def add_layer(self):
        """Add a new layer initialized from existing layers"""
        if len(self.layers) < self.target_layers:
            # Initialize new layer as average of existing
            new_layer = nn.TransformerEncoderLayer(hidden_size, 8, hidden_size*4)
            
            # Copy averaged weights from existing layers
            with torch.no_grad():
                for new_param, existing_params in zip(
                    new_layer.parameters(),
                    zip(*[layer.parameters() for layer in self.layers])
                ):
                    new_param.data = torch.stack(existing_params).mean(0)
            
            self.layers.append(new_layer)
            return True
        return False
```

## Phase 4: Teacher Elimination (Week 7)

```python
def eliminate_teacher(model):
    """Remove teacher model and run independently"""
    
    # Save current student weights
    student_state = {
        'embeddings': model.embeddings.state_dict(),
        'transformer': model.student_transformer.state_dict(),
        'diffusion_head': model.diffusion_head.state_dict()
    }
    
    # Create new model without teacher
    class IndependentSEDD(nn.Module):
        def __init__(self, tokenizer, hidden_size):
            super().__init__()
            self.tokenizer = tokenizer
            self.embeddings = nn.Embedding(len(tokenizer), hidden_size)
            self.transformer = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(hidden_size, 8, hidden_size*4),
                num_layers=12  # Full size now
            )
            self.diffusion_head = nn.Linear(hidden_size, len(tokenizer))
            
        def forward(self, tokens):
            embeds = self.embeddings(tokens)
            hidden = self.transformer(embeds)
            score = self.diffusion_head(hidden)
            return score
    
    # Create new model and load weights
    new_model = IndependentSEDD(model.tokenizer, hidden_size)
    new_model.embeddings.load_state_dict(student_state['embeddings'])
    new_model.transformer.load_state_dict(student_state['transformer'])
    new_model.diffusion_head.load_state_dict(student_state['diffusion_head'])
    
    # Delete teacher to free memory
    del model.teacher_model
    del model.projection
    
    return new_model
```

## Optimization Strategies

### 1. Layer-wise Distillation
Distill knowledge layer by layer rather than just final representations:

```python
def layer_wise_distillation_loss(student_layers, teacher_layers, layer_mapping):
    """Match intermediate representations"""
    total_loss = 0
    
    for student_idx, teacher_idx in layer_mapping:
        student_out = student_layers[student_idx]
        teacher_out = teacher_layers[teacher_idx]
        
        # Project if dimensions differ
        if student_out.shape != teacher_out.shape:
            projection = nn.Linear(student_out.shape[-1], teacher_out.shape[-1])
            student_out = projection(student_out)
        
        total_loss += F.mse_loss(student_out, teacher_out)
    
    return total_loss / len(layer_mapping)
```

### 2. Attention Transfer
Transfer attention patterns from teacher to student:

```python
def attention_transfer_loss(student_attn, teacher_attn):
    """Transfer attention patterns"""
    # Compute attention maps
    student_map = torch.matmul(student_attn, student_attn.transpose(-2, -1))
    teacher_map = torch.matmul(teacher_attn, teacher_attn.transpose(-2, -1))
    
    # Normalize
    student_map = F.softmax(student_map / student_map.shape[-1]**0.5, dim=-1)
    teacher_map = F.softmax(teacher_map / teacher_map.shape[-1]**0.5, dim=-1)
    
    # KL divergence
    return F.kl_div(
        student_map.log(), 
        teacher_map, 
        reduction='batchmean'
    )
```

### 3. Gradual Capacity Increase
Start with a smaller, faster model and grow:

```python
training_schedule = [
    {"week": 1, "layers": 4, "hidden_size": 512, "teacher_weight": 0.9},
    {"week": 2, "layers": 6, "hidden_size": 640, "teacher_weight": 0.7},
    {"week": 3, "layers": 8, "hidden_size": 768, "teacher_weight": 0.5},
    {"week": 4, "layers": 10, "hidden_size": 768, "teacher_weight": 0.3},
    {"week": 5, "layers": 12, "hidden_size": 768, "teacher_weight": 0.1},
    {"week": 6, "layers": 12, "hidden_size": 768, "teacher_weight": 0.0},
]
```

## Benefits of Progressive Elimination

1. **Independence**: No dependency on external models in production
2. **Customization**: Your architecture can differ from SmolLM
3. **Efficiency**: Can make your model smaller/faster than SmolLM
4. **Licensing**: No concerns about SmolLM's license in deployment
5. **Optimization**: Optimize specifically for diffusion, not general LM

## Timeline

- **Weeks 1-2**: Parallel training with heavy teacher guidance
- **Weeks 3-4**: Progressive reduction of teacher influence
- **Weeks 5-6**: Architecture growth and capacity increase
- **Week 7**: Complete teacher elimination
- **Week 8+**: Independent fine-tuning and optimization

## Final Architecture

Your final model will:
- Use YOUR tokenizer (ByT5, custom, etc.)
- Have YOUR architecture (optimized for diffusion)
- Contain distilled knowledge from SmolLM
- Run independently without any external dependencies

## Verification

```python
def verify_independence(original_model, independent_model, test_texts):
    """Verify the independent model matches quality"""
    
    with torch.no_grad():
        for text in test_texts:
            # Original with teacher
            orig_output = original_model(text, use_teacher=True)
            
            # Independent model
            indep_output = independent_model(text)
            
            # Compare quality metrics
            quality_diff = compute_quality_metrics(orig_output, indep_output)
            print(f"Quality difference: {quality_diff}")
            
            # Should be < 5% degradation
            assert quality_diff < 0.05
```

This approach uses SmolLM as training wheels that you progressively remove, ending up with a completely independent model that has learned from SmolLM but doesn't need it anymore!