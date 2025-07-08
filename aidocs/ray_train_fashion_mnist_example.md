# Ray Train PyTorch Fashion MNIST Example

## Complete Example: Distributed Training with Fashion MNIST

### 1. Imports and Setup
```python
import os
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import ray.train
from ray.train import ScalingConfig
from ray.train.torch import TorchTrainer
```

### 2. Data Loading Function
```python
def get_dataloaders(batch_size):
    transform = transforms.Compose([
        transforms.ToTensor(), 
        transforms.Normalize((0.28604,), (0.32025,))
    ])
    
    training_data = datasets.FashionMNIST(
        root="~/data",
        train=True,
        download=True,
        transform=transform,
    )
    
    test_data = datasets.FashionMNIST(
        root="~/data",
        train=False,
        download=True,
        transform=transform,
    )
    
    train_dataloader = DataLoader(training_data, batch_size=batch_size, shuffle=True)
    test_dataloader = DataLoader(test_data, batch_size=batch_size)
    
    return train_dataloader, test_dataloader
```

### 3. Neural Network Model
```python
class NeuralNetwork(nn.Module):
    def __init__(self):
        super(NeuralNetwork, self).__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28 * 28, 512),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(512, 10),
            nn.ReLU(),
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits
```

### 4. Training Function for Each Worker
```python
def train_func_per_worker(config):
    batch_size = config["batch_size"]
    lr = config["lr"]
    epochs = config["epochs"]
    
    # Get data loaders
    train_dataloader, test_dataloader = get_dataloaders(batch_size=batch_size)
    
    # Prepare data loaders for distributed training
    train_dataloader = ray.train.torch.prepare_data_loader(train_dataloader)
    test_dataloader = ray.train.torch.prepare_data_loader(test_dataloader)
    
    # Create model
    model = NeuralNetwork()
    model = ray.train.torch.prepare_model(model)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    
    # Training loop
    for epoch in range(epochs):
        model.train()
        for batch, (X, y) in enumerate(train_dataloader):
            # Forward pass
            pred = model(X)
            loss = criterion(pred, y)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        # Validation
        model.eval()
        test_loss, correct = 0, 0
        with torch.no_grad():
            for X, y in test_dataloader:
                pred = model(X)
                test_loss += criterion(pred, y).item()
                correct += (pred.argmax(1) == y).type(torch.float).sum().item()
        
        test_loss /= len(test_dataloader)
        accuracy = correct / len(test_dataloader.dataset)
        
        # Report metrics
        ray.train.report(metrics={
            "loss": test_loss,
            "accuracy": accuracy,
            "epoch": epoch
        })
```

### 5. Main Training Script
```python
def train_fashion_mnist(num_workers=2, use_gpu=False):
    # Training configuration
    train_config = {
        "lr": 1e-3,
        "epochs": 10,
        "batch_size": 64,
    }
    
    # Scaling configuration
    scaling_config = ScalingConfig(
        num_workers=num_workers,
        use_gpu=use_gpu,
    )
    
    # Create trainer
    trainer = TorchTrainer(
        train_loop_per_worker=train_func_per_worker,
        train_loop_config=train_config,
        scaling_config=scaling_config,
    )
    
    # Start training
    result = trainer.fit()
    
    print(f"Last result: {result.metrics}")
    
    return result

if __name__ == "__main__":
    # Run distributed training
    result = train_fashion_mnist(num_workers=2, use_gpu=True)
```

## Key Points
- The example demonstrates distributed data-parallel training
- `ray.train.torch.prepare_model()` wraps the model for distributed training
- `ray.train.torch.prepare_data_loader()` handles data distribution across workers
- Metrics are reported using `ray.train.report()`
- The scaling configuration controls the number of workers and GPU usage