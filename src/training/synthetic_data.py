"""
Synthetic data generation for SEDD training.

Creates high-quality synthetic datasets for different training stages,
following SmolLM3's approach of using synthetic data for specialization.
"""

import random
from typing import Dict, List

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer


class SyntheticCodeDataset(Dataset):
    """Synthetic code dataset for foundation training."""

    def __init__(self, samples: List[Dict], tokenizer_name: str = "gpt2", max_length: int = 512):
        self.samples = samples
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        text = sample["text"]

        # Tokenize
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "language": sample.get("language", "unknown"),
        }


def create_synthetic_code_dataset(
    num_samples: int = 10000, max_length: int = 512, tokenizer_name: str = "gpt2"
) -> SyntheticCodeDataset:
    """Create synthetic code dataset for foundation training."""

    samples = []

    # Templates for different code patterns
    function_templates = [
        "def {name}({params}):\n    {body}",
        "function {name}({params}) {{\n    {body}\n}}",
        "fn {name}({params}) -> {ret_type} {{\n    {body}\n}}",
        "func {name}({params}) {ret_type} {{\n    {body}\n}}",
    ]

    class_templates = [
        "class {name}:\n    def __init__(self{params}):\n        {init_body}\n    \n    def {method}(self{method_params}):\n        {method_body}",
        "class {name} {{\n    constructor({params}) {{\n        {init_body}\n    }}\n    \n    {method}({method_params}) {{\n        {method_body}\n    }}\n}}",
        "struct {name} {{\n    {fields}\n}}\n\nimpl {name} {{\n    fn new({params}) -> Self {{\n        {init_body}\n    }}\n}}",
    ]

    # Common programming patterns
    patterns = {
        "fibonacci": "if n <= 1:\n        return n\n    return {func}(n-1) + {func}(n-2)",
        "factorial": "if n <= 1:\n        return 1\n    return n * {func}(n-1)",
        "sum_array": "return sum(arr)"
        if random.random() > 0.5
        else "total = 0\n    for x in arr:\n        total += x\n    return total",
        "filter_even": "return [x for x in lst if x % 2 == 0]",
        "map_square": "return [x**2 for x in lst]",
        "binary_search": "left, right = 0, len(arr) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid + 1\n        else:\n            right = mid - 1\n    return -1",
    }

    # Generate samples
    for _ in range(num_samples):
        # Randomly choose pattern type
        pattern_type = random.choice(["function", "class", "algorithm", "data_structure"])

        if pattern_type == "function":
            template = random.choice(function_templates)
            name = (
                random.choice(["calculate", "process", "transform", "compute", "analyze"])
                + "_"
                + random.choice(["data", "value", "result", "output", "input"])
            )
            params = random.choice(["x", "a, b", "arr", "data", "n", ""])
            body = random.choice(list(patterns.values())).replace("{func}", name)

            code = template.format(
                name=name,
                params=params,
                body=body,
                ret_type=random.choice(["int", "float", "str", "bool", "list"]),
            )

            language = (
                "python"
                if template.startswith("def")
                else "javascript"
                if template.startswith("function")
                else "rust"
                if template.startswith("fn")
                else "go"
            )

        elif pattern_type == "class":
            template = random.choice(class_templates)
            name = random.choice(["Calculator", "Processor", "Manager", "Handler", "Service"])
            params = random.choice([", x", ", initial_value", "", ", config"])
            init_body = random.choice(
                ["self.value = x", "self.data = []", "self.result = 0", "pass"]
            )
            method = random.choice(["process", "compute", "execute", "run"])
            method_params = random.choice([", x", ", data", "", ", value"])
            method_body = random.choice(
                ["return self.value + x", "self.data.append(data)", "return len(self.data)", "pass"]
            )
            fields = "value: i32,\n    data: Vec<i32>"

            code = template.format(
                name=name,
                params=params,
                init_body=init_body,
                method=method,
                method_params=method_params,
                method_body=method_body,
                fields=fields,
            )

            language = (
                "python"
                if "def __init__" in code
                else "javascript"
                if "constructor" in code
                else "rust"
            )

        else:
            # Generate more complex algorithmic code
            code_snippets = [
                # Sorting algorithms
                """def bubble_sort(arr):
    n = len(arr)
    for i in range(n):
        for j in range(0, n-i-1):
            if arr[j] > arr[j+1]:
                arr[j], arr[j+1] = arr[j+1], arr[j]
    return arr""",
                # Tree traversal
                """def inorder_traversal(root):
    result = []

    def traverse(node):
        if node:
            traverse(node.left)
            result.append(node.val)
            traverse(node.right)

    traverse(root)
    return result""",
                # Dynamic programming
                """def longest_common_subsequence(text1, text2):
    m, n = len(text1), len(text2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if text1[i-1] == text2[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])

    return dp[m][n]""",
                # Graph algorithms
                """def dijkstra(graph, start):
    import heapq
    distances = {node: float('inf') for node in graph}
    distances[start] = 0
    pq = [(0, start)]

    while pq:
        current_distance, current_node = heapq.heappop(pq)

        if current_distance > distances[current_node]:
            continue

        for neighbor, weight in graph[current_node].items():
            distance = current_distance + weight
            if distance < distances[neighbor]:
                distances[neighbor] = distance
                heapq.heappush(pq, (distance, neighbor))

    return distances""",
            ]

            code = random.choice(code_snippets)
            language = "python"  # These examples are all Python

        samples.append(
            {
                "text": code,
                "language": language,
                "paradigm": "imperative"
                if pattern_type in ["function", "algorithm"]
                else "object-oriented",
            }
        )

    return SyntheticCodeDataset(samples, tokenizer_name, max_length)


def create_synthetic_math_dataset(
    num_samples: int = 5000, max_length: int = 512, tokenizer_name: str = "gpt2"
) -> SyntheticCodeDataset:
    """Create synthetic mathematical/algorithmic dataset for refinement stage."""

    samples = []

    # Mathematical operations and algorithms
    math_templates = [
        # Numerical methods
        """def newton_raphson(f, df, x0, tol=1e-6, max_iter=100):
    x = x0
    for i in range(max_iter):
        fx = f(x)
        if abs(fx) < tol:
            return x
        dfx = df(x)
        if dfx == 0:
            raise ValueError("Derivative is zero")
        x = x - fx / dfx
    return x""",
        # Matrix operations
        """def matrix_multiply(A, B):
    rows_A, cols_A = len(A), len(A[0])
    rows_B, cols_B = len(B), len(B[0])

    if cols_A != rows_B:
        raise ValueError("Matrix dimensions don't match")

    C = [[0 for _ in range(cols_B)] for _ in range(rows_A)]

    for i in range(rows_A):
        for j in range(cols_B):
            for k in range(cols_A):
                C[i][j] += A[i][k] * B[k][j]

    return C""",
        # Statistical functions
        """def calculate_statistics(data):
    n = len(data)
    mean = sum(data) / n
    variance = sum((x - mean) ** 2 for x in data) / n
    std_dev = variance ** 0.5

    sorted_data = sorted(data)
    median = sorted_data[n // 2] if n % 2 else (sorted_data[n//2 - 1] + sorted_data[n//2]) / 2

    return {
        'mean': mean,
        'variance': variance,
        'std_dev': std_dev,
        'median': median
    }""",
        # Optimization algorithms
        """def gradient_descent(f, grad_f, x0, learning_rate=0.01, max_iter=1000, tol=1e-6):
    x = x0
    history = [x]

    for i in range(max_iter):
        grad = grad_f(x)
        x_new = x - learning_rate * grad

        if np.linalg.norm(x_new - x) < tol:
            break

        x = x_new
        history.append(x)

    return x, history""",
    ]

    # Generate variations
    for _ in range(num_samples):
        base_code = random.choice(math_templates)

        # Add some variations
        if random.random() > 0.5:
            # Add comments
            lines = base_code.split("\n")
            commented = []
            for line in lines:
                if random.random() > 0.7 and line.strip() and not line.strip().startswith("#"):
                    commented.append(
                        f"    # {random.choice(['Calculate', 'Process', 'Update', 'Check'])} {random.choice(['value', 'result', 'state', 'parameter'])}"
                    )
                commented.append(line)
            base_code = "\n".join(commented)

        samples.append({"text": base_code, "language": "python", "paradigm": "mathematical"})

    return SyntheticCodeDataset(samples, tokenizer_name, max_length)


def create_diffusion_synthetic_dataset(
    num_samples: int = 2000, max_length: int = 512, tokenizer_name: str = "gpt2"
) -> SyntheticCodeDataset:
    """Create diffusion-specific synthetic dataset for specialization stage."""

    samples = []

    # Diffusion-related code patterns
    diffusion_templates = [
        # Noise scheduling
        """def cosine_noise_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)""",
        # Score computation
        """def compute_score(x_t, x_0, t, noise_schedule):
    alpha_t = noise_schedule.alpha(t)
    sigma_t = noise_schedule.sigma(t)

    # Score is the gradient of log p(x_t | x_0)
    score = -(x_t - alpha_t * x_0) / (sigma_t ** 2)
    return score""",
        # Sampling algorithms
        """def ddpm_sample_step(model, x_t, t, noise_schedule):
    # Predict noise
    predicted_noise = model(x_t, t)

    # Get schedule values
    beta_t = noise_schedule.beta(t)
    alpha_t = noise_schedule.alpha(t)
    alpha_bar_t = noise_schedule.alpha_bar(t)

    # Compute x_{t-1}
    mean = (1 / torch.sqrt(alpha_t)) * (x_t - (beta_t / torch.sqrt(1 - alpha_bar_t)) * predicted_noise)

    if t > 0:
        noise = torch.randn_like(x_t)
        std = torch.sqrt(beta_t)
        x_t_minus_1 = mean + std * noise
    else:
        x_t_minus_1 = mean

    return x_t_minus_1""",
        # Loss functions
        """def discrete_diffusion_loss(model, x_0, mask, num_timesteps):
    batch_size = x_0.shape[0]

    # Sample random timesteps
    t = torch.randint(0, num_timesteps, (batch_size,), device=x_0.device)

    # Forward diffusion
    x_t, target = forward_diffusion(x_0, t, mask)

    # Model prediction
    pred = model(x_t, t)

    # Compute loss
    loss = F.cross_entropy(
        pred.reshape(-1, pred.shape[-1]),
        target.reshape(-1),
        reduction='none'
    )

    # Apply mask
    loss = (loss.reshape(batch_size, -1) * mask).sum() / mask.sum()

    return loss""",
    ]

    # Generate samples
    for _ in range(num_samples):
        code = random.choice(diffusion_templates)

        # Add variations
        if random.random() > 0.6:
            # Add type hints
            code = code.replace("def ", "def ").replace(
                "(", "("
            )  # Placeholder for actual type hints

        samples.append({"text": code, "language": "python", "paradigm": "diffusion"})

    return SyntheticCodeDataset(samples, tokenizer_name, max_length)
