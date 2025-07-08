# Ray Core Basics

Ray Core is a distributed computing framework providing essential primitives for building scalable Python applications. The key components are:

## Installation
```python
pip install -U ray
ray.init()  # Initialize Ray (automatic in recent versions)
```

## Tasks: Parallel Function Execution
```python
@ray.remote
def square(x):
    return x * x

futures = [square.remote(i) for i in range(4)]
results = ray.get(futures)  # [0, 1, 4, 9]
```

## Actors: Stateful Distributed Workers
```python
@ray.remote
class Counter:
    def __init__(self):
        self.i = 0

    def get(self):
        return self.i

    def incr(self, value):
        self.i += value

c = Counter.remote()
for _ in range(10):
    c.incr.remote(1)
print(ray.get(c.get.remote()))  # 10
```

## Object Management
```python
import numpy as np

@ray.remote
def sum_matrix(matrix):
    return np.sum(matrix)

# Implicit object creation
result1 = ray.get(sum_matrix.remote(np.ones((100, 100))))

# Explicit object storage
matrix_ref = ray.put(np.ones((1000, 1000)))
result2 = ray.get(sum_matrix.remote(matrix_ref))
```

## Key Concepts
- Tasks are stateless, parallel function executions
- Actors maintain state across method calls
- Ray's object store efficiently manages distributed data
- Object references enable lazy execution and minimize data copying

## Recommended Next Steps
- Explore the Ray dashboard for performance monitoring
- Study detailed user guides on tasks, actors, and objects
- Experiment with combining Ray primitives for complex distributed computations

## Important Notes
- Ray automatically initializes in recent versions
- Tasks and actors can be called with `.remote()`
- Use `ray.get()` to retrieve results from object references
