"""
Enhanced hyperparameter optimizers with state-of-the-art non-linear methods.
"""

import numpy as np
import logging
from typing import Dict, Any, Tuple, List, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

class OptunaBayesianOptimizer:
    """Bayesian optimization using Optuna (Tree-structured Parzen Estimator)."""
    
    def __init__(self, hyperparams, objective_function, n_trials=50, maximize=True):
        self.hyperparams = hyperparams
        self.objective_function = objective_function
        self.n_trials = n_trials
        self.maximize = maximize
        self.study = None
        
    def optimize(self):
        """Run Bayesian optimization with Optuna."""
        try:
            import optuna
        except ImportError:
            raise ImportError("Please install optuna: pip install optuna")
        
        direction = "maximize" if self.maximize else "minimize"
        self.study = optuna.create_study(direction=direction)
        
        def objective(trial):
            config = {}
            all_params = self.hyperparams.get_all_params()
            
            for name, param in all_params.items():
                if param.param_type.value == "continuous":
                    if param.log_scale and param.min_val > 0:
                        config[name] = trial.suggest_float(name, param.min_val, param.max_val, log=True)
                    else:
                        config[name] = trial.suggest_float(name, param.min_val, param.max_val)
                elif param.param_type.value == "discrete":
                    config[name] = trial.suggest_int(name, param.min_val, param.max_val)
                elif param.param_type.value == "categorical":
                    config[name] = trial.suggest_categorical(name, param.choices)
                elif param.param_type.value == "boolean":
                    config[name] = trial.suggest_categorical(name, [True, False])
            
            # Ensure d_model divisible by num_heads
            if "d_model" in config and "num_heads" in config:
                d_model = config["d_model"]
                num_heads = config["num_heads"]
                config["d_model"] = (d_model // num_heads) * num_heads
                if config["d_model"] < 64:
                    config["d_model"] = 64
            
            result = self.objective_function(config)
            if isinstance(result, tuple):
                score, metrics = result
            else:
                score = result
            
            return score
        
        self.study.optimize(objective, n_trials=self.n_trials)
        
        return {
            "best_config": self.study.best_params,
            "best_score": self.study.best_value,
            "study": self.study
        }

class ParticleSwarmOptimizer:
    """Particle Swarm Optimization for continuous parameters."""
    
    def __init__(self, hyperparams, objective_function, n_particles=20, n_iterations=50, 
                 w=0.9, c1=2.0, c2=2.0, maximize=True):
        self.hyperparams = hyperparams
        self.objective_function = objective_function
        self.n_particles = n_particles
        self.n_iterations = n_iterations
        self.w = w  # Inertia weight
        self.c1 = c1  # Cognitive coefficient
        self.c2 = c2  # Social coefficient
        self.maximize = maximize
        
    def optimize(self):
        """Run Particle Swarm Optimization."""
        # Get continuous parameters only
        all_params = self.hyperparams.get_all_params()
        continuous_params = {
            name: param for name, param in all_params.items() 
            if param.param_type.value in ["continuous", "discrete"]
        }
        
        if not continuous_params:
            raise ValueError("PSO requires at least one continuous parameter")
        
        param_names = list(continuous_params.keys())
        n_dims = len(param_names)
        
        # Initialize particles
        positions = np.random.uniform(0, 1, (self.n_particles, n_dims))
        velocities = np.random.uniform(-0.1, 0.1, (self.n_particles, n_dims))
        
        personal_best_positions = positions.copy()
        personal_best_scores = np.full(self.n_particles, 
                                     -np.inf if self.maximize else np.inf)
        
        global_best_position = positions[0].copy()
        global_best_score = -np.inf if self.maximize else np.inf
        
        for iteration in range(self.n_iterations):
            for i in range(self.n_particles):
                # Convert position to config
                config = self._position_to_config(positions[i], param_names, continuous_params)
                
                # Evaluate
                result = self.objective_function(config)
                score = result[0] if isinstance(result, tuple) else result
                
                # Update personal best
                is_better = (score > personal_best_scores[i]) if self.maximize else (score < personal_best_scores[i])
                if is_better:
                    personal_best_scores[i] = score
                    personal_best_positions[i] = positions[i].copy()
                    
                    # Update global best
                    is_global_better = (score > global_best_score) if self.maximize else (score < global_best_score)
                    if is_global_better:
                        global_best_score = score
                        global_best_position = positions[i].copy()
            
            # Update velocities and positions
            for i in range(self.n_particles):
                r1, r2 = np.random.random(n_dims), np.random.random(n_dims)
                
                velocities[i] = (self.w * velocities[i] + 
                               self.c1 * r1 * (personal_best_positions[i] - positions[i]) +
                               self.c2 * r2 * (global_best_position - positions[i]))
                
                positions[i] += velocities[i]
                positions[i] = np.clip(positions[i], 0, 1)
            
            logger.info(f"PSO Iteration {iteration+1}/{self.n_iterations}: best_score={global_best_score:.4f}")
        
        best_config = self._position_to_config(global_best_position, param_names, continuous_params)
        return {
            "best_config": best_config,
            "best_score": global_best_score
        }
    
    def _position_to_config(self, position, param_names, continuous_params):
        """Convert PSO position to hyperparameter config."""
        config = {}
        
        for i, name in enumerate(param_names):
            param = continuous_params[name]
            pos = position[i]
            
            if param.param_type.value == "continuous":
                if param.log_scale and param.min_val > 0:
                    log_min = np.log(param.min_val)
                    log_max = np.log(param.max_val)
                    value = np.exp(log_min + pos * (log_max - log_min))
                else:
                    value = param.min_val + pos * (param.max_val - param.min_val)
                config[name] = float(value)
            elif param.param_type.value == "discrete":
                value = int(param.min_val + pos * (param.max_val - param.min_val))
                config[name] = value
        
        # Add default values for categorical/boolean params
        all_params = self.hyperparams.get_all_params()
        for name, param in all_params.items():
            if name not in config:
                config[name] = param.default
        
        return config

class DifferentialEvolutionOptimizer:
    """Differential Evolution for global optimization."""
    
    def __init__(self, hyperparams, objective_function, population_size=15, 
                 max_generations=50, F=0.8, CR=0.9, maximize=True):
        self.hyperparams = hyperparams
        self.objective_function = objective_function
        self.population_size = population_size
        self.max_generations = max_generations
        self.F = F  # Differential weight
        self.CR = CR  # Crossover probability
        self.maximize = maximize
        
    def optimize(self):
        """Run Differential Evolution."""
        # Similar to PSO but uses DE mutation/crossover
        all_params = self.hyperparams.get_all_params()
        continuous_params = {
            name: param for name, param in all_params.items() 
            if param.param_type.value in ["continuous", "discrete"]
        }
        
        param_names = list(continuous_params.keys())
        n_dims = len(param_names)
        
        # Initialize population
        population = np.random.uniform(0, 1, (self.population_size, n_dims))
        fitness = np.full(self.population_size, -np.inf if self.maximize else np.inf)
        
        # Evaluate initial population
        for i in range(self.population_size):
            config = self._position_to_config(population[i], param_names, continuous_params)
            result = self.objective_function(config)
            fitness[i] = result[0] if isinstance(result, tuple) else result
        
        best_idx = np.argmax(fitness) if self.maximize else np.argmin(fitness)
        best_solution = population[best_idx].copy()
        best_fitness = fitness[best_idx]
        
        for generation in range(self.max_generations):
            for i in range(self.population_size):
                # Select three random individuals (different from current)
                candidates = [j for j in range(self.population_size) if j != i]
                if len(candidates) < 3:
                    # Not enough candidates, skip this individual
                    continue
                a, b, c = np.random.choice(candidates, 3, replace=False)
                
                # Mutation: v = a + F * (b - c)
                mutant = population[a] + self.F * (population[b] - population[c])
                mutant = np.clip(mutant, 0, 1)
                
                # Crossover
                trial = population[i].copy()
                for j in range(n_dims):
                    if np.random.random() < self.CR:
                        trial[j] = mutant[j]
                
                # Ensure at least one parameter is from mutant
                if np.array_equal(trial, population[i]):
                    j = np.random.randint(0, n_dims)
                    trial[j] = mutant[j]
                
                # Evaluate trial
                config = self._position_to_config(trial, param_names, continuous_params)
                result = self.objective_function(config)
                trial_fitness = result[0] if isinstance(result, tuple) else result
                
                # Selection
                is_better = (trial_fitness > fitness[i]) if self.maximize else (trial_fitness < fitness[i])
                if is_better:
                    population[i] = trial
                    fitness[i] = trial_fitness
                    
                    # Update global best
                    is_global_better = (trial_fitness > best_fitness) if self.maximize else (trial_fitness < best_fitness)
                    if is_global_better:
                        best_solution = trial.copy()
                        best_fitness = trial_fitness
            
            logger.info(f"DE Generation {generation+1}/{self.max_generations}: best_fitness={best_fitness:.4f}")
        
        best_config = self._position_to_config(best_solution, param_names, continuous_params)
        return {
            "best_config": best_config,
            "best_score": best_fitness
        }
    
    def _position_to_config(self, position, param_names, continuous_params):
        """Convert position to hyperparameter config."""
        config = {}
        
        for i, name in enumerate(param_names):
            param = continuous_params[name]
            pos = position[i]
            
            if param.param_type.value == "continuous":
                if param.log_scale and param.min_val > 0:
                    log_min = np.log(param.min_val)
                    log_max = np.log(param.max_val)
                    value = np.exp(log_min + pos * (log_max - log_min))
                else:
                    value = param.min_val + pos * (param.max_val - param.min_val)
                config[name] = float(value)
            elif param.param_type.value == "discrete":
                value = int(param.min_val + pos * (param.max_val - param.min_val))
                config[name] = value
        
        # Add defaults for other params
        all_params = self.hyperparams.get_all_params()
        for name, param in all_params.items():
            if name not in config:
                config[name] = param.default
        
        return config