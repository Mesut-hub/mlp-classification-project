"""
Model training module with MLP architectures and hyperparameter optimization
"""

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import optuna
import warnings
warnings.filterwarnings('ignore')
from typing import Dict, List, Tuple, Any, Optional
import joblib
from datetime import datetime
import json


class MLPModelTrainer:
    """MLP model trainer with multiple architectures"""
    
    def __init__(self, random_state: int = 42):
        """
        Initialize MLPModelTrainer
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.training_history = []
        
    def create_standard_models(self) -> Dict[str, MLPClassifier]:
        """
        Create the 5 standard MLP models as specified in the assignment
        
        Returns:
            Dictionary of model names and MLPClassifier instances
        """
        models_config = {
            'Model 1 - Simple': {
                'hidden_layer_sizes': (16,),
                'activation': 'relu',
                'learning_rate_init': 0.001,
                'max_iter': 1000,
                'random_state': self.random_state,
                'early_stopping': True,
                'validation_fraction': 0.1,
                'n_iter_no_change': 10
            },
            'Model 2 - Middle': {
                'hidden_layer_sizes': (32, 16),
                'activation': 'relu',
                'learning_rate_init': 0.005,
                'max_iter': 1000,
                'random_state': self.random_state,
                'early_stopping': True,
                'validation_fraction': 0.1,
                'n_iter_no_change': 10
            },
            'Model 3 - Wide': {
                'hidden_layer_sizes': (64, 64),
                'activation': 'tanh',
                'learning_rate_init': 0.001,
                'max_iter': 1000,
                'random_state': self.random_state,
                'early_stopping': True,
                'validation_fraction': 0.1,
                'n_iter_no_change': 10
            },
            'Model 4 - Deep': {
                'hidden_layer_sizes': (128, 64, 32),
                'activation': 'relu',
                'learning_rate_init': 0.0005,
                'max_iter': 1000,
                'random_state': self.random_state,
                'early_stopping': True,
                'validation_fraction': 0.1,
                'n_iter_no_change': 10
            },
            'Model 5 - Low Learning Rate': {
                'hidden_layer_sizes': (32,),
                'activation': 'relu',
                'learning_rate_init': 0.0001,
                'max_iter': 1000,
                'random_state': self.random_state,
                'early_stopping': True,
                'validation_fraction': 0.1,
                'n_iter_no_change': 10
            }
        }
        
        self.models = {}
        for name, params in models_config.items():
            self.models[name] = MLPClassifier(**params)
        
        return self.models
    
    def train_models(self, X_train: np.ndarray, y_train: np.ndarray,
                    X_val: np.ndarray = None, y_val: np.ndarray = None) -> Dict[str, MLPClassifier]:
        """
        Train all models
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            
        Returns:
            Dictionary of trained models
        """
        if not self.models:
            self.create_standard_models()
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            # Train model
            if X_val is not None and y_val is not None:
                # Use validation set for early stopping
                model.fit(X_train, y_train)
            else:
                # Rely on internal validation fraction
                model.fit(X_train, y_train)
            
            # Record training history
            train_accuracy = model.score(X_train, y_train)
            
            history_entry = {
                'model': name,
                'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'train_accuracy': train_accuracy,
                'n_iterations': model.n_iter_,
                'final_loss': model.loss_,
                'architecture': str(model.hidden_layer_sizes),
                'activation': model.activation,
                'learning_rate': model.learning_rate_init
            }
            
            if X_val is not None and y_val is not None:
                val_accuracy = model.score(X_val, y_val)
                history_entry['val_accuracy'] = val_accuracy
            
            self.training_history.append(history_entry)
            
            print(f"  Training accuracy: {train_accuracy:.4f}")
            print(f"  Iterations: {model.n_iter_}")
            print(f"  Final loss: {model.loss_:.4f}")
            if X_val is not None and y_val is not None:
                print(f"  Validation accuracy: {val_accuracy:.4f}")
        
        return self.models
    
    def get_best_model(self, X_val: np.ndarray = None, y_val: np.ndarray = None,
                      metric: str = 'accuracy') -> Tuple[str, MLPClassifier]:
        """
        Get the best model based on validation performance
        
        Args:
            X_val: Validation features
            y_val: Validation labels
            metric: Metric to use for comparison
            
        Returns:
            Tuple of (best_model_name, best_model)
        """
        if not self.models:
            raise ValueError("No models trained. Call train_models first.")
        
        if X_val is None or y_val is None:
            # Use training accuracy if no validation set
            scores = {name: model.score(X_val, y_val) if X_val is not None else model.score(X_val, y_val) 
                     for name, model in self.models.items()}
        else:
            # Calculate specified metric on validation set
            scores = {}
            for name, model in self.models.items():
                y_pred = model.predict(X_val)
                
                if metric == 'accuracy':
                    score = accuracy_score(y_val, y_pred)
                elif metric == 'f1':
                    score = f1_score(y_val, y_pred, average='weighted')
                else:
                    raise ValueError(f"Unsupported metric: {metric}")
                
                scores[name] = score
        
        # Find best model
        best_model_name = max(scores, key=scores.get)
        best_model = self.models[best_model_name]
        
        print(f"\n{'='*60}")
        print(f"BEST MODEL: {best_model_name}")
        print(f"Validation {metric}: {scores[best_model_name]:.4f}")
        print(f"Architecture: {best_model.hidden_layer_sizes}")
        print(f"{'='*60}")
        
        return best_model_name, best_model
    
    def save_models(self, output_dir: str = '../results/models/'):
        """
        Save trained models to disk
        
        Args:
            output_dir: Output directory
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        for name, model in self.models.items():
            # Create filename
            filename = name.lower().replace(' ', '_').replace('-', '_') + '.pkl'
            filepath = os.path.join(output_dir, filename)
            
            # Save model
            joblib.dump(model, filepath)
            print(f"Saved model: {name} -> {filepath}")
        
        # Save training history
        history_df = pd.DataFrame(self.training_history)
        history_df.to_csv(os.path.join(output_dir, 'training_history.csv'), index=False)
        
        print(f"\nModels saved to: {output_dir}")


class OptunaOptimizer:
    """Hyperparameter optimization using Optuna"""
    
    def __init__(self, direction: str = 'maximize', 
                 metric: str = 'accuracy',
                 n_trials: int = 150,
                 random_state: int = 42):
        """
        Initialize OptunaOptimizer
        
        Args:
            direction: Optimization direction ('maximize' or 'minimize')
            metric: Metric to optimize ('accuracy' or 'f1')
            n_trials: Number of optimization trials
            random_state: Random seed
        """
        self.direction = direction
        self.metric = metric
        self.n_trials = n_trials
        self.random_state = random_state
        self.study = None
        self.best_model = None
        self.optimization_history = []
        
    def create_objective_function(self, X_train: np.ndarray, y_train: np.ndarray,
                                 X_val: np.ndarray, y_val: np.ndarray):
        """
        Create objective function for Optuna
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            
        Returns:
            Objective function
        """
        def objective(trial):
            # Define hyperparameter search space
            hidden_layers = trial.suggest_int('n_layers', 1, 4)
            layer_sizes = []
            for i in range(hidden_layers):
                layer_sizes.append(trial.suggest_int(f'n_units_l{i}', 8, 256))
            
            params = {
                'hidden_layer_sizes': tuple(layer_sizes),
                'activation': trial.suggest_categorical('activation', ['relu', 'tanh', 'logistic']),
                'solver': trial.suggest_categorical('solver', ['adam', 'sgd']),
                'alpha': trial.suggest_loguniform('alpha', 1e-6, 1e-2),
                'learning_rate_init': trial.suggest_loguniform('learning_rate_init', 1e-5, 1e-1),
                'batch_size': trial.suggest_categorical('batch_size', [16, 32, 64, 128]),
                'max_iter': 500,
                'early_stopping': True,
                'validation_fraction': 0.1,
                'n_iter_no_change': 10,
                'random_state': self.random_state
            }
            
            try:
                # Create and train model
                model = MLPClassifier(**params)
                model.fit(X_train, y_train)
                
                # Predict on validation set
                y_pred = model.predict(X_val)
                
                # Calculate score
                if self.metric == 'accuracy':
                    score = accuracy_score(y_val, y_pred)
                elif self.metric == 'f1':
                    score = f1_score(y_val, y_pred, average='weighted')
                else:
                    score = accuracy_score(y_val, y_pred)
                
                # Record trial information
                trial_info = {
                    'trial_number': trial.number,
                    'params': params.copy(),
                    'score': score,
                    'n_iterations': model.n_iter_,
                    'loss': model.loss_
                }
                self.optimization_history.append(trial_info)
                
                return score
                
            except Exception as e:
                # Return negative score for failed trials
                print(f"Trial {trial.number} failed: {str(e)}")
                return -1.0
        
        return objective
    
    def optimize(self, X_train: np.ndarray, y_train: np.ndarray,
                X_val: np.ndarray, y_val: np.ndarray) -> Dict[str, Any]:
        """
        Run hyperparameter optimization
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            
        Returns:
            Dictionary with optimization results
        """
        print(f"\nStarting Optuna optimization ({self.n_trials} trials)...")
        print(f"Optimizing for: {self.metric}")
        print(f"Direction: {self.direction}")
        
        # Create study
        self.study = optuna.create_study(
            direction=self.direction,
            study_name='mlp_hyperparameter_optimization',
            sampler=optuna.samplers.TPESampler(seed=self.random_state)
        )
        
        # Create objective function
        objective = self.create_objective_function(X_train, y_train, X_val, y_val)
        
        # Run optimization
        self.study.optimize(objective, n_trials=self.n_trials, show_progress_bar=True)
        
        # Get best trial
        best_trial = self.study.best_trial
        
        # Train best model with more iterations
        best_params = best_trial.params.copy()
        
        # Convert to MLPClassifier format
        if 'n_layers' in best_params:
            n_layers = best_params.pop('n_layers')
            layer_sizes = tuple(best_params.pop(f'n_units_l{i}') for i in range(n_layers))
            best_params['hidden_layer_sizes'] = layer_sizes
        
        # Add fixed parameters
        best_params.update({
            'max_iter': 1000,
            'random_state': self.random_state,
            'early_stopping': True,
            'validation_fraction': 0.1
        })
        
        # Train final model
        self.best_model = MLPClassifier(**best_params)
        self.best_model.fit(X_train, y_train)
        
        # Compile results
        results = {
            'best_trial_number': best_trial.number,
            'best_score': best_trial.value,
            'best_params': best_params,
            'n_trials_completed': len(self.study.trials),
            'optimization_history': self.optimization_history
        }
        
        # Print results
        self.print_results(results)
        
        return results
    
    def print_results(self, results: Dict[str, Any]):
        """Print optimization results"""
        print(f"\n{'='*60}")
        print("OPTUNA OPTIMIZATION RESULTS")
        print(f"{'='*60}")
        print(f"\nBest trial number: {results['best_trial_number']}")
        print(f"Best {self.metric}: {results['best_score']:.4f}")
        print(f"Trials completed: {results['n_trials_completed']}")
        
        print("\nBest hyperparameters:")
        for key, value in results['best_params'].items():
            print(f"  {key}: {value}")
    
    def save_results(self, output_dir: str = '../results/optuna/'):
        """
        Save optimization results
        
        Args:
            output_dir: Output directory
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        if self.study is None:
            print("No optimization results to save. Run optimize() first.")
            return
        
        # Save study
        joblib.dump(self.study, os.path.join(output_dir, 'optuna_study.pkl'))
        
        # Save best model
        if self.best_model is not None:
            joblib.dump(self.best_model, os.path.join(output_dir, 'optuna_best_model.pkl'))
        
        # Save results as JSON
        results_dict = {
            'best_params': self.study.best_params,
            'best_value': self.study.best_value,
            'best_trial_number': self.study.best_trial.number,
            'optimization_direction': self.direction,
            'optimization_metric': self.metric,
            'n_trials': self.n_trials,
            'trials_completed': len(self.study.trials)
        }
        
        with open(os.path.join(output_dir, 'optuna_results.json'), 'w') as f:
            json.dump(results_dict, f, indent=4)
        
        # Save optimization history
        history_df = pd.DataFrame(self.optimization_history)
        history_df.to_csv(os.path.join(output_dir, 'optimization_history.csv'), index=False)
        
        print(f"\nOptimization results saved to: {output_dir}")


def create_model_pipeline(X_train: np.ndarray, y_train: np.ndarray,
                         X_val: np.ndarray, y_val: np.ndarray,
                         use_optuna: bool = True,
                         n_trials: int = 150) -> Dict[str, Any]:
    """
    Create complete model training pipeline
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        use_optuna: Whether to use Optuna for hyperparameter optimization
        n_trials: Number of Optuna trials
        
    Returns:
        Dictionary with all trained models and results
    """
    results = {}
    
    # Step 1: Train standard models
    print("\n" + "="*60)
    print("STEP 1: TRAINING STANDARD MLP MODELS")
    print("="*60)
    
    trainer = MLPModelTrainer(random_state=42)
    standard_models = trainer.create_standard_models()
    trainer.train_models(X_train, y_train, X_val, y_val)
    
    # Get best standard model
    best_standard_name, best_standard_model = trainer.get_best_model(X_val, y_val)
    
    results['standard_models'] = standard_models
    results['best_standard_model'] = {
        'name': best_standard_name,
        'model': best_standard_model
    }
    results['training_history'] = trainer.training_history
    
    # Save standard models
    trainer.save_models('../results/standard_models/')
    
    # Step 2: Hyperparameter optimization with Optuna
    if use_optuna:
        print("\n" + "="*60)
        print("STEP 2: HYPERPARAMETER OPTIMIZATION WITH OPTUNA")
        print("="*60)
        
        optimizer = OptunaOptimizer(
            direction='maximize',
            metric='f1',
            n_trials=n_trials,
            random_state=42
        )
        
        optuna_results = optimizer.optimize(X_train, y_train, X_val, y_val)
        results['optuna_results'] = optuna_results
        results['optuna_best_model'] = optimizer.best_model
        
        # Save Optuna results
        optimizer.save_results()
    
    return results