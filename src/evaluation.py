"""
Model evaluation module with comprehensive metrics and visualizations
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, average_precision_score
)
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Tuple, Any, Optional
import json
import joblib


class ModelEvaluator:
    """Comprehensive model evaluation class"""
    
    def __init__(self, model_name: str = "Model"):
        """
        Initialize ModelEvaluator
        
        Args:
            model_name: Name of the model for reporting
        """
        self.model_name = model_name
        self.metrics_history = []
        
    def calculate_all_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                            y_pred_proba: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        Calculate comprehensive evaluation metrics
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities (for ROC-AUC)
            
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        }
        
        # Add ROC-AUC if probabilities are available
        if y_pred_proba is not None and len(np.unique(y_true)) == 2:
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
            metrics['average_precision'] = average_precision_score(y_true, y_pred_proba)
        
        # Store metrics
        self.metrics_history.append({
            'model': self.model_name,
            **metrics
        })
        
        return metrics
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                            class_names: List[str] = None, 
                            save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot detailed confusion matrix
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: Names of classes
            save_path: Path to save the figure
            
        Returns:
            Matplotlib figure
        """
        cm = confusion_matrix(y_true, y_pred)
        
        if class_names is None:
            class_names = [f'Class {i}' for i in range(cm.shape[0])]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Create heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=class_names, 
                    yticklabels=class_names,
                    cbar_kws={'label': 'Count'},
                    ax=ax)
        
        # Calculate percentages
        cm_percentage = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j+0.5, i+0.8, f'({cm_percentage[i, j]:.1f}%)',
                       ha='center', va='center', fontsize=9, color='red')
        
        ax.set_title(f'Confusion Matrix - {self.model_name}', fontsize=14, pad=20)
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_roc_curve(self, y_true: np.ndarray, y_pred_proba: np.ndarray,
                      save_path: Optional[str] = None) -> Tuple[plt.Figure, Dict[str, Any]]:
        """
        Plot ROC curve with detailed analysis
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            save_path: Path to save the figure
            
        Returns:
            Matplotlib figure and ROC metrics
        """
        if len(np.unique(y_true)) != 2:
            raise ValueError("ROC curve requires binary classification")
        
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
        roc_auc = roc_auc_score(y_true, y_pred_proba)
        
        # Find optimal threshold (Youden's J statistic)
        youden_j = tpr - fpr
        optimal_idx = np.argmax(youden_j)
        optimal_threshold = thresholds[optimal_idx]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # ROC Curve
        ax1.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        ax1.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Random Classifier')
        ax1.scatter(fpr[optimal_idx], tpr[optimal_idx], s=100, 
                   color='red', zorder=5, 
                   label=f'Optimal Threshold: {optimal_threshold:.3f}')
        ax1.fill_between(fpr, tpr, alpha=0.2, color='darkorange')
        ax1.set_xlim([0.0, 1.0])
        ax1.set_ylim([0.0, 1.05])
        ax1.set_xlabel('False Positive Rate', fontsize=12)
        ax1.set_ylabel('True Positive Rate', fontsize=12)
        ax1.set_title(f'ROC Curve - {self.model_name}', fontsize=14, pad=20)
        ax1.legend(loc="lower right")
        ax1.grid(True, alpha=0.3)
        
        # Threshold analysis
        ax2.plot(thresholds, youden_j, 'b-', lw=2, label="Youden's J (TPR - FPR)")
        ax2.axvline(x=optimal_threshold, color='r', linestyle='--', 
                   label=f'Optimal: {optimal_threshold:.3f}')
        ax2.axvline(x=0.5, color='g', linestyle='--', label='Default: 0.5')
        ax2.set_xlabel('Threshold', fontsize=12)
        ax2.set_ylabel("Youden's J Statistic", fontsize=12)
        ax2.set_title('Threshold Optimization Analysis', fontsize=14, pad=20)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle(f'ROC Analysis - {self.model_name}', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        # ROC metrics
        roc_metrics = {
            'roc_auc': roc_auc,
            'optimal_threshold': optimal_threshold,
            'fpr_at_optimal': fpr[optimal_idx],
            'tpr_at_optimal': tpr[optimal_idx],
            'thresholds': thresholds.tolist(),
            'fpr': fpr.tolist(),
            'tpr': tpr.tolist()
        }
        
        return fig, roc_metrics
    
    def plot_precision_recall_curve(self, y_true: np.ndarray, y_pred_proba: np.ndarray,
                                   save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot precision-recall curve
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            save_path: Path to save the figure
            
        Returns:
            Matplotlib figure
        """
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
        avg_precision = average_precision_score(y_true, y_pred_proba)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Precision-Recall Curve
        ax1.plot(recall, precision, color='darkgreen', lw=2,
                label=f'Avg Precision = {avg_precision:.4f}')
        ax1.set_xlabel('Recall', fontsize=12)
        ax1.set_ylabel('Precision', fontsize=12)
        ax1.set_title(f'Precision-Recall Curve - {self.model_name}', fontsize=14, pad=20)
        ax1.legend(loc="upper right")
        ax1.grid(True, alpha=0.3)
        
        # Precision vs Threshold
        ax2.plot(thresholds, precision[:-1], 'b-', lw=2, label='Precision')
        ax2.plot(thresholds, recall[:-1], 'r-', lw=2, label='Recall')
        ax2.set_xlabel('Threshold', fontsize=12)
        ax2.set_ylabel('Score', fontsize=12)
        ax2.set_title('Precision & Recall vs Threshold', fontsize=14, pad=20)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle(f'Precision-Recall Analysis - {self.model_name}', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def create_model_comparison_chart(self, models_metrics: Dict[str, Dict[str, float]],
                                    save_path: Optional[str] = None) -> plt.Figure:
        """
        Create comparison chart for multiple models
        
        Args:
            models_metrics: Dictionary with model names as keys and metrics as values
            save_path: Path to save the figure
            
        Returns:
            Matplotlib figure
        """
        # Convert to DataFrame
        comparison_df = pd.DataFrame(models_metrics).T
        
        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        colors = plt.cm.Set3(np.linspace(0, 1, len(comparison_df)))
        
        for idx, metric in enumerate(metrics_to_plot):
            if metric in comparison_df.columns:
                ax = axes[idx]
                bars = ax.bar(range(len(comparison_df)), comparison_df[metric].values, 
                            color=colors[:len(comparison_df)])
                ax.set_title(f'{metric.upper()} Comparison', fontsize=12, fontweight='bold')
                ax.set_xticks(range(len(comparison_df)))
                ax.set_xticklabels(comparison_df.index, rotation=45, ha='right')
                ax.set_ylabel('Score')
                ax.grid(True, alpha=0.3)
                
                # Add value labels
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        # Remove empty subplots
        for idx in range(len(metrics_to_plot), len(axes)):
            fig.delaxes(axes[idx])
        
        plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def generate_comprehensive_report(self, y_true: np.ndarray, 
                                    y_pred: np.ndarray,
                                    y_pred_proba: Optional[np.ndarray] = None,
                                    class_names: Optional[List[str]] = None,
                                    output_dir: str = '../reports/') -> Dict[str, Any]:
        """
        Generate comprehensive evaluation report
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities
            class_names: Names of classes
            output_dir: Output directory for saving results
            
        Returns:
            Dictionary with all evaluation results
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Calculate metrics
        metrics = self.calculate_all_metrics(y_true, y_pred, y_pred_proba)
        
        # Generate visualizations
        fig_cm = self.plot_confusion_matrix(y_true, y_pred, class_names,
                                          save_path=f'{output_dir}/confusion_matrix.png')
        
        results = {
            'model_name': self.model_name,
            'metrics': metrics,
            'classification_report': classification_report(y_true, y_pred, 
                                                         target_names=class_names,
                                                         output_dict=True)
        }
        
        # Add ROC analysis for binary classification
        if y_pred_proba is not None and len(np.unique(y_true)) == 2:
            fig_roc, roc_metrics = self.plot_roc_curve(y_true, y_pred_proba,
                                                     save_path=f'{output_dir}/roc_curve.png')
            results['roc_analysis'] = roc_metrics
            
            fig_pr = self.plot_precision_recall_curve(y_true, y_pred_proba,
                                                    save_path=f'{output_dir}/precision_recall_curve.png')
        
        # Save metrics to JSON
        with open(f'{output_dir}/metrics.json', 'w') as f:
            json.dump(results, f, indent=4)
        
        # Print summary
        print(f"\n{'='*60}")
        print(f"EVALUATION REPORT: {self.model_name}")
        print(f"{'='*60}")
        print("\nPerformance Metrics:")
        for metric, value in metrics.items():
            print(f"  {metric.capitalize()}: {value:.4f}")
        
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, target_names=class_names))
        
        return results


def evaluate_multiple_models(models: Dict[str, Any],
                           X_val: np.ndarray, y_val: np.ndarray,
                           X_test: np.ndarray = None, y_test: np.ndarray = None) -> pd.DataFrame:
    """
    Evaluate multiple models on validation and optionally test sets
    
    Args:
        models: Dictionary of model names and model objects
        X_val: Validation features
        y_val: Validation labels
        X_test: Test features (optional)
        y_test: Test labels (optional)
        
    Returns:
        DataFrame with evaluation results
    """
    results = []
    
    for model_name, model in models.items():
        # Validation evaluation
        y_pred_val = model.predict(X_val)
        y_pred_proba_val = model.predict_proba(X_val)[:, 1] if hasattr(model, 'predict_proba') else None
        
        evaluator = ModelEvaluator(model_name)
        val_metrics = evaluator.calculate_all_metrics(y_val, y_pred_val, y_pred_proba_val)
        
        model_result = {
            'Model': model_name,
            'Val_Accuracy': val_metrics.get('accuracy', 0),
            'Val_Precision': val_metrics.get('precision', 0),
            'Val_Recall': val_metrics.get('recall', 0),
            'Val_F1': val_metrics.get('f1_score', 0),
            'Val_ROC_AUC': val_metrics.get('roc_auc', 0)
        }
        
        # Test evaluation if provided
        if X_test is not None and y_test is not None:
            y_pred_test = model.predict(X_test)
            y_pred_proba_test = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            test_metrics = evaluator.calculate_all_metrics(y_test, y_pred_test, y_pred_proba_test)
            
            model_result.update({
                'Test_Accuracy': test_metrics.get('accuracy', 0),
                'Test_Precision': test_metrics.get('precision', 0),
                'Test_Recall': test_metrics.get('recall', 0),
                'Test_F1': test_metrics.get('f1_score', 0),
                'Test_ROC_AUC': test_metrics.get('roc_auc', 0)
            })
        
        results.append(model_result)
    
    return pd.DataFrame(results)