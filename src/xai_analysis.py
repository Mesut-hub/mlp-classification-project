"""
Explainable AI (XAI) module with SHAP analysis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from typing import Dict, List, Tuple, Any, Optional
import warnings
warnings.filterwarnings('ignore')


class SHAPAnalyzer:
    """SHAP-based model explainability analysis"""
    
    def __init__(self, model, feature_names: List[str], class_names: List[str] = None):
        """
        Initialize SHAPAnalyzer
        
        Args:
            model: Trained model with predict_proba method
            feature_names: List of feature names
            class_names: List of class names
        """
        self.model = model
        self.feature_names = feature_names
        self.class_names = class_names if class_names else ['Class 0', 'Class 1']
        self.explainer = None
        self.shap_values = None
        
    def create_explainer(self, X_background: np.ndarray, 
                        explainer_type: str = 'kernel') -> shap.Explainer:
        """
        Create SHAP explainer
        
        Args:
            X_background: Background dataset for explainer
            explainer_type: Type of SHAP explainer ('kernel', 'tree', 'deep')
            
        Returns:
            SHAP explainer
        """
        print(f"Creating {explainer_type} SHAP explainer...")
        
        if explainer_type == 'kernel':
            # Kernel SHAP for any model
            self.explainer = shap.KernelExplainer(self.model.predict_proba, X_background)
        elif explainer_type == 'tree':
            # Tree SHAP for tree-based models
            self.explainer = shap.TreeExplainer(self.model)
        elif explainer_type == 'deep':
            # Deep SHAP for neural networks
            self.explainer = shap.DeepExplainer(self.model, X_background)
        else:
            raise ValueError(f"Unsupported explainer type: {explainer_type}")
        
        print(f"Explainer created: {type(self.explainer).__name__}")
        return self.explainer
    
    def calculate_shap_values(self, X: np.ndarray, 
                            n_samples: Optional[int] = None) -> np.ndarray:
        """
        Calculate SHAP values for given data
        
        Args:
            X: Data to explain
            n_samples: Number of samples to use (None for all)
            
        Returns:
            SHAP values
        """
        if self.explainer is None:
            raise ValueError("Explainer not created. Call create_explainer first.")
        
        print(f"Calculating SHAP values for {X.shape[0]} samples...")
        
        # Sample data if specified
        if n_samples and n_samples < X.shape[0]:
            indices = np.random.choice(X.shape[0], n_samples, replace=False)
            X_sample = X[indices]
        else:
            X_sample = X
        
        # Calculate SHAP values
        self.shap_values = self.explainer.shap_values(X_sample)
        
        print(f"SHAP values calculated. Shape: {self.shap_values[0].shape}")
        return self.shap_values
    
    def plot_summary(self, X: np.ndarray, 
                    plot_type: str = 'dot',
                    max_display: int = 20,
                    save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot SHAP summary plot
        
        Args:
            X: Data used for SHAP values
            plot_type: Type of summary plot ('dot', 'bar', 'violin')
            max_display: Maximum number of features to display
            save_path: Path to save the figure
            
        Returns:
            Matplotlib figure
        """
        if self.shap_values is None:
            raise ValueError("SHAP values not calculated. Call calculate_shap_values first.")
        
        # For binary classification, use class 1 SHAP values
        shap_values_to_plot = self.shap_values[1] if len(self.shap_values) > 1 else self.shap_values[0]
        
        fig = plt.figure(figsize=(12, 8))
        
        if plot_type == 'dot':
            shap.summary_plot(shap_values_to_plot, X, 
                            feature_names=self.feature_names,
                            max_display=max_display,
                            show=False)
            plt.title('SHAP Summary Plot (Dot)', fontsize=14, pad=20)
            
        elif plot_type == 'bar':
            shap.summary_plot(shap_values_to_plot, X, 
                            feature_names=self.feature_names,
                            plot_type='bar',
                            max_display=max_display,
                            show=False)
            plt.title('SHAP Feature Importance (Bar)', fontsize=14, pad=20)
            
        elif plot_type == 'violin':
            # Custom violin plot
            shap_df = pd.DataFrame(shap_values_to_plot, columns=self.feature_names)
            shap_df_melted = shap_df.melt(var_name='Feature', value_name='SHAP Value')
            
            # Get top features by absolute mean
            feature_importance = np.abs(shap_values_to_plot).mean(axis=0)
            top_features_idx = np.argsort(feature_importance)[-max_display:]
            top_features = [self.feature_names[i] for i in top_features_idx]
            
            # Filter and plot
            filtered_df = shap_df_melted[shap_df_melted['Feature'].isin(top_features)]
            
            plt.figure(figsize=(12, 8))
            sns.violinplot(data=filtered_df, x='SHAP Value', y='Feature', 
                          order=top_features[::-1])
            plt.title('SHAP Value Distribution (Violin Plot)', fontsize=14, pad=20)
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_feature_importance(self, plot_type: str = 'bar',
                              max_features: int = 15,
                              save_path: Optional[str] = None) -> Tuple[plt.Figure, pd.DataFrame]:
        """
        Plot feature importance based on SHAP values
        
        Args:
            plot_type: Type of plot ('bar', 'horizontal_bar')
            max_features: Maximum number of features to display
            save_path: Path to save the figure
            
        Returns:
            Tuple of (figure, feature importance DataFrame)
        """
        if self.shap_values is None:
            raise ValueError("SHAP values not calculated. Call calculate_shap_values first.")
        
        # Calculate feature importance (mean absolute SHAP value)
        shap_values_to_use = self.shap_values[1] if len(self.shap_values) > 1 else self.shap_values[0]
        feature_importance = np.abs(shap_values_to_use).mean(axis=0)
        
        # Create DataFrame
        importance_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Mean|SHAP|': feature_importance,
            'Mean_SHAP': np.mean(shap_values_to_use, axis=0),
            'Std_SHAP': np.std(shap_values_to_use, axis=0)
        }).sort_values('Mean|SHAP|', ascending=False)
        
        # Select top features
        top_features_df = importance_df.head(max_features)
        
        # Create plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 10))
        
        # Bar plot of absolute importance
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_features_df)))
        bars = ax1.barh(range(len(top_features_df)), top_features_df['Mean|SHAP|'].values,
                       color=colors)
        ax1.set_yticks(range(len(top_features_df)))
        ax1.set_yticklabels(top_features_df['Feature'].values)
        ax1.set_xlabel('Mean Absolute SHAP Value', fontsize=12)
        ax1.set_title('Feature Importance (Mean |SHAP|)', fontsize=14, pad=20)
        ax1.grid(True, alpha=0.3, axis='x')
        ax1.invert_yaxis()
        
        # Add value labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax1.text(width * 1.01, bar.get_y() + bar.get_height()/2,
                    f'{width:.4f}', va='center', fontsize=9)
        
        # Scatter plot of mean SHAP vs standard deviation
        scatter = ax2.scatter(top_features_df['Mean_SHAP'], top_features_df['Std_SHAP'],
                             s=top_features_df['Mean|SHAP|'] * 500, alpha=0.6,
                             c=range(len(top_features_df)), cmap='viridis')
        
        # Add feature labels
        for i, row in top_features_df.iterrows():
            ax2.annotate(row['Feature'][:20], (row['Mean_SHAP'], row['Std_SHAP']),
                        xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        ax2.axvline(x=0, color='red', linestyle='--', alpha=0.5)
        ax2.set_xlabel('Mean SHAP Value', fontsize=12)
        ax2.set_ylabel('Standard Deviation of SHAP', fontsize=12)
        ax2.set_title('SHAP Value Distribution', fontsize=14, pad=20)
        ax2.grid(True, alpha=0.3)
        
        # Add colorbar
        plt.colorbar(scatter, ax=ax2, label='Feature Rank')
        
        plt.suptitle('SHAP Feature Importance Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig, importance_df
    
    def plot_force_plot(self, X: np.ndarray, sample_idx: int = 0,
                       save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot SHAP force plot for a single sample
        
        Args:
            X: Data used for SHAP values
            sample_idx: Index of sample to explain
            save_path: Path to save the figure
            
        Returns:
            Matplotlib figure
        """
        if self.shap_values is None:
            raise ValueError("SHAP values not calculated. Call calculate_shap_values first.")
        
        # Get SHAP values for the sample
        shap_values_sample = self.shap_values[1][sample_idx] if len(self.shap_values) > 1 else self.shap_values[0][sample_idx]
        
        # Create force plot
        fig = plt.figure(figsize=(14, 6))
        
        # Get expected value
        expected_value = self.explainer.expected_value[1] if hasattr(self.explainer.expected_value, '__len__') else self.explainer.expected_value
        
        # Create force plot using matplotlib
        feature_order = np.argsort(np.abs(shap_values_sample))[::-1]
        features_sorted = [self.feature_names[i] for i in feature_order]
        shap_values_sorted = shap_values_sample[feature_order]
        
        # Calculate cumulative sum
        cumulative = expected_value + np.cumsum(shap_values_sorted)
        
        # Create waterfall-like plot
        y_pos = np.arange(len(features_sorted[:10]))
        
        # Plot positive and negative contributions separately
        positive_idx = shap_values_sorted[:10] > 0
        negative_idx = shap_values_sorted[:10] < 0
        
        ax = plt.gca()
        ax.barh(y_pos[positive_idx], shap_values_sorted[:10][positive_idx], 
                color='red', alpha=0.7, label='Positive Contribution')
        ax.barh(y_pos[negative_idx], shap_values_sorted[:10][negative_idx], 
                color='blue', alpha=0.7, label='Negative Contribution')
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(features_sorted[:10])
        ax.set_xlabel('SHAP Value Contribution', fontsize=12)
        ax.set_title(f'Force Plot - Sample {sample_idx}', fontsize=14, pad=20)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='x')
        
        # Add baseline and prediction lines
        ax.axvline(x=expected_value, color='green', linestyle='--', 
                  label=f'Expected Value: {expected_value:.3f}')
        ax.axvline(x=expected_value + np.sum(shap_values_sorted), 
                  color='purple', linestyle='--', 
                  label=f'Prediction: {expected_value + np.sum(shap_values_sorted):.3f}')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_decision_plot(self, X: np.ndarray, sample_indices: List[int] = None,
                          max_display: int = 10,
                          save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot SHAP decision plot for multiple samples
        
        Args:
            X: Data used for SHAP values
            sample_indices: List of sample indices to plot
            max_display: Maximum number of features to display
            save_path: Path to save the figure
            
        Returns:
            Matplotlib figure
        """
        if self.shap_values is None:
            raise ValueError("SHAP values not calculated. Call calculate_shap_values first.")
        
        if sample_indices is None:
            sample_indices = list(range(min(10, X.shape[0])))
        
        # Get SHAP values for selected samples
        shap_values_samples = self.shap_values[1][sample_indices] if len(self.shap_values) > 1 else self.shap_values[0][sample_indices]
        
        # Create decision plot
        fig = plt.figure(figsize=(14, 10))
        
        # Get expected value
        expected_value = self.explainer.expected_value[1] if hasattr(self.explainer.expected_value, '__len__') else self.explainer.expected_value
        
        # Sort features by average absolute SHAP value across samples
        avg_abs_shap = np.abs(shap_values_samples).mean(axis=0)
        top_features_idx = np.argsort(avg_abs_shap)[-max_display:]
        top_features = [self.feature_names[i] for i in top_features_idx]
        
        # Plot decision paths for each sample
        for i, idx in enumerate(sample_indices):
            # Get SHAP values for this sample
            sample_shap = shap_values_samples[i][top_features_idx]
            
            # Calculate cumulative sum
            cumulative = expected_value + np.cumsum(sample_shap[::-1])
            
            # Plot decision path
            plt.plot(range(max_display), cumulative, 
                    marker='o', linewidth=2, alpha=0.7,
                    label=f'Sample {idx}')
        
        # Customize plot
        plt.xticks(range(max_display), top_features[::-1], rotation=45, ha='right')
        plt.ylabel('Model Output', fontsize=12)
        plt.xlabel('Features (ordered by importance)', fontsize=12)
        plt.title('SHAP Decision Plot', fontsize=14, pad=20)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Add expected value line
        plt.axhline(y=expected_value, color='red', linestyle='--', 
                   alpha=0.5, label=f'Expected Value: {expected_value:.3f}')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_dependence_plots(self, X: np.ndarray, 
                            feature_indices: List[int] = None,
                            interaction_index: str = 'auto',
                            save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot SHAP dependence plots
        
        Args:
            X: Data used for SHAP values
            feature_indices: Indices of features to plot
            interaction_index: Feature for interaction coloring
            save_path: Path to save the figure
            
        Returns:
            Matplotlib figure
        """
        if self.shap_values is None:
            raise ValueError("SHAP values not calculated. Call calculate_shap_values first.")
        
        shap_values_to_use = self.shap_values[1] if len(self.shap_values) > 1 else self.shap_values[0]
        
        if feature_indices is None:
            # Select top 4 features by importance
            feature_importance = np.abs(shap_values_to_use).mean(axis=0)
            feature_indices = np.argsort(feature_importance)[-4:]
        
        # Create subplots
        n_features = len(feature_indices)
        n_cols = min(2, n_features)
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5*n_rows))
        
        if n_features == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        # Plot dependence plots
        for idx, (ax, feat_idx) in enumerate(zip(axes, feature_indices)):
            if idx < n_features:
                shap.dependence_plot(feat_idx, shap_values_to_use, X,
                                    feature_names=self.feature_names,
                                    interaction_index=interaction_index,
                                    ax=ax, show=False)
                ax.set_title(f'Dependence Plot: {self.feature_names[feat_idx]}', 
                           fontsize=12, pad=15)
                ax.grid(True, alpha=0.3)
            else:
                ax.axis('off')
        
        plt.suptitle('SHAP Dependence Plots', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def generate_comprehensive_report(self, X: np.ndarray, y: np.ndarray = None,
                                    output_dir: str = '../reports/shap/') -> Dict[str, Any]:
        """
        Generate comprehensive SHAP analysis report
        
        Args:
            X: Data to analyze
            y: True labels (optional)
            output_dir: Output directory
            
        Returns:
            Dictionary with SHAP analysis results
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        print("\n" + "="*60)
        print("GENERATING COMPREHENSIVE SHAP ANALYSIS REPORT")
        print("="*60)
        
        # Create explainer if not exists
        if self.explainer is None:
            self.create_explainer(X[:100], explainer_type='kernel')
        
        # Calculate SHAP values
        self.calculate_shap_values(X, n_samples=min(200, X.shape[0]))
        
        # Generate all plots
        print("\nGenerating SHAP visualizations...")
        
        # 1. Summary plot
        fig_summary = self.plot_summary(X, plot_type='dot', 
                                       save_path=f'{output_dir}/shap_summary.png')
        
        # 2. Feature importance
        fig_importance, importance_df = self.plot_feature_importance(
            save_path=f'{output_dir}/shap_importance.png'
        )
        
        # 3. Force plot for first sample
        fig_force = self.plot_force_plot(X, sample_idx=0,
                                        save_path=f'{output_dir}/shap_force_plot.png')
        
        # 4. Decision plot for first 5 samples
        fig_decision = self.plot_decision_plot(X, sample_indices=list(range(5)),
                                              save_path=f'{output_dir}/shap_decision_plot.png')
        
        # 5. Dependence plots
        fig_dependence = self.plot_dependence_plots(X,
                                                  save_path=f'{output_dir}/shap_dependence_plots.png')
        
        # Compile results
        results = {
            'feature_importance': importance_df.to_dict('records'),
            'top_features': importance_df.head(10)['Feature'].tolist(),
            'expected_value': float(self.explainer.expected_value[1] if hasattr(self.explainer.expected_value, '__len__') else self.explainer.expected_value),
            'shap_values_shape': self.shap_values[0].shape if isinstance(self.shap_values, list) else self.shap_values.shape,
            'analysis_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        # Save results
        with open(f'{output_dir}/shap_results.json', 'w') as f:
            json.dump(results, f, indent=4)
        
        importance_df.to_csv(f'{output_dir}/feature_importance.csv', index=False)
        
        print("\nSHAP Analysis Report Generated:")
        print(f"  - Feature importance saved to: {output_dir}/feature_importance.csv")
        print(f"  - Visualizations saved to: {output_dir}/")
        print(f"  - Top 5 important features: {', '.join(results['top_features'][:5])}")
        
        return results


def compare_shap_analyses(models_dict: Dict[str, Any], 
                         X: np.ndarray,
                         feature_names: List[str],
                         class_names: List[str] = None) -> pd.DataFrame:
    """
    Compare SHAP analyses across multiple models
    
    Args:
        models_dict: Dictionary of model names and models
        X: Data to analyze
        feature_names: List of feature names
        class_names: List of class names
        
    Returns:
        DataFrame with comparison results
    """
    comparison_results = []
    
    for model_name, model in models_dict.items():
        print(f"\nAnalyzing {model_name}...")
        
        try:
            # Create SHAP analyzer
            analyzer = SHAPAnalyzer(model, feature_names, class_names)
            
            # Create explainer and calculate SHAP values
            analyzer.create_explainer(X[:100], explainer_type='kernel')
            analyzer.calculate_shap_values(X, n_samples=min(100, X.shape[0]))
            
            # Get feature importance
            _, importance_df = analyzer.plot_feature_importance(max_features=10)
            
            # Extract top features
            top_features = importance_df.head(5)['Feature'].tolist()
            
            # Calculate importance statistics
            importance_stats = {
                'model': model_name,
                'top_feature': top_features[0] if top_features else '',
                'top_5_features': ', '.join(top_features),
                'mean_importance': importance_df['Mean|SHAP|'].mean(),
                'std_importance': importance_df['Mean|SHAP|'].std(),
                'max_importance': importance_df['Mean|SHAP|'].max(),
                'importance_gini': gini_coefficient(importance_df['Mean|SHAP|'].values)
            }
            
            comparison_results.append(importance_stats)
            
        except Exception as e:
            print(f"Error analyzing {model_name}: {str(e)}")
            continue
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(comparison_results)
    
    # Sort by mean importance
    comparison_df = comparison_df.sort_values('mean_importance', ascending=False)
    
    return comparison_df


def gini_coefficient(x: np.ndarray) -> float:
    """
    Calculate Gini coefficient for inequality measurement
    
    Args:
        x: Array of values
        
    Returns:
        Gini coefficient
    """
    # Sort values
    x = np.sort(x)
    n = len(x)
    
    # Calculate cumulative sums
    cumx = np.cumsum(x)
    
    # Calculate Gini coefficient
    gini = (n + 1 - 2 * np.sum(cumx) / cumx[-1]) / n
    
    return gini