"""
Main script for MLP Classification Project with XAI Analysis
"""

import sys
import os
import argparse
from pathlib import Path
from typing import Any, Dict, List

# Add src directory to Python path
sys.path.append(str(Path(__file__).parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json
import joblib

# Import project modules
from data_loader import DataLoader
from preprocessing import DataPreprocessor
from model_training import MLPModelTrainer, OptunaOptimizer, create_model_pipeline
from evaluation import ModelEvaluator, evaluate_multiple_models
from xai_analysis import SHAPAnalyzer, compare_shap_analyses


class MLPProjectPipeline:
    """Complete MLP project pipeline"""
    
    def __init__(self, dataset_name: str = 'breast_cancer', 
                 output_dir: str = '../results/'):
        """
        Initialize MLP project pipeline
        
        Args:
            dataset_name: Name of dataset ('breast_cancer' or 'wine')
            output_dir: Base output directory
        """
        self.dataset_name = dataset_name
        self.output_dir = Path(output_dir)
        
        # Create output directories
        self.create_directories()
        
        # Initialize components
        self.data_loader = None
        self.preprocessor = None
        self.trainer = None
        self.evaluator = None
        self.shap_analyzer = None
        
        # Data storage
        self.data = {}
        self.models = {}
        self.results = {}
        
        print(f"\n{'='*80}")
        print(f"MLP CLASSIFICATION PROJECT PIPELINE INITIALIZED")
        print(f"Dataset: {dataset_name}")
        print(f"Output Directory: {output_dir}")
        print(f"{'='*80}")
    
    def create_directories(self):
        """Create necessary output directories"""
        directories = [
            self.output_dir,
            self.output_dir / 'data',
            self.output_dir / 'models',
            self.output_dir / 'standard_models',
            self.output_dir / 'optuna',
            self.output_dir / 'evaluation',
            self.output_dir / 'shap',
            self.output_dir / 'reports',
            self.output_dir / 'figures'
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
        
        print("Created output directories")
    
    def load_and_preprocess_data(self):
        """Step 1: Load and preprocess data"""
        print("\n" + "="*80)
        print("STEP 1: LOADING AND PREPROCESSING DATA")
        print("="*80)
        
        # Load data
        self.data_loader = DataLoader(self.dataset_name)
        X, y = self.data_loader.load_dataset()
        df = self.data_loader.create_dataframe()
        
        # Get dataset info
        dataset_info = self.data_loader.get_dataset_info()
        self.results['dataset_info'] = dataset_info
        
        print(f"\nDataset Information:")
        print(f"  Name: {dataset_info['name']}")
        print(f"  Samples: {dataset_info['samples']}")
        print(f"  Features: {dataset_info['features']}")
        print(f"  Classes: {dataset_info['classes']}")
        print(f"  Class Names: {', '.join(dataset_info['class_names'])}")
        
        # Preprocess data
        self.preprocessor = DataPreprocessor(scaler_type='standard')
        
        # Check for missing values
        missing_df = self.preprocessor.analyze_missing_values(df)
        if not missing_df.empty:
            print(f"\nMissing values found: {len(missing_df)} columns")
            print(missing_df)
        else:
            print("\nNo missing values found")
        
        # Split data
        X_train, X_val, X_test, y_train, y_val, y_test = self.preprocessor.split_data(
            X, y, test_size=0.2, val_size=0.1
        )
        
        # Scale data
        scaled_data = self.preprocessor.scale_data(X_train, X_val, X_test)
        
        # Store data
        self.data = {
            'raw': {'X': X, 'y': y, 'df': df},
            'train': {'X': X_train, 'y': y_train},
            'val': {'X': X_val, 'y': y_val},
            'test': {'X': X_test, 'y': y_test},
            'scaled': scaled_data,
            'feature_names': self.data_loader.feature_names,
            'target_names': self.data_loader.target_names.tolist()
        }
        
        print(f"\nData partitioning completed:")
        print(f"  Training set: {X_train.shape} ({X_train.shape[0]/len(X)*100:.1f}%)")
        print(f"  Validation set: {X_val.shape} ({X_val.shape[0]/len(X)*100:.1f}%)")
        print(f"  Test set: {X_test.shape} ({X_test.shape[0]/len(X)*100:.1f}%)")
        
        # Save data
        self.save_data()
        
        return self.data
    
    def save_data(self):
        """Save processed data to disk"""
        data_dir = self.output_dir / 'data'
        
        # Save raw data
        self.data['raw']['df'].to_csv(data_dir / 'raw_data.csv', index=False)
        
        # Save split data
        np.save(data_dir / 'X_train.npy', self.data['train']['X'])
        np.save(data_dir / 'y_train.npy', self.data['train']['y'])
        np.save(data_dir / 'X_val.npy', self.data['val']['X'])
        np.save(data_dir / 'y_val.npy', self.data['val']['y'])
        np.save(data_dir / 'X_test.npy', self.data['test']['X'])
        np.save(data_dir / 'y_test.npy', self.data['test']['y'])
        
        # Save scaled data
        for key, value in self.data['scaled'].items():
            np.save(data_dir / f'{key}.npy', value)
        
        # Save metadata
        metadata = {
            'dataset_name': self.dataset_name,
            'feature_names': self.data['feature_names'],
            'target_names': self.data['target_names'],
            'data_shapes': {
                'X_train': self.data['train']['X'].shape,
                'X_val': self.data['val']['X'].shape,
                'X_test': self.data['test']['X'].shape
            },
            'preprocessing': {
                'scaler_type': 'standard',
                'split_ratios': {'train': 0.7, 'val': 0.1, 'test': 0.2}
            }
        }
        
        with open(data_dir / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=4)
        
        print(f"\nData saved to: {data_dir}")
    
    def train_models(self, use_optuna: bool = True, n_trials: int = 150):
        """Step 2: Train MLP models"""
        print("\n" + "="*80)
        print("STEP 2: TRAINING MLP MODELS")
        print("="*80)
        
        # Get training data
        X_train = self.data['scaled']['X_train_scaled']
        y_train = self.data['train']['y']
        X_val = self.data['scaled']['X_val_scaled']
        y_val = self.data['val']['y']
        
        # Create model pipeline
        training_results = create_model_pipeline(
            X_train, y_train, X_val, y_val,
            use_optuna=use_optuna,
            n_trials=n_trials
        )
        
        # Store results
        self.models = training_results.get('standard_models', {})
        self.results['training_results'] = training_results
        
        # Add optuna model if available
        if 'optuna_best_model' in training_results:
            self.models['Optuna Optimized'] = training_results['optuna_best_model']
        
        print(f"\nTraining completed. Models trained: {len(self.models)}")
        
        return self.models
    
    def evaluate_models(self):
        """Step 3: Evaluate all models"""
        print("\n" + "="*80)
        print("STEP 3: MODEL EVALUATION")
        print("="*80)
        
        # Get evaluation data
        X_val = self.data['scaled']['X_val_scaled']
        y_val = self.data['val']['y']
        X_test = self.data['scaled']['X_test_scaled']
        y_test = self.data['test']['y']
        
        # Evaluate all models
        evaluation_df = evaluate_multiple_models(
            self.models, X_val, y_val, X_test, y_test
        )
        
        # Find best model
        best_model_name = evaluation_df.loc[evaluation_df['Val_Accuracy'].idxmax(), 'Model']
        best_model = self.models[best_model_name]
        
        # Store evaluation results
        self.results['evaluation_results'] = {
            'comparison_table': evaluation_df.to_dict('records'),
            'best_model': best_model_name,
            'best_model_object': best_model
        }
        
        # Save evaluation results
        evaluation_df.to_csv(self.output_dir / 'evaluation' / 'model_comparison.csv', index=False)
        
        print("\nModel Evaluation Results:")
        print(evaluation_df.to_string(index=False))
        
        print(f"\nBest Model: {best_model_name}")
        print(f"Validation Accuracy: {evaluation_df.loc[evaluation_df['Val_Accuracy'].idxmax(), 'Val_Accuracy']:.4f}")
        
        # Generate detailed evaluation report for best model
        self.evaluate_best_model(best_model_name, best_model)
        
        return evaluation_df
    
    def evaluate_best_model(self, model_name: str, model):
        """Generate detailed evaluation report for best model"""
        print(f"\n{'='*60}")
        print(f"DETAILED EVALUATION: {model_name}")
        print(f"{'='*60}")
        
        # Get test data
        X_test = self.data['scaled']['X_test_scaled']
        y_test = self.data['test']['y']
        
        # Create evaluator
        evaluator = ModelEvaluator(model_name)
        
        # Generate comprehensive report
        report = evaluator.generate_comprehensive_report(
            y_test,
            model.predict(X_test),
            model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None,
            class_names=self.data['target_names'],
            output_dir=str(self.output_dir / 'evaluation' / model_name.lower().replace(' ', '_'))
        )
        
        # Store report
        self.results['best_model_evaluation'] = report
        
        return report
    
    def perform_shap_analysis(self):
        """Step 4: Perform SHAP analysis"""
        print("\n" + "="*80)
        print("STEP 4: SHAP EXPLAINABILITY ANALYSIS")
        print("="*80)
        
        # Get data
        X_train = self.data['scaled']['X_train_scaled']
        X_val = self.data['scaled']['X_val_scaled']
        feature_names = self.data['feature_names']
        target_names = self.data['target_names']
        
        # Get best model
        best_model_name = self.results['evaluation_results']['best_model']
        best_model = self.results['evaluation_results']['best_model_object']
        
        print(f"\nPerforming SHAP analysis for: {best_model_name}")
        
        # Create SHAP analyzer for best model
        self.shap_analyzer = SHAPAnalyzer(best_model, feature_names, target_names)
        
        # Generate comprehensive SHAP report
        shap_results = self.shap_analyzer.generate_comprehensive_report(
            X_val,
            output_dir=str(self.output_dir / 'shap' / 'best_model')
        )
        
        # Store results
        self.results['shap_analysis'] = {
            'best_model': shap_results,
            'model_name': best_model_name
        }
        
        # Compare SHAP analyses across all models if multiple models exist
        if len(self.models) > 1:
            print(f"\n{'='*60}")
            print("COMPARING SHAP ANALYSES ACROSS ALL MODELS")
            print(f"{'='*60}")
            
            comparison_df = compare_shap_analyses(
                self.models, X_val, feature_names, target_names
            )
            
            # Save comparison
            comparison_df.to_csv(self.output_dir / 'shap' / 'model_comparison.csv', index=False)
            
            self.results['shap_comparison'] = comparison_df.to_dict('records')
            
            print("\nSHAP Comparison Results:")
            print(comparison_df.to_string(index=False))
        
        return self.results['shap_analysis']
    
    def generate_final_report(self):
        """Generate final project report"""
        print("\n" + "="*80)
        print("GENERATING FINAL PROJECT REPORT")
        print("="*80)
        
        report_data = {
            'project_info': {
                'project_name': 'MLP Classification with XAI Analysis',
                'dataset': self.dataset_name,
                'completion_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'python_version': sys.version
            },
            'dataset_info': self.results.get('dataset_info', {}),
            'model_performance': self.results.get('evaluation_results', {}),
            'shap_analysis': self.results.get('shap_analysis', {}),
            'key_findings': self.extract_key_findings(),
            'recommendations': self.generate_recommendations()
        }
        
        # Save report
        report_path = self.output_dir / 'reports' / 'final_report.json'
        with open(report_path, 'w') as f:
            json.dump(report_data, f, indent=4)
        
        # Generate summary text
        summary = self.generate_text_summary(report_data)
        summary_path = self.output_dir / 'reports' / 'project_summary.txt'
        with open(summary_path, 'w') as f:
            f.write(summary)
        
        print(f"\nFinal report generated:")
        print(f"  - JSON Report: {report_path}")
        print(f"  - Text Summary: {summary_path}")
        
        # Print summary
        print("\n" + "="*80)
        print("PROJECT SUMMARY")
        print("="*80)
        print(summary)
        
        return report_data
    
    def extract_key_findings(self) -> Dict[str, Any]:
        """Extract key findings from results"""
        key_findings = {}
        
        if 'evaluation_results' in self.results:
            eval_results = self.results['evaluation_results']
            best_model = eval_results.get('best_model', 'Unknown')
            
            # Extract metrics
            comparison_table = eval_results.get('comparison_table', [])
            if comparison_table:
                best_model_metrics = next(
                    (item for item in comparison_table if item['Model'] == best_model),
                    {}
                )
                
                key_findings.update({
                    'best_model': best_model,
                    'test_accuracy': best_model_metrics.get('Test_Accuracy', 0),
                    'test_f1_score': best_model_metrics.get('Test_F1', 0),
                    'test_roc_auc': best_model_metrics.get('Test_ROC_AUC', 0)
                })
        
        if 'shap_analysis' in self.results:
            shap_results = self.results['shap_analysis']
            if 'best_model' in shap_results:
                top_features = shap_results['best_model'].get('top_features', [])
                key_findings['top_important_features'] = top_features[:5]
        
        return key_findings
    
    def generate_recommendations(self) -> List[str]:
        """Generate recommendations based on analysis"""
        recommendations = []
        
        # Based on model performance
        if 'evaluation_results' in self.results:
            eval_results = self.results['evaluation_results']
            best_model = eval_results.get('best_model', '')
            
            recommendations.extend([
                f"Use {best_model} for deployment due to best validation performance",
                "Consider ensemble methods to improve robustness",
                "Monitor model performance on new data regularly"
            ])
        
        # Based on SHAP analysis
        if 'shap_analysis' in self.results:
            recommendations.extend([
                "Focus data collection on top important features identified by SHAP",
                "Consider feature engineering based on SHAP interaction effects",
                "Use SHAP values for model debugging and improvement"
            ])
        
        # General recommendations
        recommendations.extend([
            "Implement continuous monitoring for model drift",
            "Consider using AutoML for further hyperparameter optimization",
            "Document all preprocessing steps for reproducibility"
        ])
        
        return recommendations
    
    def generate_text_summary(self, report_data: Dict[str, Any]) -> str:
        """Generate text summary of the project"""
        summary = []
        
        # Project header
        summary.append("="*80)
        summary.append("MLP CLASSIFICATION PROJECT - FINAL REPORT")
        summary.append("="*80)
        summary.append(f"Date: {report_data['project_info']['completion_date']}")
        summary.append(f"Dataset: {report_data['project_info']['dataset']}")
        summary.append("")
        
        # Dataset information
        if 'dataset_info' in report_data:
            ds_info = report_data['dataset_info']
            summary.append("DATASET INFORMATION:")
            summary.append(f"  Samples: {ds_info.get('samples', 'N/A')}")
            summary.append(f"  Features: {ds_info.get('features', 'N/A')}")
            summary.append(f"  Classes: {ds_info.get('classes', 'N/A')}")
            summary.append("")
        
        # Model performance
        if 'model_performance' in report_data:
            perf = report_data['model_performance']
            summary.append("MODEL PERFORMANCE:")
            summary.append(f"  Best Model: {perf.get('best_model', 'N/A')}")
            
            # Find best model metrics
            if 'comparison_table' in perf:
                for model in perf['comparison_table']:
                    if model['Model'] == perf.get('best_model'):
                        summary.append(f"  Test Accuracy: {model.get('Test_Accuracy', 0):.4f}")
                        summary.append(f"  Test F1-Score: {model.get('Test_F1', 0):.4f}")
                        summary.append(f"  Test ROC-AUC: {model.get('Test_ROC_AUC', 0):.4f}")
                        break
            summary.append("")
        
        # Key findings
        if 'key_findings' in report_data:
            findings = report_data['key_findings']
            summary.append("KEY FINDINGS:")
            for key, value in findings.items():
                if isinstance(value, list):
                    summary.append(f"  {key}: {', '.join(value)}")
                else:
                    summary.append(f"  {key}: {value}")
            summary.append("")
        
        # Recommendations
        if 'recommendations' in report_data:
            summary.append("RECOMMENDATIONS:")
            for i, rec in enumerate(report_data['recommendations'], 1):
                summary.append(f"  {i}. {rec}")
            summary.append("")
        
        summary.append("="*80)
        summary.append("PROJECT COMPLETED SUCCESSFULLY")
        summary.append("="*80)
        
        return '\n'.join(summary)
    
    def save_project(self):
        """Save entire project state"""
        print("\nSaving project state...")
        
        # Save models
        models_dir = self.output_dir / 'models'
        for name, model in self.models.items():
            filename = name.lower().replace(' ', '_').replace('-', '_') + '.pkl'
            joblib.dump(model, models_dir / filename)
        
        # Save results
        results_path = self.output_dir / 'results' / 'project_results.json'
        with open(results_path, 'w') as f:
            json.dump(self.results, f, indent=4, default=str)
        
        # Save pipeline state
        state = {
            'dataset_name': self.dataset_name,
            'data_shapes': {
                'train': self.data['train']['X'].shape if 'train' in self.data else None,
                'val': self.data['val']['X'].shape if 'val' in self.data else None,
                'test': self.data['test']['X'].shape if 'test' in self.data else None
            },
            'models_trained': list(self.models.keys()),
            'completion_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        state_path = self.output_dir / 'project_state.json'
        with open(state_path, 'w') as f:
            json.dump(state, f, indent=4)
        
        print(f"Project saved to: {self.output_dir}")
    
    def run_full_pipeline(self, use_optuna: bool = True, n_trials: int = 150):
        """Run complete project pipeline"""
        try:
            # Step 1: Data loading and preprocessing
            self.load_and_preprocess_data()
            
            # Step 2: Model training
            self.train_models(use_optuna=use_optuna, n_trials=n_trials)
            
            # Step 3: Model evaluation
            self.evaluate_models()
            
            # Step 4: SHAP analysis
            self.perform_shap_analysis()
            
            # Step 5: Generate final report
            self.generate_final_report()
            
            # Step 6: Save project
            self.save_project()
            
            print("\n" + "="*80)
            print("PROJECT PIPELINE COMPLETED SUCCESSFULLY!")
            print("="*80)
            
            return True
            
        except Exception as e:
            print(f"\nError in pipeline: {str(e)}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='MLP Classification Project with XAI Analysis'
    )
    
    parser.add_argument('--dataset', type=str, default='breast_cancer',
                       choices=['breast_cancer', 'wine'],
                       help='Dataset to use (default: breast_cancer)')
    
    parser.add_argument('--output_dir', type=str, default='../results',
                       help='Output directory (default: ../results)')
    
    parser.add_argument('--no_optuna', action='store_true',
                       help='Skip Optuna hyperparameter optimization')
    
    parser.add_argument('--optuna_trials', type=int, default=150,
                       help='Number of Optuna trials (default: 150)')
    
    parser.add_argument('--run_notebook', action='store_true',
                       help='Run Jupyter notebook instead of pipeline')
    
    args = parser.parse_args()
    
    if args.run_notebook:
        # Launch Jupyter notebook
        print("Launching Jupyter notebook...")
        os.system("jupyter notebook notebooks/main_analysis.ipynb")
    else:
        # Run pipeline
        pipeline = MLPProjectPipeline(
            dataset_name=args.dataset,
            output_dir=args.output_dir
        )
        
        success = pipeline.run_full_pipeline(
            use_optuna=not args.no_optuna,
            n_trials=args.optuna_trials
        )
        
        if success:
            print("\nProject completed successfully!")
            print(f"Results saved to: {args.output_dir}")
            sys.exit(0)
        else:
            print("\nProject failed!")
            sys.exit(1)


if __name__ == "__main__":
    main()