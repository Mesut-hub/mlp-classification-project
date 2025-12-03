import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer, load_wine

class DataLoader:
    def __init__(self, dataset_name='breast_cancer'):
        """
        Initialize DataLoader
        
        Parameters:
        -----------
        dataset_name : str
            Name of dataset ('breast_cancer' or 'wine')
        """
        self.dataset_name = dataset_name
        self.dataset = None
        self.X = None
        self.y = None
        self.feature_names = None
        self.target_names = None
        
    def load_dataset(self):
        """Load dataset from scikit-learn"""
        if self.dataset_name == 'breast_cancer':
            self.dataset = load_breast_cancer()
        elif self.dataset_name == 'wine':
            self.dataset = load_wine()
        else:
            raise ValueError(f"Dataset '{self.dataset_name}' not supported")
            
        self.X = self.dataset.data
        self.y = self.dataset.target
        self.feature_names = self.dataset.feature_names
        self.target_names = self.dataset.target_names
        
        return self.X, self.y
    
    def create_dataframe(self):
        """Create pandas DataFrame from dataset"""
        if self.X is None:
            self.load_dataset()
            
        df = pd.DataFrame(self.X, columns=self.feature_names)
        df['target'] = self.y
        
        return df
    
    def get_dataset_info(self):
        """Get dataset information"""
        if self.dataset is None:
            self.load_dataset()
            
        info = {
            'name': self.dataset_name,
            'samples': self.X.shape[0],
            'features': self.X.shape[1],
            'classes': len(np.unique(self.y)),
            'class_names': self.target_names.tolist(),
            'feature_names': self.feature_names.tolist(),
            'description': self.dataset.DESCR[:500] if hasattr(self.dataset, 'DESCR') else ''
        }
        
        return info