import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.model_selection import train_test_split

class DataPreprocessor:
    def __init__(self, scaler_type='standard'):
        """
        Initialize DataPreprocessor
        
        Parameters:
        -----------
        scaler_type : str
            Type of scaler ('standard', 'minmax', 'robust')
        """
        self.scaler_type = scaler_type
        self.scaler = None
        
    def detect_outliers_iqr(self, data, column):
        """Detect outliers using IQR method"""
        Q1 = data[column].quantile(0.25)
        Q3 = data[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = data[(data[column] < lower_bound) | (data[column] > upper_bound)]
        return outliers, lower_bound, upper_bound
    
    def analyze_missing_values(self, df):
        """Analyze missing values in dataframe"""
        missing_values = df.isnull().sum()
        missing_percentage = (missing_values / len(df)) * 100
        
        missing_df = pd.DataFrame({
            'Missing Values': missing_values,
            'Percentage (%)': missing_percentage
        })
        
        return missing_df[missing_df['Missing Values'] > 0]
    
    def scale_data(self, X_train, X_val=None, X_test=None):
        """Scale data using specified scaler"""
        if self.scaler_type == 'standard':
            self.scaler = StandardScaler()
        elif self.scaler_type == 'minmax':
            self.scaler = MinMaxScaler()
        elif self.scaler_type == 'robust':
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"Scaler type '{self.scaler_type}' not supported")
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        results = {'X_train_scaled': X_train_scaled}
        
        if X_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            results['X_val_scaled'] = X_val_scaled
            
        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
            results['X_test_scaled'] = X_test_scaled
            
        return results
    
    def split_data(self, X, y, test_size=0.2, val_size=0.1, random_state=42):
        """Split data into train, validation, and test sets"""
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Calculate validation size relative to train+val
        val_relative_size = val_size / (1 - test_size)
        
        # Second split: train vs validation
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_relative_size, 
            random_state=random_state, stratify=y_temp
        )
        
        return X_train, X_val, X_test, y_train, y_val, y_test