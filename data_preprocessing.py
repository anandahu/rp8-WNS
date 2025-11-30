"""
Data Preprocessing Module for WSN-DS Dataset
Loads, cleans, and prepares the WSN-DS.csv dataset for supervised pre-training.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
import os


class WSNDataPreprocessor:
    """
    Preprocessor for WSN-DS.csv dataset.
    Extracts relevant features and prepares data for supervised learning.
    """
    
    def __init__(self, dataset_path='DATASET/WSN-DS.csv'):
        self.dataset_path = dataset_path
        self.scaler = StandardScaler()
        self.feature_stats = {}
        
        # Feature selection mapping
        self.selected_features = [
            'Expaned Energy',    # Power consumption (PRIMARY)
            ' Dist_To_CH',        # Distance to Cluster Head (affects delay)
            ' dist_CH_To_BS',     # Distance to Base Station (affects power)
            ' DATA_R',            # Data received (interference indicator)
            'Rank',              # Network position
            ' Is_CH',             # Cluster head status
            ' Time'               # Temporal information
        ]
        
        self.label_column = 'Attack type'
        
    def load_data(self, sample_frac=1.0, attack_types=['Normal']):
        """
        Load and filter the WSN-DS dataset.
        
        Args:
            sample_frac: Fraction of data to use (for memory management)
            attack_types: List of attack types to include (default: ['Normal'])
        
        Returns:
            DataFrame with loaded data
        """
        print(f"Loading dataset from {self.dataset_path}...")
        
        # Read CSV with selective columns to save memory
        use_cols = self.selected_features + [self.label_column, ' id']
        df = pd.read_csv(self.dataset_path, usecols=use_cols)
        
        print(f"Initial dataset size: {len(df)} records")
        
        # Filter by attack type
        df = df[df[self.label_column].isin(attack_types)]
        print(f"After filtering for {attack_types}: {len(df)} records")
        
        # Sample if needed
        if sample_frac < 1.0:
            df = df.sample(frac=sample_frac, random_state=42)
            print(f"After sampling {sample_frac*100}%: {len(df)} records")
        
        # Handle missing values
        print(f"\nMissing values before cleaning:")
        print(df[self.selected_features].isnull().sum())
        
        df = df.dropna(subset=self.selected_features)
        print(f"After removing NaNs: {len(df)} records")
        
        return df
    
    def extract_states_and_actions(self, df):
        """
        Extract state features and derive action labels from the dataset.
        
        The dataset doesn't have explicit actions, so we derive them from
        power changes between consecutive time steps for the same node.
        
        Args:
            df: DataFrame with WSN data
        
        Returns:
            states: numpy array of shape (N, 4) - [Power, Delay, Interference, SINR]
            actions: numpy array of shape (N,) - {0: Inc, 1: Dec, 2: Keep}
        """
        print("\nExtracting states and deriving actions...")
        
        # Sort by node ID and time
        df = df.sort_values([' id', ' Time'])
        
        # Extract 4-dimensional state as per your model
        # State: [Power, Delay, Interference, SINR_min]
        
        states = []
        actions = []
        valid_indices = []
        
        for idx in range(len(df)):
            row = df.iloc[idx]
            
            # State components
            power = row['Expaned Energy']
            delay = row[' Dist_To_CH']  # Distance correlates with delay
            interference = row[' DATA_R']  # Message reception as interference proxy
            
            # Derive SINR from distances and power
            # SINR ≈ signal_strength / (interference + noise)
            # Higher power and shorter distance = better SINR
            if row[' dist_CH_To_BS'] > 0:
                sinr = power / (row[' dist_CH_To_BS'] + 1e-6)
            else:
                sinr = power
            
            state = [power, delay, interference, sinr]
            states.append(state)
            
            # Derive action from power change
            # Look at next record for same node
            if idx < len(df) - 1:
                next_row = df.iloc[idx + 1]
                if next_row[' id'] == row[' id']:
                    power_change = next_row['Expaned Energy'] - row['Expaned Energy']
                    
                    # Threshold for considering power change (tune this)
                    threshold = 0.01
                    
                    if power_change > threshold:
                        action = 0  # Increase
                    elif power_change < -threshold:
                        action = 1  # Decrease
                    else:
                        action = 2  # Keep
                    
                    actions.append(action)
                    valid_indices.append(idx)
        
        # Filter states to only include those with valid actions
        states = np.array([states[i] for i in valid_indices])
        actions = np.array(actions)
        
        print(f"Extracted {len(states)} state-action pairs")
        print(f"Action distribution: Inc={np.sum(actions==0)}, Dec={np.sum(actions==1)}, Keep={np.sum(actions==2)}")
        
        return states, actions
    
    def normalize_states(self, states, fit=True):
        """
        Normalize state features to [0, 1] or standardize.
        
        Args:
            states: numpy array of states
            fit: Whether to fit the scaler (True for training data)
        
        Returns:
            Normalized states
        """
        if fit:
            normalized = self.scaler.fit_transform(states)
            # Store statistics
            self.feature_stats['mean'] = self.scaler.mean_
            self.feature_stats['std'] = self.scaler.scale_
        else:
            normalized = self.scaler.transform(states)
        
        return normalized
    
    def prepare_training_data(self, test_size=0.2, val_size=0.1, sample_frac=1.0):
        """
        Complete preprocessing pipeline.
        
        Args:
            test_size: Fraction for test set
            val_size: Fraction of remaining data for validation
            sample_frac: Fraction of total data to use
        
        Returns:
            Dictionary with train/val/test splits
        """
        # Load data
        df = self.load_data(sample_frac=sample_frac)
        
        # Extract states and actions
        states, actions = self.extract_states_and_actions(df)
        
        # First split: separate test set
        states_temp, states_test, actions_temp, actions_test = train_test_split(
            states, actions, test_size=test_size, random_state=42, stratify=actions
        )
        
        # Second split: separate validation from training
        val_size_adjusted = val_size / (1 - test_size)
        states_train, states_val, actions_train, actions_val = train_test_split(
            states_temp, actions_temp, test_size=val_size_adjusted, 
            random_state=42, stratify=actions_temp
        )
        
        # Normalize states (fit only on training data)
        states_train_norm = self.normalize_states(states_train, fit=True)
        states_val_norm = self.normalize_states(states_val, fit=False)
        states_test_norm = self.normalize_states(states_test, fit=False)
        
        # Prepare data dictionary
        data = {
            'train': {
                'states': states_train_norm,
                'actions': actions_train,
                'states_raw': states_train
            },
            'val': {
                'states': states_val_norm,
                'actions': actions_val,
                'states_raw': states_val
            },
            'test': {
                'states': states_test_norm,
                'actions': actions_test,
                'states_raw': states_test
            },
            'scaler': self.scaler,
            'feature_stats': self.feature_stats
        }
        
        print("\n" + "="*60)
        print("DATA PREPARATION SUMMARY")
        print("="*60)
        print(f"Training samples:   {len(states_train_norm)}")
        print(f"Validation samples: {len(states_val_norm)}")
        print(f"Test samples:       {len(states_test_norm)}")
        print(f"\nState shape: {states_train_norm.shape}")
        print(f"Action shape: {actions_train.shape}")
        print("\nFeature statistics (after normalization):")
        print(f"  Mean: {self.feature_stats['mean']}")
        print(f"  Std:  {self.feature_stats['std']}")
        print("="*60)
        
        return data
    
    def save_processed_data(self, data, output_dir='processed_data'):
        """Save preprocessed data for later use."""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save each split
        for split in ['train', 'val', 'test']:
            filepath = os.path.join(output_dir, f'{split}_data.npz')
            np.savez(filepath, 
                     states=data[split]['states'],
                     actions=data[split]['actions'],
                     states_raw=data[split]['states_raw'])
            print(f"Saved {split} data to {filepath}")
        
        # Save scaler
        scaler_path = os.path.join(output_dir, 'scaler.pkl')
        with open(scaler_path, 'wb') as f:
            pickle.dump(data['scaler'], f)
        print(f"Saved scaler to {scaler_path}")
        
        # Save stats
        stats_path = os.path.join(output_dir, 'feature_stats.pkl')
        with open(stats_path, 'wb') as f:
            pickle.dump(data['feature_stats'], f)
        print(f"Saved feature stats to {stats_path}")


def main():
    """Test the preprocessing pipeline."""
    preprocessor = WSNDataPreprocessor()
    
    # Process data (use 10% sample for testing)
    data = preprocessor.prepare_training_data(sample_frac=0.1)
    
    # Save processed data
    preprocessor.save_processed_data(data)
    
    print("\nPreprocessing complete!")


if __name__ == '__main__':
    main()
