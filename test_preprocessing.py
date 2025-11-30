"""
Quick test script to verify the data preprocessing module.
Tests loading a small sample of the WSN-DS dataset.
"""

from data_preprocessing import WSNDataPreprocessor
import sys

def test_preprocessing():
    print("="*60)
    print("Testing Data Preprocessing Module")
    print("="*60)
    
    try:
        # Initialize preprocessor
        print("\n1. Initializing preprocessor...")
        preprocessor = WSNDataPreprocessor(dataset_path='DATASET/WSN-DS.csv')
        print("   [OK] Preprocessor initialized")
        
        # Load small sample
        print("\n2. Loading 1% sample of dataset...")
        df = preprocessor.load_data(sample_frac=0.01, attack_types=['Normal'])
        print(f"   [OK] Loaded {len(df)} records")
        
        # Extract states and actions
        print("\n3. Extracting states and actions...")
        states, actions = preprocessor.extract_states_and_actions(df)
        print(f"   [OK] Extracted {len(states)} state-action pairs")
        
        print(f"\n   State shape: {states.shape}")
        print(f"   Action shape: {actions.shape}")
        print(f"   Action distribution:")
        import numpy as np
        for i, action_name in enumerate(['Increase', 'Decrease', 'Keep']):
            count = np.sum(actions == i)
            pct = 100 * count / len(actions)
            print(f"     - {action_name}: {count} ({pct:.1f}%)")
        
        # Normalize
        print("\n4. Normalizing states...")
        states_norm = preprocessor.normalize_states(states, fit=True)
        print(f"   [OK] Normalized to mean~0, std~1")
        print(f"   Feature means: {states_norm.mean(axis=0).round(3)}")
        print(f"   Feature stds: {states_norm.std(axis=0).round(3)}")
        
        print("\n" + "="*60)
        print("[OK] All tests passed!")
        print("="*60)
        print("\nYou can now run the full training pipeline:")
        print("  python train_twophase.py --phase both --sample_frac 0.1")
        print("="*60)
        
        return True
        
    except FileNotFoundError as e:
        print(f"\n[ERROR] Dataset file not found!")
        print(f"  Make sure WSN-DS.csv is in: DATASET/WSN-DS.csv")
        print(f"  Error: {e}")
        return False
        
    except Exception as e:
        print(f"\n[ERROR] {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    success = test_preprocessing()
    sys.exit(0 if success else 1)
