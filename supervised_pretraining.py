"""
Supervised Pre-training Module
Trains a behavioral cloning model on WSN-DS dataset to initialize RL agents.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json


class WSNDataset(Dataset):
    """PyTorch Dataset for WSN state-action pairs."""
    
    def __init__(self, states, actions):
        self.states = torch.FloatTensor(states)
        self.actions = torch.LongTensor(actions)
    
    def __len__(self):
        return len(self.states)
    
    def __getitem__(self, idx):
        return self.states[idx], self.actions[idx]


class SupervisedPolicyNetwork(nn.Module):
    """
    Supervised policy network for behavioral cloning.
    Architecture matches the Actor network from your MARL agents.
    """
    
    def __init__(self, state_dim=4, hidden_dim=128, action_dim=3):
        super(SupervisedPolicyNetwork, self).__init__()
        
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, state):
        x = torch.relu(self.fc1(state))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout(x)
        logits = self.fc3(x)
        return logits


class SupervisedPreTrainer:
    """
    Pre-trainer for behavioral cloning on WSN-DS dataset.
    """
    
    def __init__(self, state_dim=4, hidden_dim=128, action_dim=3, 
                 learning_rate=0.001, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.model = SupervisedPolicyNetwork(state_dim, hidden_dim, action_dim).to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.CrossEntropyLoss()
        
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        
        print(f"Initialized SupervisedPreTrainer on {device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters())}")
    
    def train_epoch(self, train_loader):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for states, actions in train_loader:
            states, actions = states.to(self.device), actions.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            logits = self.model(states)
            loss = self.criterion(logits, actions)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = torch.max(logits.data, 1)
            total += actions.size(0)
            correct += (predicted == actions).sum().item()
        
        avg_loss = total_loss / len(train_loader)
        accuracy = 100 * correct / total
        
        return avg_loss, accuracy
    
    def validate(self, val_loader):
        """Validate the model."""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for states, actions in val_loader:
                states, actions = states.to(self.device), actions.to(self.device)
                
                logits = self.model(states)
                loss = self.criterion(logits, actions)
                
                total_loss += loss.item()
                _, predicted = torch.max(logits.data, 1)
                total += actions.size(0)
                correct += (predicted == actions).sum().item()
        
        avg_loss = total_loss / len(val_loader)
        accuracy = 100 * correct / total
        
        return avg_loss, accuracy
    
    def train(self, train_data, val_data, epochs=50, batch_size=256, 
              patience=10, save_dir='pretrained_models'):
        """
        Full training loop with early stopping.
        
        Args:
            train_data: Dict with 'states' and 'actions' for training
            val_data: Dict with 'states' and 'actions' for validation
            epochs: Maximum number of epochs
            batch_size: Batch size for training
            patience: Early stopping patience
            save_dir: Directory to save best model
        """
        # Create data loaders
        train_dataset = WSNDataset(train_data['states'], train_data['actions'])
        val_dataset = WSNDataset(val_data['states'], val_data['actions'])
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                                   shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                                shuffle=False, num_workers=0)
        
        print(f"\nStarting supervised pre-training...")
        print(f"Training samples: {len(train_dataset)}")
        print(f"Validation samples: {len(val_dataset)}")
        print(f"Batch size: {batch_size}")
        print(f"Epochs: {epochs}\n")
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(1, epochs + 1):
            # Train
            train_loss, train_acc = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_acc)
            
            # Validate
            val_loss, val_acc = self.validate(val_loader)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)
            
            # Print progress
            if epoch % 5 == 0 or epoch == 1:
                print(f"Epoch {epoch:3d}/{epochs} | "
                      f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                      f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                self.save_model(save_dir, 'best_model.pth')
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\nEarly stopping triggered at epoch {epoch}")
                    break
        
        print(f"\nTraining complete!")
        print(f"Best validation loss: {best_val_loss:.4f}")
        
        # Load best model
        self.load_model(save_dir, 'best_model.pth')
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_accuracies,
            'val_accuracies': self.val_accuracies,
            'best_val_loss': best_val_loss
        }
    
    def evaluate(self, test_data, batch_size=256):
        """Evaluate on test set."""
        test_dataset = WSNDataset(test_data['states'], test_data['actions'])
        test_loader = DataLoader(test_dataset, batch_size=batch_size, 
                                 shuffle=False, num_workers=0)
        
        test_loss, test_acc = self.validate(test_loader)
        
        print(f"\nTest Evaluation:")
        print(f"  Test Loss: {test_loss:.4f}")
        print(f"  Test Accuracy: {test_acc:.2f}%")
        
        # Per-class accuracy
        self.model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for states, actions in test_loader:
                states = states.to(self.device)
                logits = self.model(states)
                _, predicted = torch.max(logits.data, 1)
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(actions.numpy())
        
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        
        print(f"\nPer-Action Accuracy:")
        for action_id in range(3):
            action_name = ['Increase', 'Decrease', 'Keep'][action_id]
            mask = all_labels == action_id
            if mask.sum() > 0:
                acc = (all_predictions[mask] == all_labels[mask]).mean() * 100
                print(f"  {action_name}: {acc:.2f}%")
        
        return test_loss, test_acc
    
    def save_model(self, save_dir, filename):
        """Save model checkpoint."""
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        filepath = Path(save_dir) / filename
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_accuracies,
            'val_accuracies': self.val_accuracies
        }, filepath)
    
    def load_model(self, save_dir, filename):
        """Load model checkpoint."""
        filepath = Path(save_dir) / filename
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.train_accuracies = checkpoint.get('train_accuracies', [])
        self.val_accuracies = checkpoint.get('val_accuracies', [])
        
        print(f"Loaded model from {filepath}")
    
    def plot_training_curves(self, save_path='training_curves.png'):
        """Plot training and validation curves."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        epochs = range(1, len(self.train_losses) + 1)
        
        # Loss plot
        ax1.plot(epochs, self.train_losses, 'b-', label='Train Loss')
        ax1.plot(epochs, self.val_losses, 'r-', label='Val Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        # Accuracy plot
        ax2.plot(epochs, self.train_accuracies, 'b-', label='Train Accuracy')
        ax2.plot(epochs, self.val_accuracies, 'r-', label='Val Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend()
        ax2.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved training curves to {save_path}")
        plt.close()


def main():
    """Test the supervised pre-training pipeline."""
    import numpy as np
    
    print("Loading preprocessed data...")
    
    # Load preprocessed data
    train_data = np.load('processed_data/train_data.npz')
    val_data = np.load('processed_data/val_data.npz')
    test_data = np.load('processed_data/test_data.npz')
    
    train_dict = {'states': train_data['states'], 'actions': train_data['actions']}
    val_dict = {'states': val_data['states'], 'actions': val_data['actions']}
    test_dict = {'states': test_data['states'], 'actions': test_data['actions']}
    
    # Initialize pre-trainer
    pretrainer = SupervisedPreTrainer(
        state_dim=4,
        hidden_dim=128,
        action_dim=3,
        learning_rate=0.001
    )
    
    # Train
    history = pretrainer.train(
        train_data=train_dict,
        val_data=val_dict,
        epochs=100,
        batch_size=256,
        patience=15
    )
    
    # Evaluate
    pretrainer.evaluate(test_dict)
    
    # Plot curves
    pretrainer.plot_training_curves()
    
    # Save training history
    with open('pretrained_models/training_history.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    print("\nSupervised pre-training complete!")


if __name__ == '__main__':
    main()
