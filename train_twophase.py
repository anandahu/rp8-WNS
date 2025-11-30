"""
Two-Phase Training Pipeline
Phase 1: Supervised pre-training on WSN-DS dataset
Phase 2: RL fine-tuning in simulated environment
"""

import torch
import numpy as np
from pathlib import Path
import argparse

# Phase 1 imports
from data_preprocessing import WSNDataPreprocessor
from supervised_pretraining import SupervisedPreTrainer

# Phase 2 imports  
from environment.wmn_env import WMNEnvironment
from marl_agents.self_maddpg import SelfCoordinatedMADDPG
from marl_agents.actor_critic import ActorNetwork

# Utilities
import matplotlib.pyplot as plt
import csv


class TwoPhaseTrainer:
    """
    Implements two-phase training:
    1. Supervised pre-training on real dataset
    2. RL fine-tuning in simulation
    """
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Metrics storage
        self.phase1_metrics = {}
        self.phase2_metrics = {
            'rewards': [],
            'delays': [],
            'powers': []
        }
    
    def phase1_supervised_pretraining(self):
        """
        Phase 1: Supervised Learning on WSN-DS Dataset
        """
        print("\n" + "="*70)
        print(" PHASE 1: SUPERVISED PRE-TRAINING ON WSN-DS DATASET")
        print("="*70 + "\n")
        
        # Step 1: Data Preprocessing
        print("Step 1/3: Loading and preprocessing data...")
        preprocessor = WSNDataPreprocessor(
            dataset_path=self.config['dataset_path']
        )
        
        data = preprocessor.prepare_training_data(
            test_size=self.config['test_size'],
            val_size=self.config['val_size'],
            sample_frac=self.config['sample_frac']
        )
        
        # Save processed data
        preprocessor.save_processed_data(data, output_dir='processed_data')
        
        # Step 2: Model Training
        print("\nStep 2/3: Training supervised policy network...")
        pretrainer = SupervisedPreTrainer(
            state_dim=4,
            hidden_dim=self.config['hidden_dim'],
            action_dim=3,
            learning_rate=self.config['supervised_lr'],
            device=self.device
        )
        
        history = pretrainer.train(
            train_data=data['train'],
            val_data=data['val'],
            epochs=self.config['supervised_epochs'],
            batch_size=self.config['batch_size'],
            patience=self.config['patience'],
            save_dir='pretrained_models'
        )
        
        # Step 3: Evaluation
        print("\nStep 3/3: Evaluating on test set...")
        test_loss, test_acc = pretrainer.evaluate(
            test_data=data['test'],
            batch_size=self.config['batch_size']
        )
        
        # Plot training curves
        pretrainer.plot_training_curves('phase1_training_curves.png')
        
        # Store metrics
        self.phase1_metrics = {
            'train_losses': history['train_losses'],
            'val_losses': history['val_losses'],
            'train_accuracies': history['train_accuracies'],
            'val_accuracies': history['val_accuracies'],
            'test_loss': test_loss,
            'test_accuracy': test_acc
        }
        
        print("\n" + "="*70)
        print(" PHASE 1 COMPLETE")
        print("="*70)
        print(f"Final Test Accuracy: {test_acc:.2f}%")
        print(f"Model saved to: pretrained_models/best_model.pth")
        print("="*70 + "\n")
        
        return pretrainer.model
    
    def phase2_rl_finetuning(self, pretrained_model):
        """
        Phase 2: RL Fine-tuning in Simulated Environment
        """
        print("\n" + "="*70)
        print(" PHASE 2: RL FINE-TUNING IN SIMULATION")
        print("="*70 + "\n")
        
        # Initialize environment
        env = WMNEnvironment(num_nodes=self.config['num_nodes'])
        
        # Initialize MARL agent
        agent = SelfCoordinatedMADDPG(env)
        
        # Transfer pre-trained weights to all actors
        print("Transferring pre-trained weights to MARL actors...")
        self._transfer_weights_to_actors(agent.actors, pretrained_model)
        
        # RL Training Loop
        print(f"\nStarting RL fine-tuning for {self.config['rl_episodes']} episodes...\n")
        
        global_step = 0
        
        for episode in range(1, self.config['rl_episodes'] + 1):
            states = env.reset()
            episode_reward = 0
            episode_delay, episode_power = 0, 0
            
            for t in range(self.config['max_steps']):
                global_step += 1
                
                # Choose actions
                actions = agent.choose_actions(states)
                next_states, reward, done, info = env.step(actions)
                
                # Store transition
                agent.buffer.push(states, actions, reward, next_states)
                
                states = next_states
                episode_reward += reward
                episode_delay = info["total_delay"]
                episode_power = info["total_power"]
                
                # Learn (start after some steps)
                if global_step > self.config['training_start_step']:
                    agent.learn(self.config['batch_size'])
                
                if done:
                    break
            
            # Store metrics
            self.phase2_metrics['rewards'].append(episode_reward)
            self.phase2_metrics['delays'].append(episode_delay)
            self.phase2_metrics['powers'].append(episode_power)
            
            # Print progress
            if episode % 10 == 0:
                avg_reward = np.mean(self.phase2_metrics['rewards'][-10:])
                print(f"Episode: {episode:4d} | Global Step: {global_step:6d} | "
                      f"Avg Reward (10): {avg_reward:.2f} | "
                      f"Delay: {episode_delay:.2f} | Power: {episode_power:.2f}")
        
        print("\n" + "="*70)
        print(" PHASE 2 COMPLETE")
        print("="*70)
        print(f"Final Average Reward (last 10): {np.mean(self.phase2_metrics['rewards'][-10:]):.2f}")
        print("="*70 + "\n")
        
        # Save final model
        torch.save({
            'actors': [actor.state_dict() for actor in agent.actors],
            'critics': [critic.state_dict() for critic in agent.critics],
        }, 'pretrained_models/finetuned_marl.pth')
        
        return agent
    
    def _transfer_weights_to_actors(self, actors, supervised_model):
        """Transfer weights from supervised model to MARL actors."""
        supervised_dict = supervised_model.state_dict()
        
        for i, actor in enumerate(actors):
            actor_dict = actor.state_dict()
            
            # Transfer compatible layers
            # fc1: partial transfer (supervised has smaller input dim)
            if 'fc1.weight' in supervised_dict:
                # Copy to first state_dim columns
                state_dim = 4
                actor_dict['fc1.weight'][:, :state_dim] = supervised_dict['fc1.weight'].clone()
                actor_dict['fc1.bias'] = supervised_dict['fc1.bias'].clone()
            
            # fc2, fc3: full transfer
            for key in ['fc2.weight', 'fc2.bias', 'fc3.weight', 'fc3.bias']:
                if key in supervised_dict:
                    actor_dict[key] = supervised_dict[key].clone()
            
            actor.load_state_dict(actor_dict)
        
        print(f"Transferred pre-trained weights to {len(actors)} actors\n")
    
    def plot_phase2_results(self):
        """Plot Phase 2 RL training results."""
        episodes = np.arange(1, len(self.phase2_metrics['rewards']) + 1)
        
        # Smoothing function
        def smooth(y, window=5):
            if len(y) < window:
                return y
            return np.convolve(y, np.ones(window)/window, mode='same')
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Reward
        axes[0].plot(episodes, smooth(self.phase2_metrics['rewards']), 
                     label='Reward (smoothed)', color='blue')
        axes[0].scatter(episodes, self.phase2_metrics['rewards'], 
                       s=10, alpha=0.3, color='gray')
        axes[0].set_xlabel('Episode')
        axes[0].set_ylabel('Reward')
        axes[0].set_title('Phase 2: RL Fine-tuning Reward')
        axes[0].grid(alpha=0.3)
        axes[0].legend()
        
        # Power
        axes[1].plot(episodes, smooth(self.phase2_metrics['powers']), 
                     label='Power (smoothed)', color='green')
        axes[1].scatter(episodes, self.phase2_metrics['powers'], 
                       s=10, alpha=0.3, color='gray')
        axes[1].set_xlabel('Episode')
        axes[1].set_ylabel('Total Power')
        axes[1].set_title('Phase 2: Total Power Consumption')
        axes[1].grid(alpha=0.3)
        axes[1].legend()
        
        # Delay
        axes[2].plot(episodes, smooth(self.phase2_metrics['delays']), 
                     label='Delay (smoothed)', color='red')
        axes[2].scatter(episodes, self.phase2_metrics['delays'], 
                       s=10, alpha=0.3, color='gray')
        axes[2].set_xlabel('Episode')
        axes[2].set_ylabel('Total Delay')
        axes[2].set_title('Phase 2: End-to-End Delay')
        axes[2].grid(alpha=0.3)
        axes[2].legend()
        
        plt.tight_layout()
        plt.savefig('phase2_rl_training.png', dpi=300, bbox_inches='tight')
        print("Saved Phase 2 results to phase2_rl_training.png")
        plt.close()
    
    def save_metrics(self):
        """Save all metrics to CSV."""
        # Phase 1 metrics
        with open('phase1_metrics.csv', 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Epoch', 'TrainLoss', 'ValLoss', 'TrainAcc', 'ValAcc'])
            for i in range(len(self.phase1_metrics['train_losses'])):
                writer.writerow([
                    i+1,
                    self.phase1_metrics['train_losses'][i],
                    self.phase1_metrics['val_losses'][i],
                    self.phase1_metrics['train_accuracies'][i],
                    self.phase1_metrics['val_accuracies'][i]
                ])
        
        # Phase 2 metrics
        with open('phase2_metrics.csv', 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Episode', 'Reward', 'Power', 'Delay'])
            for i in range(len(self.phase2_metrics['rewards'])):
                writer.writerow([
                    i+1,
                    self.phase2_metrics['rewards'][i],
                    self.phase2_metrics['powers'][i],
                    self.phase2_metrics['delays'][i]
                ])
        
        print("Saved metrics to phase1_metrics.csv and phase2_metrics.csv")


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description='Two-Phase Training Pipeline')
    parser.add_argument('--phase', type=str, default='both', 
                       choices=['1', '2', 'both'],
                       help='Which phase to run: 1, 2, or both')
    parser.add_argument('--sample_frac', type=float, default=0.1,
                       help='Fraction of dataset to use (default: 0.1 for testing)')
    args = parser.parse_args()
    
    # Configuration
    config = {
        # Dataset
        'dataset_path': 'DATASET/WSN-DS.csv',
        'sample_frac': args.sample_frac,
        'test_size': 0.2,
        'val_size': 0.1,
        
        # Phase 1: Supervised Learning
        'hidden_dim': 128,
        'supervised_lr': 0.001,
        'supervised_epochs': 100,
        'batch_size': 256,
        'patience': 15,
        
        # Phase 2: RL Fine-tuning
        'num_nodes': 5,
        'rl_episodes': 100,
        'max_steps': 50,
        'training_start_step': 500,
    }
    
    trainer = TwoPhaseTrainer(config)
    
    # Run phases based on argument
    if args.phase in ['1', 'both']:
        pretrained_model = trainer.phase1_supervised_pretraining()
    
    if args.phase in ['2', 'both']:
        if args.phase == '2':
            # Load pre-trained model
            from supervised_pretraining import SupervisedPolicyNetwork
            pretrained_model = SupervisedPolicyNetwork()
            checkpoint = torch.load('pretrained_models/best_model.pth')
            pretrained_model.load_state_dict(checkpoint['model_state_dict'])
            print("Loaded pre-trained model from Phase 1")
        
        agent = trainer.phase2_rl_finetuning(pretrained_model)
        trainer.plot_phase2_results()
    
    # Save all metrics
    trainer.save_metrics()
    
    print("\n" + "="*70)
    print(" TWO-PHASE TRAINING COMPLETE!")
    print("="*70)
    print("\nGenerated files:")
    print("  - processed_data/: Preprocessed dataset")
    print("  - pretrained_models/best_model.pth: Supervised pre-trained model")
    print("  - pretrained_models/finetuned_marl.pth: Fine-tuned MARL agents")
    print("  - phase1_training_curves.png: Supervised learning curves")
    print("  - phase2_rl_training.png: RL fine-tuning curves")
    print("  - phase1_metrics.csv, phase2_metrics.csv: Training metrics")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
