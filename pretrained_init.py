"""
Model Initialization Module
Transfers pre-trained weights from supervised learning to MARL actors.
"""

import torch
from marl_agents.actor_critic import ActorNetwork
from supervised_pretraining import SupervisedPolicyNetwork
from pathlib import Path


class PretrainedWeightTransfer:
    """
    Handles transfer of pre-trained weights to MARL actor networks.
    """
    
    def __init__(self, pretrained_model_path='pretrained_models/best_model.pth'):
        self.pretrained_model_path = pretrained_model_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def load_pretrained_model(self):
        """Load the pre-trained supervised model."""
        checkpoint = torch.load(self.pretrained_model_path, map_location=self.device)
        
        # Create supervised model
        supervised_model = SupervisedPolicyNetwork(
            state_dim=4,
            hidden_dim=128,
            action_dim=3
        )
        
        supervised_model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded pre-trained model from {self.pretrained_model_path}")
        
        return supervised_model
    
    def transfer_to_actor(self, actor_network, supervised_model):
        """
        Transfer weights from supervised model to actor network.
        
        Args:
            actor_network: ActorNetwork instance from MARL
            supervised_model: Pre-trained SupervisedPolicyNetwork
        
        Returns:
            actor_network with transferred weights
        """
        supervised_state = supervised_model.state_dict()
        actor_state = actor_network.state_dict()
        
        # Map layer names (they should match)
        # Both have: fc1.weight, fc1.bias, fc2.weight, fc2.bias, fc3.weight, fc3.bias
        
        transfer_layers = ['fc1.weight', 'fc1.bias', 
                          'fc2.weight', 'fc2.bias',
                          'fc3.weight', 'fc3.bias']
        
        transferred_params = 0
        for layer_name in transfer_layers:
            if layer_name in supervised_state and layer_name in actor_state:
                # Check shape compatibility
                if supervised_state[layer_name].shape == actor_state[layer_name].shape:
                    actor_state[layer_name] = supervised_state[layer_name].clone()
                    transferred_params += supervised_state[layer_name].numel()
                else:
                    print(f"Warning: Shape mismatch for {layer_name}")
                    print(f"  Supervised: {supervised_state[layer_name].shape}")
                    print(f"  Actor: {actor_state[layer_name].shape}")
        
        # Load the updated state dict
        actor_network.load_state_dict(actor_state)
        
        print(f"Transferred {transferred_params} parameters to actor network")
        
        return actor_network
    
    def initialize_all_actors(self, actors_list):
        """
        Initialize all actor networks in the MARL system.
        
        Args:
            actors_list: List of ActorNetwork instances
        
        Returns:
            List of initialized actors
        """
        supervised_model = self.load_pretrained_model()
        
        print(f"\nInitializing {len(actors_list)} actor networks with pre-trained weights...")
        
        initialized_actors = []
        for i, actor in enumerate(actors_list):
            initialized_actor = self.transfer_to_actor(actor, supervised_model)
            initialized_actors.append(initialized_actor)
            print(f"  Actor {i+1}/{len(actors_list)} initialized")
        
        print("All actors initialized with pre-trained weights!\n")
        
        return initialized_actors


def save_initialization_checkpoint(actors, save_path='pretrained_models/initialized_actors.pth'):
    """Save initialized actors for later use."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    
    state_dicts = [actor.state_dict() for actor in actors]
    
    torch.save({
        'num_actors': len(actors),
        'actor_state_dicts': state_dicts
    }, save_path)
    
    print(f"Saved initialized actors to {save_path}")


def load_initialized_actors(num_actors, state_dim=4, hidden_dim=128, action_dim=3,
                            load_path='pretrained_models/initialized_actors.pth'):
    """Load previously initialized actors."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(load_path, map_location=device)
    
    if checkpoint['num_actors'] != num_actors:
        print(f"Warning: Checkpoint has {checkpoint['num_actors']} actors, "
              f"but requested {num_actors}")
    
    actors = []
    for i in range(num_actors):
        # Note: Actor needs state + coord_signal dims
        # coord_signal_dim = state_dim (from self_maddpg.py)
        actor = ActorNetwork(
            input_dim=state_dim + state_dim,  # state + coordination signal
            hidden_dim=hidden_dim,
            action_dim=action_dim
        ).to(device)
        
        if i < len(checkpoint['actor_state_dicts']):
            actor.load_state_dict(checkpoint['actor_state_dicts'][i])
        
        actors.append(actor)
    
    print(f"Loaded {len(actors)} initialized actors from {load_path}")
    
    return actors


def test_weight_transfer():
    """Test the weight transfer functionality."""
    print("Testing pre-trained weight transfer...\n")
    
    # Create a dummy supervised model
    supervised_model = SupervisedPolicyNetwork(state_dim=4, hidden_dim=128, action_dim=3)
    
    # Create actor networks (note the input_dim includes coord_signal)
    actors = []
    for i in range(3):  # Test with 3 actors
        actor = ActorNetwork(
            input_dim=8,  # 4 state + 4 coord_signal
            hidden_dim=128,
            action_dim=3
        )
        actors.append(actor)
    
    # Transfer weights
    transferer = PretrainedWeightTransfer()
    
    # Since we don't have actual pretrained model, manually transfer
    for i, actor in enumerate(actors):
        print(f"Transferring to Actor {i+1}...")
        # Get the shared layers (fc1, fc2, fc3)
        supervised_dict = supervised_model.state_dict()
        actor_dict = actor.state_dict()
        
        # Transfer fc1, fc2, fc3 weights
        for key in ['fc1.weight', 'fc1.bias', 'fc2.weight', 'fc2.bias', 
                    'fc3.weight', 'fc3.bias']:
            if key in supervised_dict and key in actor_dict:
                # For fc1, we need to handle the dimension mismatch
                if key == 'fc1.weight':
                    # fc1 in actor expects (hidden, state+coord) = (128, 8)
                    # fc1 in supervised has (hidden, state) = (128, 4)
                    # We'll initialize first 4 dims with supervised weights
                    actor_dict[key][:, :4] = supervised_dict[key]
                    print(f"  Partially transferred {key}: {supervised_dict[key].shape} -> {actor_dict[key].shape}")
                elif supervised_dict[key].shape == actor_dict[key].shape:
                    actor_dict[key] = supervised_dict[key].clone()
                    print(f"  Transferred {key}: {supervised_dict[key].shape}")
        
        actor.load_state_dict(actor_dict)
    
    print("\nWeight transfer test complete!")
    

if __name__ == '__main__':
    test_weight_transfer()
