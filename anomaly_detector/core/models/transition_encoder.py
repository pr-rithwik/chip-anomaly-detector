"""
Transition Encoder - Neural network for encoding transitions
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List


class TransitionEncoder(nn.Module):
    """Encode state transitions into embeddings"""
    
    def __init__(
        self,
        signal_length: int,  # Total character count across all signals in a transition
        embedding_dim: int = 128,
        hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.1
    ):
        super().__init__()
        self.signal_length = signal_length
        self.embedding_dim = embedding_dim
        self.input_dim = signal_length  # Character-level input
        
        hidden_dims = hidden_dims or [256, 256]
        
        # Build encoder network
        layers = []
        in_features = self.input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_features, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            in_features = hidden_dim
        
        layers.extend([
            nn.Linear(in_features, embedding_dim),
            nn.LayerNorm(embedding_dim)
        ])
        
        self.encoder = nn.Sequential(*layers)
        self._init_weights()
    
    def make_deterministic(self):
        """Initialize for deterministic behavior - used for exact matching"""
        with torch.no_grad():
            # First layer as near-identity
            first_layer = self.encoder[0]
            if isinstance(first_layer, nn.Linear):
                nn.init.eye_(first_layer.weight)
                if first_layer.bias is not None:
                    nn.init.constant_(first_layer.bias, 0)
            
            # Reinitialize other layers with stronger gain
            for m in self.encoder:
                if isinstance(m, nn.Linear) and m != first_layer:
                    nn.init.xavier_uniform_(m.weight, gain=2.0)

    def forward(self, transitions: torch.Tensor) -> torch.Tensor:
        """Encode transitions to normalized embeddings"""
        embeddings = self.encoder(transitions)
        return F.normalize(embeddings, p=2, dim=1)
    
    def _init_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def get_num_parameters(self) -> int:
        """Count trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def save(self, filepath: str):
        """Save model to disk"""
        torch.save({
            'model_state_dict': self.state_dict(),
            'signal_length': self.signal_length,
            'embedding_dim': self.embedding_dim
        }, filepath)
    
    @classmethod
    def load(cls, filepath: str, device: str = 'cpu'):
        """Load model from disk"""
        checkpoint = torch.load(filepath, map_location=device)
        model = cls(
            signal_length=checkpoint['signal_length'],
            embedding_dim=checkpoint['embedding_dim']
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        return model.to(device)