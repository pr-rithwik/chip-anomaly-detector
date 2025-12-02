"""
Configuration for Anomaly Detector
"""
import torch
from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Model architecture settings"""
    num_signals: int = None  # Auto-detect from data
    embedding_dim: int = 128
    hidden_dims: list = None
    
    def __post_init__(self):
        if self.hidden_dims is None:
            self.hidden_dims = [256, 256]


@dataclass
class InferenceConfig:
    """Validation settings"""
    similarity_threshold: float = 0.999999
    batch_size: int = 2048


@dataclass
class DataConfig:
    """Data paths"""
    good_patterns_dir: str = 'data/good_patterns'
    debug_patterns_dir: str = 'data/debug_patterns'


@dataclass
class SystemConfig:
    """System settings"""
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    seed: int = 42


class Config:
    """Main configuration"""
    
    def __init__(self):
        self.model = ModelConfig()
        self.inference = InferenceConfig()
        self.data = DataConfig()
        self.system = SystemConfig()
    
    def setup_device(self):
        """Initialize device with optimization"""
        device = torch.device(self.system.device)
        
        if device.type == 'cuda':
            print(f"✓ Using GPU: {torch.cuda.get_device_name(0)}")
            print(f"  CUDA Version: {torch.version.cuda}")
            print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
            torch.backends.cudnn.benchmark = True  # Optimize for fixed input sizes
        else:
            print("⚠ Using CPU (CUDA not available)")
        
        torch.manual_seed(self.system.seed)
        if device.type == 'cuda':
            torch.cuda.manual_seed(self.system.seed)
        
        return device