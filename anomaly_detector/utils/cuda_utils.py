"""
CUDA Utilities - GPU management and optimization helpers
"""
import torch
import platform
import subprocess
from typing import Dict, Optional, Tuple


def get_device(prefer_cuda: bool = True, gpu_id: int = 0) -> torch.device:
    """
    Get the best available device for computation
    
    Args:
        prefer_cuda: Whether to prefer CUDA if available
        gpu_id: GPU device ID to use
    
    Returns:
        device: PyTorch device object
    """
    if prefer_cuda and torch.cuda.is_available():
        device = torch.device(f'cuda:{gpu_id}')
        print(f"✓ Using GPU: {torch.cuda.get_device_name(gpu_id)}")
    else:
        device = torch.device('cpu')
        if prefer_cuda:
            print("⚠ CUDA not available, using CPU")
        else:
            print("Using CPU")
    
    return device


def print_gpu_info():
    """Print detailed GPU information"""
    if not torch.cuda.is_available():
        print("No CUDA devices available")
        return
    
    print("\n" + "=" * 60)
    print("GPU Information")
    print("=" * 60)
    
    # Number of GPUs
    num_gpus = torch.cuda.device_count()
    print(f"Number of GPUs: {num_gpus}")
    
    # Details for each GPU
    for i in range(num_gpus):
        print(f"\nGPU {i}: {torch.cuda.get_device_name(i)}")
        
        # Memory info
        props = torch.cuda.get_device_properties(i)
        total_memory = props.total_memory / (1024**3)  # Convert to GB
        print(f"  Total Memory: {total_memory:.2f} GB")
        print(f"  Compute Capability: {props.major}.{props.minor}")
        print(f"  Multi-Processor Count: {props.multi_processor_count}")
        
        # Current memory usage
        if torch.cuda.current_device() == i:
            allocated = torch.cuda.memory_allocated(i) / (1024**3)
            reserved = torch.cuda.memory_reserved(i) / (1024**3)
            print(f"  Currently Allocated: {allocated:.2f} GB")
            print(f"  Currently Reserved: {reserved:.2f} GB")
    
    # CUDA version
    print(f"\nCUDA Version: {torch.version.cuda}")
    print(f"cuDNN Version: {torch.backends.cudnn.version()}")
    print(f"PyTorch Version: {torch.__version__}")
    print("=" * 60 + "\n")


def get_memory_info(device: Optional[torch.device] = None) -> Dict[str, float]:
    """
    Get current GPU memory usage
    
    Args:
        device: Device to query (defaults to current device)
    
    Returns:
        memory_info: Dictionary with memory statistics in GB
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if device.type != 'cuda':
        return {
            'allocated': 0.0,
            'reserved': 0.0,
            'free': 0.0,
            'total': 0.0
        }
    
    device_id = device.index if device.index is not None else 0
    
    allocated = torch.cuda.memory_allocated(device_id) / (1024**3)
    reserved = torch.cuda.memory_reserved(device_id) / (1024**3)
    total = torch.cuda.get_device_properties(device_id).total_memory / (1024**3)
    free = total - allocated
    
    return {
        'allocated': allocated,
        'reserved': reserved,
        'free': free,
        'total': total
    }


def setup_cuda(
    seed: int = 42,
    deterministic: bool = False,
    benchmark: bool = True
) -> torch.device:
    """
    Setup CUDA with optimal settings for the project
    
    Args:
        seed: Random seed for reproducibility
        deterministic: Enable deterministic mode (slower but reproducible)
        benchmark: Enable cudnn benchmark mode (faster for fixed input sizes)
    
    Returns:
        device: Configured device
    """
    # Set random seeds
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    # Configure cudnn
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = benchmark
        
        if deterministic:
            print("⚠ Deterministic mode enabled - this may reduce performance")
        if benchmark:
            print("✓ cuDNN benchmark mode enabled")
    
    # Get device
    device = get_device(prefer_cuda=True)
    
    return device


def clear_gpu_memory():
    """Clear GPU memory cache"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print("✓ GPU memory cache cleared")


def optimize_batch_size(
    model: torch.nn.Module,
    sample_input_shape: Tuple[int, ...],
    max_batch_size: int = 4096,
    device: Optional[torch.device] = None
) -> int:
    """
    Find optimal batch size for inference based on available GPU memory
    
    Args:
        model: PyTorch model
        sample_input_shape: Shape of a single input (without batch dimension)
        max_batch_size: Maximum batch size to test
        device: Device to test on
    
    Returns:
        optimal_batch_size: Largest batch size that fits in memory
    """
    if device is None:
        device = next(model.parameters()).device
    
    if device.type != 'cuda':
        return max_batch_size  # No memory constraints on CPU
    
    model.eval()
    batch_size = 32
    
    print("Finding optimal batch size...")
    
    while batch_size <= max_batch_size:
        try:
            # Clear cache
            torch.cuda.empty_cache()
            
            # Create dummy input
            batch_shape = (batch_size,) + sample_input_shape
            dummy_input = torch.randn(batch_shape, device=device)
            
            # Try forward pass
            with torch.no_grad():
                _ = model(dummy_input)
            
            # Success - try larger batch
            print(f"  Batch size {batch_size}: ✓")
            batch_size *= 2
            
        except RuntimeError as e:
            if "out of memory" in str(e):
                # OOM - use previous batch size
                optimal = batch_size // 2
                print(f"  Batch size {batch_size}: ✗ (OOM)")
                print(f"✓ Optimal batch size: {optimal}")
                torch.cuda.empty_cache()
                return optimal
            else:
                raise e
    
    print(f"✓ Optimal batch size: {max_batch_size} (max tested)")
    return max_batch_size


def get_gpu_utilization() -> Optional[Dict]:
    """
    Get current GPU utilization using nvidia-smi
    Returns None if nvidia-smi is not available
    
    Returns:
        utilization: Dictionary with GPU stats or None
    """
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu,utilization.memory,temperature.gpu',
             '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            check=True
        )
        
        lines = result.stdout.strip().split('\n')
        gpus = []
        
        for i, line in enumerate(lines):
            gpu_util, mem_util, temp = map(int, line.split(','))
            gpus.append({
                'id': i,
                'gpu_utilization': gpu_util,
                'memory_utilization': mem_util,
                'temperature': temp
            })
        
        return {'gpus': gpus}
        
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def print_system_info():
    """Print complete system information"""
    print("\n" + "=" * 60)
    print("System Information")
    print("=" * 60)
    
    # Platform info
    print(f"Platform: {platform.platform()}")
    print(f"Python Version: {platform.python_version()}")
    print(f"PyTorch Version: {torch.__version__}")
    
    # CPU info
    print(f"\nCPU Count: {torch.get_num_threads()}")
    
    # GPU info
    if torch.cuda.is_available():
        print_gpu_info()
        
        # GPU utilization
        util = get_gpu_utilization()
        if util:
            print("\nCurrent GPU Utilization:")
            for gpu in util['gpus']:
                print(f"  GPU {gpu['id']}: {gpu['gpu_utilization']}% | "
                      f"Memory: {gpu['memory_utilization']}% | "
                      f"Temp: {gpu['temperature']}°C")
    else:
        print("\nNo CUDA devices available")
    
    print("=" * 60 + "\n")


def enable_mixed_precision() -> Tuple[torch.cuda.amp.GradScaler, torch.cuda.amp.autocast]:
    """
    Enable mixed precision training for faster training and inference
    
    Returns:
        scaler: Gradient scaler for training
        autocast: Autocast context manager
    """
    if not torch.cuda.is_available():
        raise RuntimeError("Mixed precision requires CUDA")
    
    scaler = torch.cuda.amp.GradScaler()
    autocast = torch.cuda.amp.autocast
    
    print("✓ Mixed precision (FP16) enabled")
    
    return scaler, autocast


if __name__ == '__main__':
    # Test utilities
    print("Testing CUDA Utilities")
    print_system_info()
    
    # Test device selection
    device = setup_cuda(seed=42, benchmark=True)
    print(f"\nSelected device: {device}")
    
    # Test memory info
    if device.type == 'cuda':
        mem_info = get_memory_info(device)
        print(f"\nMemory Info:")
        print(f"  Allocated: {mem_info['allocated']:.2f} GB")
        print(f"  Free: {mem_info['free']:.2f} GB")
        print(f"  Total: {mem_info['total']:.2f} GB")