import sys
import torch

def check_cuda_setup():
    """Comprehensive CUDA verification"""
    print("="*50)
    print("Environment Check")
    print("="*50)
    
    # Python version
    print(f"Python: {sys.version}")
    
    # PyTorch version
    print(f"PyTorch: {torch.__version__}")
    
    # CUDA availability
    print(f"CUDA Available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"GPU Count: {torch.cuda.device_count()}")
        print(f"Current GPU: {torch.cuda.current_device()}")
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        
        # Test tensor on GPU
        try:
            x = torch.randn(1000, 1000, device='cuda')
            y = torch.randn(1000, 1000, device='cuda')
            z = torch.matmul(x, y)
            print("✓ GPU computation test: PASSED")
            print(f"  Result shape: {z.shape}, Device: {z.device}")
        except Exception as e:
            print(f"✗ GPU computation test: FAILED")
            print(f"  Error: {e}")
    else:
        print("⚠ CUDA not available - will use CPU")
    
    print("="*50)

if __name__ == "__main__":
    check_cuda_setup()