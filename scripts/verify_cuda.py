"""
Quick CUDA verification for Ubuntu deployment
"""
import torch
import time

def verify_cuda():
    print("="*60)
    print("CUDA VERIFICATION")
    print("="*60)
    
    # Check availability
    print(f"CUDA Available: {torch.cuda.is_available()}")
    
    if not torch.cuda.is_available():
        print("✗ CUDA not available - check installation")
        return False
    
    # GPU info
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Quick performance test
    print("\nPerformance Test...")
    size = 4096
    
    # CPU
    x_cpu = torch.randn(size, size)
    start = time.time()
    _ = torch.matmul(x_cpu, x_cpu)
    cpu_time = time.time() - start
    
    # GPU
    x_gpu = torch.randn(size, size, device='cuda')
    torch.cuda.synchronize()
    start = time.time()
    _ = torch.matmul(x_gpu, x_gpu)
    torch.cuda.synchronize()
    gpu_time = time.time() - start
    
    speedup = cpu_time / gpu_time
    print(f"  CPU: {cpu_time*1000:.1f}ms")
    print(f"  GPU: {gpu_time*1000:.1f}ms")
    print(f"  Speedup: {speedup:.1f}x")
    
    if speedup > 5:
        print("\n✓ CUDA working correctly")
        return True
    else:
        print("\n⚠ GPU slower than expected - check drivers")
        return False

if __name__ == "__main__":
    verify_cuda()