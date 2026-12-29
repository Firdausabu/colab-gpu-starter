"""GPU diagnostic and quick PyTorch CUDA benchmark script."""

import time
import torch


def print_gpu_info() -> torch.device:
    print("=" * 50)
    print("PyTorch version :", torch.__version__)
    print("CUDA available  :", torch.cuda.is_available())
    if torch.cuda.is_available():
        device = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024 ** 3)
        print("CUDA version    :", torch.version.cuda)
        print("GPU Device      :", torch.cuda.get_device_name(0))
        print(f"Total VRAM      : {vram_gb:.2f} GB")
    else:
        device = torch.device("cpu")
        print("WARNING: Running on CPU. In Colab, switch to:")
        print("  Runtime > Change runtime type > Hardware accelerator > GPU")
    print("=" * 50)
    return device


def benchmark_matmul(size: int = 4096, runs: int = 5) -> None:
    print(f"\nBenchmarking {size}x{size} float32 matrix multiplication ({runs} runs)...")

    # CPU timing
    a_cpu = torch.randn(size, size)
    b_cpu = torch.randn(size, size)
    start = time.perf_counter()
    _ = torch.matmul(a_cpu, b_cpu)
    cpu_time = time.perf_counter() - start
    print(f"CPU (1 run)     : {cpu_time:.4f} s")

    # GPU timing
    if torch.cuda.is_available():
        a_gpu = a_cpu.cuda()
        b_gpu = b_cpu.cuda()
        # Warm-up
        _ = torch.matmul(a_gpu, b_gpu)
        torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(runs):
            _ = torch.matmul(a_gpu, b_gpu)
        torch.cuda.synchronize()
        gpu_time = (time.perf_counter() - start) / runs
        print(f"GPU (avg/run)   : {gpu_time:.4f} s")
        print(f"Speedup         : {cpu_time / gpu_time:.1f}x faster on GPU!")

        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"Peak GPU Memory : {peak_mb:.1f} MB")


if __name__ == "__main__":
    print_gpu_info()
    benchmark_matmul()
