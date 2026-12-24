import torch
import time

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)

if torch.cuda.is_available():

    print("GPU:", torch.cuda.get_device_name(0))

    properties = torch.cuda.get_device_properties(0)

    print(
        "VRAM:",
        round(properties.total_memory / 1024**3, 2),
        "GB"
    )

    print(
        "Compute capability:",
        torch.cuda.get_device_capability(0)
    )

    print("Supported architectures:",
          torch.cuda.get_arch_list())

    device = torch.device("cuda")

    # Test GPU matrix multiplication
    a = torch.randn(4096, 4096, device=device)
    b = torch.randn(4096, 4096, device=device)

    # GPU warm-up
    c = a @ b
    torch.cuda.synchronize()

    start = time.perf_counter()

    c = a @ b

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    print("\nGPU computation successful!")
    print("Result shape:", c.shape)
    print("Computation time:", elapsed, "seconds")

else:

    print("CUDA is not available.")