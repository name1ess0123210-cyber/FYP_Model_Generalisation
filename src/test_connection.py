import sys
import torch

print("Hello from AutoDL!")
print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# Test actual GPU computation
if torch.cuda.is_available():
    device = torch.device("cuda")

    a = torch.randn(1000, 1000, device=device)
    b = torch.randn(1000, 1000, device=device)

    c = torch.matmul(a, b)
    torch.cuda.synchronize()

    print("Matrix multiplication successful!")
    print("Result device:", c.device)
    print("Result shape:", c.shape)
