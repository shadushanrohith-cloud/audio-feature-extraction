import torch

print("PyTorch version :", torch.__version__)
print("CUDA available  :", torch.cuda.is_available())

if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("GPU name        :", p.name)
    print("VRAM (GB)       :", round(p.total_memory / 1024**3, 2))
    print("SM count        :", p.multi_processor_count)
    print("Supported archs :", torch.cuda.get_arch_list())

    x = torch.randn(1000, 1000, device="cuda")
    print("GPU test        :", (x @ x).sum().item(), "-> OK")
