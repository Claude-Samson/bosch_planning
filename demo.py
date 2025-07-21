import torch
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

print(f"PyTorch 版本: {torch.__version__}")
print(f"CUDA 是否可用: {'是' if torch.cuda.is_available() else '否'}")
print(f"CUDA 版本: {torch.version.cuda}")
print(f"当前使用的 GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else '无'}")