import torch
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

print(f"PyTorch 版本: {torch.__version__}")
print(f"CUDA 是否可用: {'是' if torch.cuda.is_available() else '否'}")
print(f"CUDA 版本: {torch.version.cuda}")
print(f"当前使用的 GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else '无'}")

# import torch
# import torch.nn.functional as F
# import torch.nn as nn


# logits = torch.tensor([[0.2], [-1.5]])
# targets = torch.tensor([[0.8], [0.0]])

# # Step 1: sigmoid
# prob = torch.sigmoid(logits)

# # Step 2: BCE manually
# bce = - (targets * torch.log(prob) + (1 - targets) * torch.log(1 - prob))
# mean_loss = bce.mean()

# criterion = nn.BCEWithLogitsLoss()  # 内部做 sigmoid + BCE
# loss = criterion(logits, targets)

# print("Manual sigmoid:", prob.squeeze().tolist())
# print("Manual BCE:", bce.squeeze().tolist())
# print("Mean loss:", mean_loss.item())
# print(loss.item())
