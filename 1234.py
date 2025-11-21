import torch
print("CUDA 可用：" , torch.cuda.is_available())
print("GPU 數量：" , torch.cuda.device_count())
print("使用中的 GPU：" , torch.cuda.get_device_name(0) if torch.cuda.is_available() else "無")
