import torch

print(torch.__version__)
print(torch.cuda.is_available())
print(torch.version.cuda)
print(torch.cuda.get_arch_list())
print(torch.cuda.get_device_capability(0))
