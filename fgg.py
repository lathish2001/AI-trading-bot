import torch
print("no.of Gpu", torch.cuda.device_count())
print("no.of Gpu name", torch.cuda.get_device_name())
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('using device:', device)
