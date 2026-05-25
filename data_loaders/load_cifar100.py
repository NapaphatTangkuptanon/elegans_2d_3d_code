import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
import os

class AutoencoderDataset(Dataset):
    """Converts standard (image, label) output into (image, image) for Autoencoders."""
    def __init__(self, base_dataset):
        self.base_dataset = base_dataset

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        img, _ = self.base_dataset[idx] 
        return img, img

def get_cifar100_dataloaders(batch_size=128, data_dir='./data'):
    print("Loading CIFAR-100 (Color RGB: 3x32x32)...")
    os.makedirs(data_dir, exist_ok=True)
    
    transform = transforms.Compose([transforms.ToTensor()])
    
    train_base = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=transform)
    test_base = datasets.CIFAR100(root=data_dir, train=False, download=True, transform=transform)
    
    train_loader = DataLoader(AutoencoderDataset(train_base), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(AutoencoderDataset(test_base), batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader