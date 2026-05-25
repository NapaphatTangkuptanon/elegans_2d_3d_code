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

class BinarizeTransform:
    """Forces pixels to be strictly 0.0 (black) or 1.0 (white)."""
    def __init__(self, threshold=0.3):
        self.threshold = threshold
        
    def __call__(self, x):
        return torch.where(x >= self.threshold, 1.0, 0.0)

def get_mnist_dataloaders(batch_size=128, data_dir='./data'):
    print("Loading MNIST (Binarized Grayscale: 1x28x28)...")
    os.makedirs(data_dir, exist_ok=True)
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        BinarizeTransform(threshold=0.3)
    ])
    
    train_base = datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
    test_base = datasets.MNIST(root=data_dir, train=False, download=True, transform=transform)
    
    train_loader = DataLoader(AutoencoderDataset(train_base), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(AutoencoderDataset(test_base), batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader