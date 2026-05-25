import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

def get_synthetic_timeseries_dataloaders(batch_size=128, seq_length=120, num_features=1, num_samples=10000):
    """
    Generates dummy sine-wave (heartbeat-like) data so you can test the RNN 
    before hooking up a real CSV file.
    """
    print(f"Generating synthetic time-series data: {num_samples} samples...")
    
    # Generate time steps
    t = np.linspace(0, 10, seq_length)
    
    data = []
    for _ in range(num_samples):
        # Create a wave with random frequency and noise
        freq = np.random.uniform(0.5, 2.0)
        noise = np.random.normal(0, 0.1, seq_length)
        wave = np.sin(freq * t) + noise
        data.append(wave)
        
    data = np.array(data, dtype=np.float32)
    # Shape needs to be [Batch, Time, Features]
    data = np.expand_dims(data, axis=-1) 

    split = int(0.8 * num_samples)
    x_train = torch.tensor(data[:split])
    x_test = torch.tensor(data[split:])
    
    # We are building an Autoencoder, so the input is also the target
    train_dataset = TensorDataset(x_train, x_train)
    test_dataset = TensorDataset(x_test, x_test)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"Data Loaded! Train Shape: {x_train.shape}, Test Shape: {x_test.shape}")
    return train_loader, test_loader