import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import os

# ==========================================
# 1. THE SWITCHBOARD (Uncomment the one you want to run!)
# ==========================================

# # --- EXPERIMENT A: MNIST (Grayscale) ---
# from data_loaders.load_MNIST import get_mnist_dataloaders
# from models.elegans_ResNet_2d import ElegansMnist280Recon as ActiveModel

# --- EXPERIMENT B: CIFAR-10 (Color) ---
from data_loaders.load_cifar10 import get_cifar10_dataloaders
from models.elegans_resnet_cifar import ElegansCifarRecon as ActiveModel

# --- EXPERIMENT C: CIFAR-100 (Color) ---
# from data_loaders.load_cifar100 import get_cifar100_dataloaders
# from models.elegans_resnet_cifar import ElegansCifarRecon as ActiveModel

# --- EXPERIMENT D: TIME SERIES ---
# from data_loaders.load_TSeries import get_synthetic_timeseries_dataloaders
# from models.elegans_RNN_1d import ElegansTimeSeries as ActiveModel

# ==========================================
# 2. UNIVERSAL TRAINING LOOP (Do not touch!)
# ==========================================
def train_model(model, train_loader, test_loader, epochs=10, lr=1e-4, save_dir="./output"):
    os.makedirs(save_dir, exist_ok=True)
    device = model.device
    model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    history_train = []
    history_val = []

    print(f"Starting Training on {device}...")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()

            # Anti-NaN Armor
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()

        # Validation Loop
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                output = model(batch_x)
                loss = criterion(output, batch_y)
                val_loss += loss.item()

        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(test_loader)

        history_train.append(avg_train)
        history_val.append(avg_val)

        print(f"Epoch {epoch}/{epochs} | Train MSE: {avg_train:.6f} | Val MSE: {avg_val:.6f}")

    # Save and Plot
    torch.save(model.state_dict(), f"{save_dir}/cifar10_model.pt")

    plt.figure(figsize=(10, 5))
    plt.plot(range(1, epochs + 1), history_train, label='Train Loss', marker='o')
    plt.plot(range(1, epochs + 1), history_val, label='Validation Loss', marker='s')
    plt.title('C. elegans Connectome Learning Curve')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.grid(True)
    plt.legend()
    plt.savefig(f"{save_dir}/learning_curve_cifar10.png")
    plt.show()

# ==========================================
# 3. EXECUTION BLOCK
# ==========================================
if __name__ == "__main__":
    torch.autograd.set_detect_anomaly(True)

    # LOAD DATA (Change this function call based on your active experiment!)
    train_dl, test_dl = get_cifar10_dataloaders(batch_size=128)

    # INIT MODEL (This magically uses whichever model you imported as 'ActiveModel' above!)
    model = ActiveModel()

    # TRAIN!
    train_model(model, train_dl, test_dl, epochs=5)