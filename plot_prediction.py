import torch
import matplotlib.pyplot as plt
import numpy as np
import random
import os

# ==========================================
# 1. THE SWITCHBOARD 
# ==========================================
from data_loaders.load_TSeries import get_synthetic_timeseries_dataloaders
from models.elegans_RNN_1d import ElegansTimeSeries as ActiveModel

def visualize_single_prediction(model_path=r".\output\tseries\tseries_model.pt", save_dir="./output"):
    print("Loading data and model...")
    
    # 1. Get the Test Data
    _, test_loader = get_synthetic_timeseries_dataloaders(batch_size=128, seq_length=50, num_features=1)
    
    # 2. Initialize Model
    model = ActiveModel(input_features=1, seq_length=50)
    device = model.device
    
    # 3. Load Trained Weights
    if not os.path.exists(model_path):
        print(f"Error: Could not find {model_path}. Please run train.py first!")
        return
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # 4. Grab ONE random batch from the test set
    data_iterator = iter(test_loader)
    batch_x, batch_y = next(data_iterator)
    
    # Pick a random index from this batch
    random_idx = random.randint(0, len(batch_x) - 1)
    
    # Extract that single sequence. Keep the batch dimension so shape is [1, Time, Features]
    single_x = batch_x[random_idx:random_idx+1].to(device)
    single_y_true = batch_y[random_idx].cpu().numpy().squeeze()
    
    # 5. Run the prediction!
    with torch.no_grad():
        single_y_pred = model(single_x).cpu().numpy().squeeze()
        
    # ==========================================
    # 6. PLOT THE RESULTS
    # ==========================================
    print("Generating overlay graph...")
    plt.figure(figsize=(10, 5))
    
    time_steps = np.arange(len(single_y_true))
    
    # Plot True vs Predicted
    plt.plot(time_steps, single_y_true, label='Actual Time Series', color='#4C72B0', linewidth=3, alpha=0.8)
    plt.plot(time_steps, single_y_pred, label='Connectome Prediction', color='#C44E52', linewidth=3, linestyle='--')
    
    # Chart Formatting
    plt.title('C. elegans: Single Sequence Prediction Overlay', fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('Time Step', fontsize=12, fontweight='bold')
    plt.ylabel('Signal Amplitude', fontsize=12, fontweight='bold')
    
    # Highlight the area between the curves to show the exact error visually
    plt.fill_between(time_steps, single_y_true, single_y_pred, color='gray', alpha=0.2, label='Error Gap')
    
    plt.legend(fontsize=12, loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    # Save and Show
    os.makedirs(save_dir, exist_ok=True)
    plot_path = os.path.join(save_dir, "single_prediction_overlay.png")
    plt.savefig(plot_path, dpi=300)
    print(f"Success! Graph saved to {plot_path}")
    plt.show()

if __name__ == "__main__":
    visualize_single_prediction()