import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import os
import csv

# ==========================================
# 1. THE SWITCHBOARD 
# ==========================================
from data_loaders.load_TSeries import get_synthetic_timeseries_dataloaders
from models.elegans_RNN_1d import ElegansTimeSeries as ActiveModel

DATASET_NAME = "Time_Series_Synthetic"


# ==========================================
# 2. TIME SERIES RECONSTRUCTION PLOT
# ==========================================
def plot_timeseries_comparison(true_seq, pred_seq, save_dir):
    """Draws a line graph overlaying the true time series with the model's prediction."""
    plt.figure(figsize=(10, 5))
    
    # We plot the very first sequence in the batch [Time_Steps, Features]
    # Squeeze it to 1D array for plotting
    true_line = true_seq[0].cpu().numpy().squeeze()
    pred_line = pred_seq[0].cpu().numpy().squeeze()
    
    time_steps = np.arange(len(true_line))
    
    plt.plot(time_steps, true_line, label='Original Signal', color='#4C72B0', linewidth=2.5)
    plt.plot(time_steps, pred_line, label='Connectome Reconstruction', color='#C44E52', linewidth=2.5, linestyle='--')
    
    plt.title(f"Time Series Reconstruction ({DATASET_NAME})", fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('Time Step', fontsize=12)
    plt.ylabel('Signal Amplitude', fontsize=12)
    
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    plot_path = os.path.join(save_dir, f"timeseries_recon_{DATASET_NAME}.png")
    plt.savefig(plot_path, dpi=300)
    print(f"Reconstruction Graph saved to: {plot_path}")
    plt.show()


# ==========================================
# 3. UNIVERSAL EVALUATION (CONTINUOUS METRICS)
# ==========================================
def evaluate_timeseries_model(model, test_loader, log_path="./output/evaluation_logs_ts.csv", save_dir="./output"):
    device = model.device
    model.eval()
    
    total_mse = 0.0
    total_mae = 0.0
    batches = 0

    print(f"\nEvaluating {DATASET_NAME} on {device}...")
    
    # We will save one batch to draw the graph later
    sample_true = None
    sample_pred = None
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            out = model(batch_x)
            
            # Save the first batch for plotting
            if sample_true is None:
                sample_true = batch_y
                sample_pred = out
            
            # 1. Mean Squared Error (MSE) - Punishes large spikes/errors heavily
            mse_loss = torch.mean((out - batch_y) ** 2)
            total_mse += mse_loss.item()
            
            # 2. Mean Absolute Error (MAE) - The literal average distance between the lines
            mae_loss = torch.mean(torch.abs(out - batch_y))
            total_mae += mae_loss.item()
            
            batches += 1

    # Math processing
    avg_mse = total_mse / max(batches, 1)
    avg_mae = total_mae / max(batches, 1)
    rmse = np.sqrt(avg_mse) # Root Mean Squared Error (Puts MSE back into the original scale)

    print("\n" + "="*40)
    print(f"FINAL TEST EVALUATION: {DATASET_NAME}")
    print("="*40)
    print(f"MSE  (Mean Squared Error)   : {avg_mse:.6f}")
    print(f"RMSE (Root Mean Squared)    : {rmse:.6f}")
    print(f"MAE  (Mean Absolute Error)  : {avg_mae:.6f}")
    print("="*40)

    # Log to CSV
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    file_exists = os.path.isfile(log_path)
    with open(log_path, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Dataset", "MSE", "RMSE", "MAE"])
        writer.writerow([DATASET_NAME, avg_mse, rmse, avg_mae])
        
    print(f"Metrics saved to {log_path}\n")
    
    # Generate the visual wave graph!
    plot_timeseries_comparison(sample_true, sample_pred, save_dir)


# ==========================================
# 4. EXECUTION BLOCK
# ==========================================
if __name__ == "__main__":
    # 1. LOAD DATA 
    _, test_loader = get_synthetic_timeseries_dataloaders(batch_size=128, seq_length=50, num_features=1)
    
    # 2. INIT MODEL (Make sure seq_length matches the data loader!)
    model = ActiveModel(input_features=1, seq_length=50)
    
    # 3. LOAD TRAINED WEIGHTS (Make sure this matches where train.py saves it!)
    model_weights = "./output/latest_model.pt"
    
    if os.path.exists(model_weights):
        print(f"Loading trained weights from {model_weights}...")
        model.load_state_dict(torch.load(model_weights, map_location=model.device))
        model.to(model.device)
        
        # 4. EVALUATE
        evaluate_timeseries_model(model, test_loader)
    else:
        print(f"Error: Could not find {model_weights}. Please run train.py first to train the time series model!")