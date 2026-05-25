import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import os
import csv

# ==========================================
# 1. THE SWITCHBOARD (Match this to what you trained!)
# ==========================================

# --- EXPERIMENT A: MNIST (Grayscale) ---
# from data_loaders.load_MNIST import get_mnist_dataloaders
# from models.elegans_resnet_cifar import ElegansMnist280Recon as ActiveModel
# DATASET_NAME = "MNIST"

# --- EXPERIMENT B: CIFAR-10 (Color) ---
from data_loaders.load_cifar10 import get_cifar10_dataloaders
from models.elegans_resnet_cifar import ElegansCifarRecon as ActiveModel
DATASET_NAME = "CIFAR-10" 

# --- EXPERIMENT C: CIFAR-100 (Color) ---
# from data_loaders.load_cifar100 import get_cifar100_dataloaders
# from models.elegans_resnet_cifar import ElegansCifarRecon as ActiveModel
# DATASET_NAME = "CIFAR-100"

# ==========================================
# 2. UNIVERSAL EVALUATION & CONFUSION MATRIX PLOT
# ==========================================
def plot_confusion_matrix(tp, tn, fp, fn, save_dir):
    """Draws a beautiful 2x2 Confusion Matrix using pure Matplotlib."""
    conf_matrix = np.array([[tn, fp], 
                            [fn, tp]])
    
    fig, ax = plt.subplots(figsize=(6, 6))
    cax = ax.matshow(conf_matrix, cmap=plt.cm.Blues, alpha=0.7)
    
    # Add text annotations to the boxes
    for i in range(conf_matrix.shape[0]):
        for j in range(conf_matrix.shape[1]):
            # Format large numbers with commas
            val_str = f"{int(conf_matrix[i, j]):,}"
            ax.text(x=j, y=i, s=val_str, va='center', ha='center', size=14, weight='bold', color='black')
    
    plt.title(f"Pixel-Level Confusion Matrix ({DATASET_NAME})", fontsize=14, pad=20, weight='bold')
    plt.xlabel('Predicted Pixels', fontsize=12)
    plt.ylabel('Actual Pixels', fontsize=12)
    
    # Set tick labels
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['Background (0)', 'Ink (1)'])
    ax.set_yticklabels(['Background (0)', 'Ink (1)'])
    
    plt.tight_layout()
    
    plot_path = os.path.join(save_dir, f"confusion_matrix_{DATASET_NAME}.png")
    plt.savefig(plot_path, dpi=300)
    print(f"Confusion Matrix saved to: {plot_path}")
    plt.show()

def evaluate_model(model, test_loader, log_path="./output/evaluation_logs.csv", save_dir="./output"):
    device = model.device
    model.eval()
    crit = nn.MSELoss()
    
    total_mse = 0.0
    total_tp, total_fp, total_fn, total_tn = 0.0, 0.0, 0.0, 0.0
    batches = 0

    print(f"\nEvaluating {DATASET_NAME} on {device}...")
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            out = model(batch_x)
            
            # 1. Base MSE Loss
            loss = crit(out, batch_y)
            total_mse += loss.item()
            
            # 2. Pixel-level Classification (Threshold at 0.5)
            preds = (out > 0.5).float()
            
            total_tp += (preds * batch_y).sum().item()
            total_fp += (preds * (1 - batch_y)).sum().item()
            total_fn += ((1 - preds) * batch_y).sum().item()
            total_tn += ((1 - preds) * (1 - batch_y)).sum().item()
            
            batches += 1

    # Math processing
    avg_mse = total_mse / max(batches, 1)
    total_pixels = total_tp + total_tn + total_fp + total_fn
    
    accuracy = (total_tp + total_tn) / total_pixels if total_pixels > 0 else 0.0
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    print("\n" + "="*40)
    print(f"FINAL TEST EVALUATION: {DATASET_NAME}")
    print("="*40)
    print(f"MSE Loss  : {avg_mse:.6f}")
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1_score:.4f}")
    print("="*40)

    # Log to CSV
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    file_exists = os.path.isfile(log_path)
    with open(log_path, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Dataset", "MSE_Loss", "Accuracy", "Precision", "Recall", "F1_Score"])
        writer.writerow([DATASET_NAME, avg_mse, accuracy, precision, recall, f1_score])
        
    print(f"Metrics saved to {log_path}\n")
    
    # Generate the visual Confusion Matrix
    plot_confusion_matrix(total_tp, total_tn, total_fp, total_fn, save_dir)


# ==========================================
# 3. EXECUTION BLOCK
# ==========================================
if __name__ == "__main__":
    # 1. LOAD DATA (Change this function call based on your Switchboard!)
    _, test_loader = get_mnist_dataloaders(batch_size=128)
    
    # 2. INIT MODEL
    model = ActiveModel()
    
    # 3. LOAD TRAINED WEIGHTS
    model_weights = "./output/cifar10_model.pt"
    if os.path.exists(model_weights):
        print(f"Loading trained weights from {model_weights}...")
        model.load_state_dict(torch.load(model_weights, map_location=model.device))
        model.to(model.device)
        
        # 4. EVALUATE
        evaluate_model(model, test_loader)
    else:
        print(f"Error: Could not find {model_weights}. Please run train.py first to train the model!")