import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

def plot_evaluation_metrics(csv_path="./output/evaluation_logs.csv", save_dir="./output"):
    if not os.path.exists(csv_path):
        print(f"Error: Could not find {csv_path}. Please run evaluate.py first!")
        return

    print(f"Loading evaluation data from {csv_path}...")
    
    # Load the CSV data
    df = pd.read_csv(csv_path)
    
    # If you evaluated the same dataset multiple times, this keeps only the most recent run
    df = df.drop_duplicates(subset=['Dataset'], keep='last')

    # Metrics to plot
    datasets = df['Dataset'].tolist()
    accuracy = df['Accuracy'].tolist()
    precision = df['Precision'].tolist()
    recall = df['Recall'].tolist()
    f1_score = df['F1_Score'].tolist()

    # Set up the bar chart positioning
    x = np.arange(len(datasets))
    width = 0.2  # Width of each bar
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Draw the bars
    rects1 = ax.bar(x - width*1.5, accuracy, width, label='Accuracy', color='#4C72B0')
    rects2 = ax.bar(x - width*0.5, precision, width, label='Precision', color='#55A868')
    rects3 = ax.bar(x + width*0.5, recall, width, label='Recall', color='#C44E52')
    rects4 = ax.bar(x + width*1.5, f1_score, width, label='F1 Score', color='#8172B2')

    # Chart Formatting
    ax.set_ylabel('Score (0.0 to 1.0)', fontsize=12, fontweight='bold')
    ax.set_title('C. elegans Connectome: Cross-Dataset Performance', fontsize=16, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=12, fontweight='bold')
    ax.set_ylim(0, 1.1) # Give room at the top for labels
    
    # Move the legend outside the chart so it doesn't block the bars
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=11)
    
    # Add a subtle grid behind the bars
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle='--', alpha=0.7)

    # Function to attach text labels above each bar
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9, rotation=45)

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)
    autolabel(rects4)

    plt.tight_layout()

    # Save and display
    plot_path = os.path.join(save_dir, "evaluation_comparison_bar_chart.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Success! Evaluation chart saved to: {plot_path}")
    
    plt.show()

if __name__ == "__main__":
    plot_evaluation_metrics()