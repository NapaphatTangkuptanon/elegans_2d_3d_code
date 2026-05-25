from torch.utils.tensorboard import SummaryWriter
import csv
import os

save_to = "./output"  

os.makedirs(save_to, exist_ok=True)

# PyTorch-style CSV logger
class CSVLoggerCallback:
    def __init__(self, filepath, separator=',', append=False):
        self.filepath = filepath
        self.separator = separator
        self.append = append
        if not append and os.path.exists(filepath):
            os.remove(filepath)

    def log(self, epoch, logs: dict):
        header = not os.path.exists(self.filepath)
        with open(self.filepath, 'a', newline='') as f:
            writer = csv.writer(f, delimiter=self.separator)
            if header:
                writer.writerow(["epoch"] + list(logs.keys()))
            writer.writerow([epoch] + list(logs.values()))