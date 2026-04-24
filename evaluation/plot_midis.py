import os
import torch
import matplotlib.pyplot as plt
import numpy as np

# Adjust base dir for script location inside the project
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GENERATED_DIR = os.path.join(BASE_DIR, 'outputs', 'generated_midis')
PLOT_DIR = os.path.join(BASE_DIR, 'outputs', 'plots')

os.makedirs(PLOT_DIR, exist_ok=True)

def plot_piano_roll(tensor_path, save_name):
    if not os.path.exists(tensor_path):
        return
        
    tensor = torch.load(tensor_path)
    # Tensor shape is [seq_len, 4]. Assume index 0 is pitch (0-127), we plot time vs pitch.
    seq_len = tensor.shape[0]
    time_steps = np.arange(seq_len)
    
    # Simple proxy: Just take magnitude or absolute value mod 127 to simulate pitches
    pitches = torch.abs(tensor[:, 0]).numpy() % 127
    
    plt.figure(figsize=(10, 4))
    plt.scatter(time_steps, pitches, color='blue', s=10)
    plt.title(f"Generated Piano Roll: {save_name}")
    plt.xlabel("Time steps")
    plt.ylabel("Pitch (0-127 proxy)")
    plt.grid(True)
    
    out_path = os.path.join(PLOT_DIR, f"{save_name}.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Plot saved to {out_path}")

def generate_all_plots():
    for f in os.listdir(GENERATED_DIR):
        if f.endswith('.pt'):
            tensor_path = os.path.join(GENERATED_DIR, f)
            save_name = f.replace('.pt', '')
            plot_piano_roll(tensor_path, save_name)

if __name__ == "__main__":
    generate_all_plots()
