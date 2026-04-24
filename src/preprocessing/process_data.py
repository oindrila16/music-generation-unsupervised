import sys
import os
import torch

# Add root project dir to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src import config
from src.preprocessing.tokenizer import tokenize_directory

def process_and_split():
    dataset_tensor = tokenize_directory(config.RAW_MIDI_DIR, max_files_per_genre=10, sequence_length=config.SEQUENCE_LENGTH)
    
    if dataset_tensor is None:
        print("No MIDI files processed!")
        return
        
    n_samples = dataset_tensor.shape[0]
    train_size = int(0.8 * n_samples)
    
    # Shuffle indices
    indices = torch.randperm(n_samples)
    train_indices = indices[:train_size]
    test_indices = indices[train_size:]
    
    train_tensor = dataset_tensor[train_indices]
    test_tensor = dataset_tensor[test_indices]
    
    train_path = os.path.join(config.TRAIN_TEST_SPLIT_DIR, 'train.pt')
    test_path = os.path.join(config.TRAIN_TEST_SPLIT_DIR, 'test.pt')
    
    torch.save(train_tensor, train_path)
    torch.save(test_tensor, test_path)
    
    print(f"Processed {n_samples} total sequences.")
    print(f"Saved {train_tensor.shape[0]} to {train_path}")
    print(f"Saved {test_tensor.shape[0]} to {test_path}")

if __name__ == "__main__":
    process_and_split()
