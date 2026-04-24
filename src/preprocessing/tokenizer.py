import os
import glob
import torch
import numpy as np
from src.preprocessing.piano_roll import extract_midi_features
from src import config

def tokenize_directory(midi_dir, max_files_per_genre=10, sequence_length=128):
    """
    Reads MIDI files from directory and returns tokenized tensor.
    """
    genres = [d for d in os.listdir(midi_dir) if os.path.isdir(os.path.join(midi_dir, d))]
    all_data = []
    
    for genre in genres:
        genre_path = os.path.join(midi_dir, genre)
        midi_files = glob.glob(os.path.join(genre_path, '**/*.mid'), recursive=True) + glob.glob(os.path.join(genre_path, '**/*.midi'), recursive=True)
        count = 0
        for md in midi_files:
            if count >= max_files_per_genre:
                break
            feats = extract_midi_features(md, sequence_length=sequence_length)
            if feats is not None:
                all_data.append(feats)
                count += 1
                
    if len(all_data) == 0:
        return None
        
    tensor_data = torch.tensor(np.array(all_data), dtype=torch.float32)
    return tensor_data
