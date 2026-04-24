import torch
from torch.utils.data import Dataset

class MIDIDataset(Dataset):
    def __init__(self, data_path):
        """
        Loads pre-processed PyTorch tensors of shape [N, seq_len, num_features]
        """
        self.data_path = data_path
        # Use a list in case we want to support multiple .pt files
        self.data = []
        if data_path.endswith('.pt'):
            tensor = torch.load(data_path)
            # Ensure float32 for MSE computation
            self.data = tensor.float()
        
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        return self.data[idx]

def get_dataloader(data_path, batch_size=32, shuffle=True):
    dataset = MIDIDataset(data_path)
    # Check if dataset is empty to prevent errors
    if len(dataset) == 0:
        return None
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
