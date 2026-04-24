import torch
import torch.nn as nn

class SimpleDiffusion(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )
        
    def forward(self, x, t):
        # A mock forward pass for demonstration purposes.
        # t can be mapped into an embedding, but we simplify here.
        return self.net(x)
