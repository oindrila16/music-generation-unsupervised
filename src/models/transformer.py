import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1) # [seq_len, 1, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x is [seq_len, batch_size, d_model]
        x = x + self.pe[:x.size(0), :]
        return x

class MusicTransformer(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=64, nhead=4, num_layers=2):
        super(MusicTransformer, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # We project the 4 continuous input features to hidden_dim
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        self.pos_encoder = PositionalEncoding(hidden_dim)
        
        encoder_layers = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nhead, dim_feedforward=256)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        
        self.fc_out = nn.Linear(hidden_dim, input_dim)
        
    def generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, src):
        # src: [batch_size, seq_len, input_dim]
        # Transformer expects [seq_len, batch_size, d_model] by default
        src = src.transpose(0, 1)
        
        src = self.input_proj(src) * math.sqrt(self.hidden_dim)
        src = self.pos_encoder(src)
        
        mask = self.generate_square_subsequent_mask(src.size(0)).to(src.device)
        
        output = self.transformer_encoder(src, mask)
        
        # Map back to vocab or continuous features
        output = self.fc_out(output)
        
        # Return [batch_size, seq_len, input_dim]
        return output.transpose(0, 1)
