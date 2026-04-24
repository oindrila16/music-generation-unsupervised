import torch
import torch.nn as nn

class LSTMAutoencoder(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=64, num_layers=2):
        super(LSTMAutoencoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Encoder
        self.encoder = nn.LSTM(input_size=input_dim, 
                               hidden_size=hidden_dim, 
                               num_layers=num_layers, 
                               batch_first=True)
        
        # Decoder
        self.decoder = nn.LSTM(input_size=hidden_dim,  # Assuming we feed z or previous hidden state
                               hidden_size=hidden_dim,
                               num_layers=num_layers,
                               batch_first=True)
        
        # Output projection back to feature dim
        self.fc_out = nn.Linear(hidden_dim, input_dim)
        
    def forward(self, x):
        # x is [batch_size, seq_len, input_dim]
        batch_size, seq_len, _ = x.size()
        
        # Encode
        _, (h_n, c_n) = self.encoder(x)
        
        # The latent representation z is typically the final hidden state
        # Context vector from top layer
        z = h_n[-1] # [batch, hidden_dim]
        
        # Decode
        # We need to produce seq_len outputs. Easiest way is to repeat z
        z_repeated = z.unsqueeze(1).repeat(1, seq_len, 1) # [batch, seq_len, hidden_dim]
        
        # Decode the repeated context vector
        decoded_out, _ = self.decoder(z_repeated) # [batch, seq_len, hidden_dim]
        
        # Project back to original feature space
        reconstruction = self.fc_out(decoded_out) # [batch, seq_len, input_dim]
        
        return reconstruction
