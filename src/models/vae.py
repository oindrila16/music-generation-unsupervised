import torch
import torch.nn as nn
import torch.nn.functional as F

class LSTM_VAE(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=64, num_layers=2):
        super(LSTM_VAE, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.input_dim = input_dim
        
        # Encoder
        self.encoder = nn.LSTM(input_size=input_dim, 
                               hidden_size=hidden_dim, 
                               num_layers=num_layers, 
                               batch_first=True)
                               
        # VAE latent projections
        self.fc_mu = nn.Linear(hidden_dim, hidden_dim)
        self.fc_logvar = nn.Linear(hidden_dim, hidden_dim)
        
        # Decoder
        self.decoder = nn.LSTM(input_size=hidden_dim,
                               hidden_size=hidden_dim,
                               num_layers=num_layers,
                               batch_first=True)
                               
        self.fc_out = nn.Linear(hidden_dim, input_dim)
        
    def encode(self, x):
        _, (h_n, c_n) = self.encoder(x)
        # Use top layer context
        h_enc = h_n[-1]
        
        mu = self.fc_mu(h_enc)
        logvar = self.fc_logvar(h_enc)
        return mu, logvar
        
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
        
    def decode(self, z, seq_len):
        z_repeated = z.unsqueeze(1).repeat(1, seq_len, 1)
        decoded_out, _ = self.decoder(z_repeated)
        return self.fc_out(decoded_out)

    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decode(z, seq_len)
        return reconstruction, mu, logvar

def vae_loss_function(recon_x, x, mu, logvar, beta=1.0):
    # Mean Squared Error for reconstruction (since input is continuous values)
    MSE = F.mse_loss(recon_x, x, reduction='sum')
    # KL Divergence
    # 0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return MSE + beta * KLD, MSE, KLD
