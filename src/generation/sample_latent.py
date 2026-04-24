import torch

def sample_from_latent(model, num_samples=1, device='cpu'):
    """
    Samples from the VAE latent space using standard normal distribution N(0, I)
    """
    model.eval()
    with torch.no_grad():
        z = torch.randn(num_samples, model.hidden_dim).to(device)
        seq_len = 128
        z_repeated = z.unsqueeze(1).repeat(1, seq_len, 1)
        decoded_out, _ = model.decoder(z_repeated)
        recon = model.fc_out(decoded_out)
    return recon
