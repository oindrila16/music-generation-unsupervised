import os
import sys
import torch
import numpy as np

# Add root project dir to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src import config
from src.models.autoencoder import LSTMAutoencoder
from src.models.vae import LSTM_VAE
from src.models.transformer import MusicTransformer
from src.evaluation.metrics import get_pitch_histogram, rhythm_diversity_score

def generate():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    models_to_test = [
        ('AE', os.path.join(config.BASE_DIR, 'models_saved', 'autoencoder.pth')),
        ('VAE', os.path.join(config.BASE_DIR, 'models_saved', 'vae.pth')),
        ('Transformer', os.path.join(config.BASE_DIR, 'models_saved', 'transformer.pth')),
        ('RLHF', os.path.join(config.BASE_DIR, 'models_saved', 'rlhf_transformer.pth')),
    ]
    
    seq_len = config.SEQUENCE_LENGTH
    
    for model_name, model_path in models_to_test:
        if not os.path.exists(model_path):
            print(f"{model_name} model not found at {model_path}.")
            continue
            
        print(f"\n--- Generating with {model_name} ---")
        
        # Instantiate correct architecture
        if model_name == 'AE':
            model = LSTMAutoencoder(input_dim=config.INPUT_DIM, hidden_dim=config.HIDDEN_DIM, num_layers=config.NUM_LAYERS).to(device)
        elif model_name == 'VAE':
            model = LSTM_VAE(input_dim=config.INPUT_DIM, hidden_dim=config.HIDDEN_DIM, num_layers=config.NUM_LAYERS).to(device)
        else: # Transformer / RLHF
            model = MusicTransformer(input_dim=config.INPUT_DIM, hidden_dim=config.HIDDEN_DIM, nhead=4, num_layers=config.NUM_LAYERS).to(device)
            
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.eval()
        
        num_samples = 2
        with torch.no_grad():
            for i in range(num_samples):
                if model_name in ['AE', 'VAE']:
                    z = torch.randn(1, config.HIDDEN_DIM).to(device)
                    if model_name == 'AE':
                        z_repeated = z.unsqueeze(1).repeat(1, seq_len, 1)
                        decoded_out, _ = model.decoder(z_repeated)
                        reconstruction = model.fc_out(decoded_out)
                    else:
                        reconstruction = model.decode(z, seq_len)
                else: 
                    # Autoregressive setup seed
                    src = torch.randn(1, seq_len, config.INPUT_DIM).to(device)
                    reconstruction = model(src)
                
                generated_tensor = reconstruction.squeeze(0).cpu()
                save_path = os.path.join(config.GENERATED_MIDIS_DIR, f"{model_name.lower()}_sample_{i+1}.pt")
                torch.save(generated_tensor, save_path)
                
                # Metric
                hist = get_pitch_histogram(generated_tensor)
                durations = generated_tensor[:, 1].tolist()
                rd_score = rhythm_diversity_score(durations)
                
                print(f"{model_name} Sample {i+1} saved -> Rhythm Score: {rd_score:.4f}")

if __name__ == "__main__":
    generate()
