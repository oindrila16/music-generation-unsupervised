import os
import sys
import torch
import torch.optim as optim

# Add root project dir to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src import config
from src.preprocessing.midi_parser import get_dataloader
from src.models.vae import LSTM_VAE, vae_loss_function

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Using the train.pt file for training
    data_path = os.path.join(config.TRAIN_TEST_SPLIT_DIR, 'train.pt')
    dataloader = get_dataloader(data_path, batch_size=config.BATCH_SIZE)
    if dataloader is None:
        print(f"Data not found at {data_path}. Please check data setup.")
        return

    model = LSTM_VAE(input_dim=config.INPUT_DIM, 
                     hidden_dim=config.HIDDEN_DIM, 
                     num_layers=config.NUM_LAYERS).to(device)
                     
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    
    print("Starting VAE training...")
    for epoch in range(1, config.NUM_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_mse = 0.0
        total_kld = 0.0
        
        for batch in dataloader:
            batch = batch.to(device)
            
            optimizer.zero_grad()
            recon_batch, mu, logvar = model(batch)
            loss, mse, kld = vae_loss_function(recon_batch, batch, mu, logvar, beta=0.1)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_mse += mse.item()
            total_kld += kld.item()
            
        avg_loss = total_loss / len(dataloader.dataset)
        avg_mse = total_mse / len(dataloader.dataset)
        avg_kld = total_kld / len(dataloader.dataset)
        
        print(f"Epoch [{epoch}/{config.NUM_EPOCHS}], Loss: {avg_loss:.4f} (MSE: {avg_mse:.4f}, KLD: {avg_kld:.4f})")
        
    print("VAE Training complete. Saving model...")
    os.makedirs(os.path.join(config.BASE_DIR, 'models_saved'), exist_ok=True)
    torch.save(model.state_dict(), os.path.join(config.BASE_DIR, 'models_saved', 'vae.pth'))
    print("Model saved to models_saved/vae.pth")

if __name__ == "__main__":
    train()
