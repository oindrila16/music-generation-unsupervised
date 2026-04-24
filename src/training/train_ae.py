import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim

# Add root project dir to path so we can import src
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src import config
from src.preprocessing.midi_parser import get_dataloader
from src.models.autoencoder import LSTMAutoencoder

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # We will use train.pt for training.
    data_path = os.path.join(config.TRAIN_TEST_SPLIT_DIR, 'train.pt')
    
    dataloader = get_dataloader(data_path, batch_size=config.BATCH_SIZE)
    if dataloader is None:
        print(f"Data not found at {data_path}. Please check data setup.")
        return

    model = LSTMAutoencoder(input_dim=config.INPUT_DIM, 
                            hidden_dim=config.HIDDEN_DIM, 
                            num_layers=config.NUM_LAYERS).to(device)
                            
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    
    print("Starting training...")
    for epoch in range(1, config.NUM_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch in dataloader:
            batch = batch.to(device)
            
            optimizer.zero_grad()
            reconstructed = model(batch)
            loss = criterion(reconstructed, batch)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch}/{config.NUM_EPOCHS}], Loss: {avg_loss:.4f}")
        
    print("Training complete. Saving model...")
    os.makedirs(os.path.join(config.BASE_DIR, 'models_saved'), exist_ok=True)
    torch.save(model.state_dict(), os.path.join(config.BASE_DIR, 'models_saved', 'autoencoder.pth'))
    print("Model saved to models_saved/autoencoder.pth")

if __name__ == "__main__":
    train()
