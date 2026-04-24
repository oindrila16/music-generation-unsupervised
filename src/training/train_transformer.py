import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim

# Add root project dir to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src import config
from src.preprocessing.midi_parser import get_dataloader
from src.models.transformer import MusicTransformer

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    data_path = os.path.join(config.TRAIN_TEST_SPLIT_DIR, 'train.pt')
    dataloader = get_dataloader(data_path, batch_size=config.BATCH_SIZE)
    if dataloader is None:
        return

    model = MusicTransformer(input_dim=config.INPUT_DIM, 
                             hidden_dim=config.HIDDEN_DIM, 
                             nhead=4,
                             num_layers=config.NUM_LAYERS).to(device)
                             
    # Since we use continuous inputs, we use MSE (or we could use CrossEntropy for tokens)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    
    print("Starting Transformer training...")
    for epoch in range(1, config.NUM_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        
        for batch in dataloader:
            batch = batch.to(device)
            # Autoregressive target: predict next element
            src = batch[:, :-1, :] # All but last
            tgt = batch[:, 1:, :]  # All but first
            
            optimizer.zero_grad()
            output = model(src)
            loss = criterion(output, tgt)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(dataloader)
        # Approximate Perplexity via MSE proxy exp(MSE)
        ppl = torch.exp(torch.tensor(avg_loss))
        print(f"Epoch [{epoch}/{config.NUM_EPOCHS}], Loss: {avg_loss:.4f}, Approx PPL: {ppl:.4f}")
        
    print("Transformer Training complete. Saving model...")
    os.makedirs(os.path.join(config.BASE_DIR, 'models_saved'), exist_ok=True)
    torch.save(model.state_dict(), os.path.join(config.BASE_DIR, 'models_saved', 'transformer.pth'))
    print("Model saved to models_saved/transformer.pth")

if __name__ == "__main__":
    train()
