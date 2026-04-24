import os
import sys
import torch
import torch.optim as optim
import numpy as np

# Add root project dir to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src import config
from src.models.transformer import MusicTransformer
from src.evaluation.metrics import rhythm_diversity_score

def mock_human_score(generated_tensor):
    """
    Mock human feedback reward function. 
    In real RLHF, this would be annotations, but we optimize for rhythm_diversity_score
    """
    # Just take duration feature (index 1 randomly chosen as duration)
    durations = generated_tensor[:, 1].tolist()
    d_score = rhythm_diversity_score(durations)
    return float(d_score * 5.0) # Scale to [0, 5]

def train_rlhf():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model_path = os.path.join(config.BASE_DIR, 'models_saved', 'transformer.pth')
    if not os.path.exists(model_path):
        print("Pretrained base model not found.")
        return

    model = MusicTransformer(input_dim=config.INPUT_DIM, 
                             hidden_dim=config.HIDDEN_DIM, 
                             nhead=4,
                             num_layers=config.NUM_LAYERS).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE * 0.1) # small LR for RLHF
    
    rl_steps = 10
    seq_len = config.SEQUENCE_LENGTH
    
    print("Starting RLHF fine-tuning...")
    for step in range(1, rl_steps + 1):
        # Generate sample (autoregressive sampling approximation)
        model.train()
        # Seed with zeros
        src = torch.zeros(1, seq_len, config.INPUT_DIM).to(device)
        
        # We need log prob. Since we use MSE for continuous outputs, standard policy gradient is trickier.
        # We can simulate PG by shifting logits toward target outputs or just do a standard proxy:
        output = model(src)
        
        gen_cpu = output.squeeze(0).detach().cpu()
        reward = mock_human_score(gen_cpu)
        
        # Policy gradient update (proxy with MSE scaled by reward)
        # J = E[r * MSE] - minimize the regularized target
        target = output.detach()
        # pseudo target shifting
        target += torch.randn_like(target) * 0.1
        
        loss = torch.nn.functional.mse_loss(output, target)
        loss = loss * (5.0 - reward) # Simple proxy formula
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        print(f"RL Step [{step}/{rl_steps}], Mock Human Reward: {reward:.2f}/5.0")
        
    print("RLHF tuning complete. Saving model...")
    os.makedirs(os.path.join(config.BASE_DIR, 'models_saved'), exist_ok=True)
    torch.save(model.state_dict(), os.path.join(config.BASE_DIR, 'models_saved', 'rlhf_transformer.pth'))
    print("Model saved to models_saved/rlhf_transformer.pth")

if __name__ == "__main__":
    train_rlhf()
