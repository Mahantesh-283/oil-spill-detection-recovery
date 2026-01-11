import torch
from torch.utils.data import DataLoader
from data_loader import get_combined_loader
from model import DualBranchDetector

# 1. Hardware Check
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Training Parameters
EPOCHS = 50
BATCH_SIZE = 8 # Reduced for better stability on single GPU

def start_training():
    print(f"Starting Training Engine on: {DEVICE}")
    
    # Load Model (Proposed Dual-Branch CNN-ViT)
    model = DualBranchDetector().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = torch.nn.BCELoss()

    # Load Data (PALSAR + Sentinel)
    train_dataset = get_combined_loader()
    
    # WINDOWS FIX: num_workers=0 prevents the "silent hang"
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=0, 
        pin_memory=True
    )

    print(f"Dataset Size: {len(train_dataset)} images found.")

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        
        # Batch Loop with Progress Tracking
        for i, (images, masks) in enumerate(train_loader):
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            if (i + 1) % 5 == 0:
                print(f"Epoch [{epoch+1}/{EPOCHS}], Batch [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}")
        
        avg_loss = running_loss / len(train_loader)
        print(f"==> Epoch {epoch+1} Complete. Average Loss: {avg_loss:.4f}")

    # Save Model for Thickness Module
    torch.save(model.state_dict(), "oil_spill_model_final.pth")
    print("Project Training Successful. Model weights saved.")

# MANDATORY GUARD: Prevents infinite loops on Windows
if __name__ == "__main__":
    start_training()