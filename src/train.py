import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import wandb
from tqdm import tqdm
import os
import argparse

# This allows us to change the number of epochs from the command line
parser = argparse.ArgumentParser()
parser.add_argument('--epochs', type=int, default=100)
args = parser.parse_args()

# This assumes your dataset.py and model.py are in the same 'src' directory
from dataset import PolygonDataset
from model import ConditionalUNet

# --- Configuration ---
LEARNING_RATE = 2e-4
BATCH_SIZE = 16
EPOCHS = args.epochs # Use the value from the command line
IMAGE_SIZE = 128
TRAIN_DATA_DIR = 'dataset/training'
VAL_DATA_DIR = 'dataset/validation'
MODEL_SAVE_PATH = 'polygon_unet.pth'

def main():
    # --- Setup ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # --- Data Loading ---
    train_dataset = PolygonDataset(data_dir=TRAIN_DATA_DIR, image_size=IMAGE_SIZE)
    master_color_map = train_dataset.color_to_idx
    val_dataset = PolygonDataset(data_dir=VAL_DATA_DIR, image_size=IMAGE_SIZE, color_to_idx=master_color_map)
    
    # In Colab, it's safer to set num_workers to 2
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    num_colors = train_dataset.num_colors
    print(f"Dataset Details: Training samples={len(train_dataset)}, Validation samples={len(val_dataset)}, Unique colors={num_colors}")

    # --- Model, Loss, Optimizer ---
    model = ConditionalUNet(in_channels=3, out_channels=3, num_colors=num_colors).to(device)
    criterion = nn.L1Loss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    
    # --- W&B Initialization (Offline Mode) ---
    # This will run entirely locally and not attempt to contact the server, avoiding the 404 error.
    wandb.init(
        mode="offline",
        config={
            "learning_rate": LEARNING_RATE,
            "architecture": "Conditional UNet",
            "dataset": "Polygons",
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "image_size": IMAGE_SIZE
        }
    )

    wandb.watch(model, log="all", log_freq=100)

    # --- Training Loop ---
    print("Starting Training...")
    for epoch in range(EPOCHS):
        model.train()
        total_train_loss = 0.0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=True)
        for batch in progress_bar:
            input_images = batch["input_image"].to(device)
            color_vectors = batch["color_vector"].to(device)
            target_images = batch["output_image"].to(device)

            generated_images = model(input_images, color_vectors)
            loss = criterion(generated_images, target_images)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_train_loss += loss.item()
            progress_bar.set_postfix(train_loss=loss.item())
        
        avg_train_loss = total_train_loss / len(train_loader)
        
        # --- Validation Phase ---
        model.eval()
        total_val_loss = 0.0
        val_samples = []
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                input_images = batch["input_image"].to(device)
                color_vectors = batch["color_vector"].to(device)
                target_images = batch["output_image"].to(device)

                generated_images = model(input_images, color_vectors)
                loss = criterion(generated_images, target_images)
                total_val_loss += loss.item()
                
                if i == 0:
                    inputs = input_images.cpu() * 0.5 + 0.5
                    generated = generated_images.cpu() * 0.5 + 0.5
                    targets = target_images.cpu() * 0.5 + 0.5
                    
                    num_log_images = min(input_images.size(0), 8)
                    for j in range(num_log_images):
                        val_samples.append(wandb.Image(inputs[j], caption=f"Input {j}"))
                        val_samples.append(wandb.Image(generated[j], caption=f"Generated {j}"))
                        val_samples.append(wandb.Image(targets[j], caption=f"Target {j}"))

        avg_val_loss = total_val_loss / len(val_loader)
        
        wandb.log({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "validation_samples": val_samples
        })
        
        print(f"Epoch {epoch+1:03d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

    # --- Save Model ---
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    wandb.finish()
    print(f"\nTraining complete. Model saved to '{MODEL_SAVE_PATH}'")

if __name__ == '__main__':
    main()
