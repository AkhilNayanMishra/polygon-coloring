import torch
from PIL import Image
from torchvision import transforms
import os
import sys

# Add the src directory to the Python path to allow importing 'model'
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model import ConditionalUNet

# --- Configuration ---
# Correct paths based on your directory structure
MODEL_PATH = 'polygon_unet.pth'  # Model is in the root folder
INPUT_IMAGE_PATH = 'dataset/validation/inputs/triangle.png' # Path from the root
OUTPUT_DIR = 'outputs' # Use the existing outputs folder in the root
TEST_COLOR = 'blue'  # The color you want to generate
IMAGE_SIZE = 128

# IMPORTANT: This map MUST match the one created by your training dataset.
# You had 8 unique colors. List them here in alphabetical order.
COLOR_MAP = {
    'black': 0,
    'blue': 1,
    'cyan': 2,
    'green': 3,
    'purple': 4,
    'red': 5,
    'white': 6,
    'yellow': 7
}
NUM_COLORS = len(COLOR_MAP)


def test_single_image():
    """Loads the trained model and runs inference on a single image and color."""
    
    # --- Setup ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Create a descriptive output filename
    shape_name = os.path.splitext(os.path.basename(INPUT_IMAGE_PATH))[0]
    output_filename = f"{TEST_COLOR}_{shape_name}.png"
    output_image_path = os.path.join(OUTPUT_DIR, output_filename)

    # --- Load Model ---
    print(f"Loading model from {MODEL_PATH}...")
    model = ConditionalUNet(in_channels=3, out_channels=3, num_colors=NUM_COLORS)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval() # Set the model to evaluation mode

    # --- Prepare Image ---
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    try:
        input_image = Image.open(INPUT_IMAGE_PATH).convert("RGB")
    except FileNotFoundError:
        print(f"Error: Input image not found at {INPUT_IMAGE_PATH}")
        print("Please ensure you are running the script from the 'POLYGON-COLORONG' root directory.")
        return

    input_tensor = transform(input_image).unsqueeze(0).to(device) # Add batch dimension

    # --- Prepare Color Vector ---
    if TEST_COLOR not in COLOR_MAP:
        print(f"Error: Color '{TEST_COLOR}' is not in the COLOR_MAP.")
        print(f"Available colors are: {list(COLOR_MAP.keys())}")
        return
        
    color_idx = COLOR_MAP[TEST_COLOR]
    color_vector = torch.zeros(1, NUM_COLORS, device=device) # Add batch dimension
    color_vector[0, color_idx] = 1.0

    # --- Run Inference ---
    print(f"Generating image for shape '{shape_name}' with color '{TEST_COLOR}'...")
    with torch.no_grad():
        generated_tensor = model(input_tensor, color_vector)

    # --- Save Output ---
    # Un-normalize and convert to PIL Image
    generated_tensor = generated_tensor.squeeze(0).cpu() # Remove batch dimension
    generated_tensor = generated_tensor * 0.5 + 0.5 # Un-normalize from [-1, 1] to [0, 1]
    
    output_image = transforms.ToPILImage()(generated_tensor)
    output_image.save(output_image_path)
    
    print(f"\nSuccess! Generated image saved to '{output_image_path}'")


if __name__ == '__main__':
    test_single_image()