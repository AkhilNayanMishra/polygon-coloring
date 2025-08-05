# In dataset.py

import os
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class PolygonDataset(Dataset):
    def __init__(self, data_dir: str, image_size: int = 128, color_to_idx: dict = None): # MODIFIED
        self.image_size = image_size
        self.input_dir = os.path.join(data_dir, 'inputs')
        self.output_dir = os.path.join(data_dir, 'outputs')
        
        self.samples = []
        
        # --- MODIFIED BLOCK START ---
        # If a color map is not provided, create one
        if color_to_idx is None:
            all_colors = set()
            # Scan to build the color map
            for output_filename in os.listdir(self.output_dir):
                if not output_filename.endswith('.png'):
                    continue
                try:
                    color, _ = output_filename.split('_', 1)
                    all_colors.add(color)
                except ValueError:
                    continue
            
            # Create a consistent mapping from color name to index
            sorted_colors = sorted(list(all_colors))
            self.color_to_idx = {color: i for i, color in enumerate(sorted_colors)}
        else:
            # If a color map is provided, use it
            self.color_to_idx = color_to_idx
        # --- MODIFIED BLOCK END ---

        self.num_colors = len(self.color_to_idx)

        # Scan the outputs directory to build the dataset samples
        for output_filename in os.listdir(self.output_dir):
            if not output_filename.endswith('.png'):
                continue
            try:
                color, shape_with_ext = output_filename.split('_', 1)
                input_filename = shape_with_ext
            except ValueError:
                continue

            # We only add the sample if its color is in our map
            if color in self.color_to_idx:
                input_path = os.path.join(self.input_dir, input_filename)
                output_path = os.path.join(self.output_dir, output_filename)
                if os.path.exists(input_path):
                    self.samples.append({
                        "input_path": input_path,
                        "output_path": output_path,
                        "color": color
                    })
        
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample_info = self.samples[idx]
        
        input_image = Image.open(sample_info["input_path"]).convert("RGB")
        output_image = Image.open(sample_info["output_path"]).convert("RGB")
        
        input_tensor = self.transform(input_image)
        output_tensor = self.transform(output_image)
        
        color_name = sample_info["color"]
        color_idx = self.color_to_idx[color_name]
        color_vector = torch.zeros(self.num_colors)
        color_vector[color_idx] = 1.0
        
        return {
            "input_image": input_tensor,
            "color_vector": color_vector,
            "output_image": output_tensor
        }