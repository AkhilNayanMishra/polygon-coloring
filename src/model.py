import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    """A block of two convolutional layers with batch norm and ReLU activation."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)

class ConditionalUNet(nn.Module):
    """
    A UNet architecture conditioned on a color vector. The color information
    is injected into the bottleneck of the network.
    """
    def __init__(self, in_channels: int, out_channels: int, num_colors: int):
        super(ConditionalUNet, self).__init__()

        # Encoder Path
        self.inc = DoubleConv(in_channels, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
        
        # Bottleneck
        self.bottleneck_conv = nn.Sequential(nn.MaxPool2d(2), DoubleConv(512, 1024))
        
        # Color Conditioner
        # Projects the one-hot color vector to match the bottleneck feature channels.
        # --- CORRECTED LINE 1 ---
        self.color_conditioner = nn.Linear(num_colors, 1024)

        # Decoder Path
        # --- CORRECTED LINE 2 ---
        # Input is now 1024 (bottleneck) + 1024 (color) = 2048 channels.
        self.up1 = nn.ConvTranspose2d(2048, 512, kernel_size=2, stride=2)
        self.dec_conv1 = DoubleConv(1024, 512)
        
        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec_conv2 = DoubleConv(512, 256)
        
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec_conv3 = DoubleConv(256, 128)
        
        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec_conv4 = DoubleConv(128, 64)

        # Output Layer
        self.out_conv = nn.Conv2d(64, out_channels, kernel_size=1)
        self.tanh = nn.Tanh()

    def forward(self, image: torch.Tensor, color_vector: torch.Tensor) -> torch.Tensor:
        # Encoder
        x1 = self.inc(image)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        
        # Bottleneck
        bottleneck_features = self.bottleneck_conv(x4)
        
        # --- Conditioning Step ---
        # Project the color vector and reshape it to match the spatial dimensions
        color_embedding = self.color_conditioner(color_vector)
        color_embedding = color_embedding.unsqueeze(-1).unsqueeze(-1)
        h, w = bottleneck_features.shape[2], bottleneck_features.shape[3]
        expanded_color = color_embedding.expand(-1, -1, h, w)
        
        # Concatenate color information with image features
        conditioned_features = torch.cat((bottleneck_features, expanded_color), dim=1)
        
        # Decoder
        d1 = self.up1(conditioned_features)
        d1 = torch.cat([d1, x4], dim=1) # Skip connection
        d1 = self.dec_conv1(d1)
        
        d2 = self.up2(d1)
        d2 = torch.cat([d2, x3], dim=1) # Skip connection
        d2 = self.dec_conv2(d2)

        d3 = self.up3(d2)
        d3 = torch.cat([d3, x2], dim=1) # Skip connection
        d3 = self.dec_conv3(d3)

        d4 = self.up4(d3)
        d4 = torch.cat([d4, x1], dim=1) # Skip connection
        d4 = self.dec_conv4(d4)

        logits = self.out_conv(d4)
        return self.tanh(logits) # Output in [-1, 1] range