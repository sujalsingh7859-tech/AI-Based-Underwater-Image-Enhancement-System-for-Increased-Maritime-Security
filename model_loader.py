import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms
import numpy as np
import cv2
import os
from einops import rearrange, repeat
import numbers

# Layer Norm
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x,h,w):
    return rearrange(x, 'b (h w) c -> b c h w',h=h,w=w)

class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma+1e-5) * self.weight

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias

class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type =='BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)

# Gated-Dconv Feed-Forward Network (GDFN)
class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim*ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3, stride=1, padding=1, groups=hidden_features*2, bias=bias)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x

# Multi-DConv Head Transposed Self-Attention (MDTA)
class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b,c,h,w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q,k,v = qkv.chunk(3, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out

class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(TransformerBlock, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

# Overlapped image patch embedding with 3x3 Conv
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        x = self.proj(x)
        return x

# Resizing modules
class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat//2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)

class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat*2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)

# SRTransGAN Generator - Main Model
class SRTransG(nn.Module):
    def __init__(self,
        inp_channels=3,
        out_channels=3,
        dim = 48,
        num_blocks = [2,4,4,8],
        num_refinement_blocks = 4,
        heads = [1,2,4,8],
        ffn_expansion_factor = 2.66,
        bias = False,
        LayerNorm_type = 'WithBias',
    ):
        super(SRTransG, self).__init__()

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)

        self.encoder_level1 = nn.Sequential(*[TransformerBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])

        self.down1_2 = Downsample(dim)
        self.encoder_level2 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])])

        self.down2_3 = Downsample(int(dim*2**1))
        self.encoder_level3 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])])

        self.down3_4 = Downsample(int(dim*2**2))
        self.latent = nn.Sequential(*[TransformerBlock(dim=int(dim*2**3), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[3])])

        self.up4_3 = Upsample(int(dim*2**3))
        self.reduce_chan_level3 = nn.Conv2d(int(dim*2**3), int(dim*2**2), kernel_size=1, bias=bias)
        self.decoder_level3 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])])

        self.up3_2 = Upsample(int(dim*2**2))
        self.reduce_chan_level2 = nn.Conv2d(int(dim*2**2), int(dim*2**1), kernel_size=1, bias=bias)
        self.decoder_level2 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])])
        self.reduce_chan_level1 = nn.Conv2d(int(dim*2**1), int(dim*2**0), kernel_size=1, bias=bias)

        self.up2_1 = Upsample(int(dim*2**1))
        self.decoder_level1 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**0), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])

        self.up1_0 = Upsample(int(dim*2**0))
        self.reduce_chan_level0 = nn.Conv2d(int(dim*2**0), int(dim*2**-1), kernel_size=1, bias=bias)
        self.decoder_level0 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**-1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])

        self.refinement_modified = nn.Sequential(*[TransformerBlock(dim=int(dim*2**-1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_refinement_blocks)])

        self.output = nn.Conv2d(int(dim*2**-1), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, inp_img):
        inp_enc_level1 = self.patch_embed(inp_img)
        out_enc_level1 = self.encoder_level1(inp_enc_level1)

        inp_enc_level2 = self.down1_2(out_enc_level1)
        out_enc_level2 = self.encoder_level2(inp_enc_level2)

        inp_enc_level3 = self.down2_3(out_enc_level2)
        out_enc_level3 = self.encoder_level3(inp_enc_level3)

        inp_enc_level4 = self.down3_4(out_enc_level3)
        latent = self.latent(inp_enc_level4)

        inp_dec_level3 = self.up4_3(latent)
        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], 1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)
        out_dec_level3 = self.decoder_level3(inp_dec_level3)

        inp_dec_level2 = self.up3_2(out_dec_level3)
        out_enc_level3up = self.up3_2(out_enc_level3)
        inp_enc_level2_3 = torch.cat([out_enc_level3up, out_enc_level2], 1)
        inp_enc_level2_3_reduced = self.reduce_chan_level2(inp_enc_level2_3)
        inp_dec_level2 = torch.cat([inp_dec_level2, inp_enc_level2_3_reduced], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        out_dec_level2 = self.decoder_level2(inp_dec_level2)

        inp_dec_level1 = self.up2_1(out_dec_level2)
        out_enc_level2up = self.up2_1(out_enc_level2)
        inp_enc_level1_2 = torch.cat([out_enc_level2up, out_enc_level1], 1)
        inp_enc_level1_2_reduced = self.reduce_chan_level1(inp_enc_level1_2)
        inp_dec_level1 = torch.cat([inp_dec_level1, inp_enc_level1_2_reduced], 1)
        inp_dec_level1 = self.reduce_chan_level1(inp_dec_level1)
        out_dec_level1 = self.decoder_level1(inp_dec_level1)

        inp_dec_level0 = self.up1_0(out_dec_level1)
        out_enc_level1up = self.up1_0(out_enc_level1)
        inp_dec_level0 = torch.cat([inp_dec_level0, out_enc_level1up], 1)
        inp_dec_level0 = self.reduce_chan_level0(inp_dec_level0)
        out_dec_level0 = self.decoder_level0(inp_dec_level0)

        out_dec_level0 = self.refinement_modified(out_dec_level0)
        out_dec_level0 = self.output(out_dec_level0) + nn.Upsample(scale_factor=2)(inp_img)

        return out_dec_level0

def load_generator(model_path):
    """Load the trained generator model"""
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")
        
        # Initialize model
        generator = SRTransG()
        
        # Load state dict
        print(f"Loading generator model from: {model_path}")
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                generator.load_state_dict(checkpoint['model_state_dict'])
                print(f"✓ Generator loaded from checkpoint")
                print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
                print(f"  PSNR: {checkpoint.get('psnr', 'N/A')}")
                print(f"  SSIM: {checkpoint.get('ssim', 'N/A')}")
            elif 'state_dict' in checkpoint:
                generator.load_state_dict(checkpoint['state_dict'])
                print(f"✓ Generator loaded (state_dict format)")
            else:
                # Try to load as direct state dict
                generator.load_state_dict(checkpoint)
                print(f"✓ Generator loaded (direct state_dict)")
        else:
            # Direct state dict
            generator.load_state_dict(checkpoint)
            print(f"✓ Generator loaded (direct state_dict)")
        
        generator.to(device)
        generator.eval()
        
        print(f"✓ Generator model loaded successfully on {device}")
        return generator, device
        
    except Exception as e:
        print(f"✗ Error loading generator model: {e}")
        raise e

def preprocess_image(image_path, device, input_size=64):
    """Preprocess image for SRTransGAN model input"""
    try:
        # Read image
        image = Image.open(image_path).convert('RGB')
        original_size = image.size  # (width, height)
        
        # Resize to model input size (64x64 for LSUI dataset)
        # Use BICUBIC interpolation as in your training
        image_resized = image.resize((input_size, input_size), Image.BICUBIC)
        
        # Convert to numpy and normalize to [0, 1]
        image_np = np.array(image_resized).astype(np.float32) / 255.0
        
        # Convert to tensor: (H, W, C) -> (C, H, W)
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).float()
        
        # Add batch dimension
        image_tensor = image_tensor.unsqueeze(0).to(device)
        
        print(f"✓ Preprocessed image: {original_size} -> {input_size}x{input_size}")
        return image_tensor, original_size
        
    except Exception as e:
        print(f"✗ Error preprocessing image: {e}")
        raise e

def postprocess_output(output_tensor, original_size):
    """Convert SRTransGAN output back to image"""
    try:
        # Remove batch dimension
        output_tensor = output_tensor.squeeze(0).cpu().detach()
        
        # Clamp values to [0, 1]
        output_tensor = torch.clamp(output_tensor, 0, 1)
        
        # Convert to numpy: (C, H, W) -> (H, W, C)
        output_np = output_tensor.permute(1, 2, 0).numpy()
        
        # Convert to 0-255 uint8
        output_np = (output_np * 255).astype(np.uint8)
        
        # Create PIL Image
        enhanced_image = Image.fromarray(output_np)
        
        # Resize to original size if needed
        # Model outputs 128x128 from 64x64 input
        # If original was different, resize appropriately
        if original_size != (128, 128):
            # Calculate scale factor (original was resized to 64x64, then model output 128x128)
            # So final output should be 2x the original relative size
            enhanced_image = enhanced_image.resize(original_size, Image.LANCZOS)
        
        print(f"✓ Postprocessed output to {original_size}")
        return enhanced_image
        
    except Exception as e:
        print(f"✗ Error postprocessing output: {e}")
        raise e

def enhance_image(generator, image_path, device):
    """Enhance a single image using SRTransGAN generator"""
    try:
        print(f"Starting enhancement for: {image_path}")
        
        # Preprocess
        input_tensor, original_size = preprocess_image(image_path, device)
        
        # Forward pass through generator
        print("Running generator forward pass...")
        with torch.no_grad():
            output_tensor = generator(input_tensor)
        
        # Postprocess
        enhanced_image = postprocess_output(output_tensor, original_size)
        
        print("✓ Image enhancement completed")
        return enhanced_image
        
    except Exception as e:
        print(f"✗ Error enhancing image: {e}")
        raise e