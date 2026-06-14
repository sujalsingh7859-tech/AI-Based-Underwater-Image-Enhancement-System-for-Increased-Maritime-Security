import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    SECRET_KEY = os.getenv('SECRET_KEY', 'aqua-enhancer-secret-key-2025')
    UPLOAD_FOLDER = 'static/uploads'
    ENHANCED_FOLDER = 'static/enhanced'
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50MB max file size
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'gif'}
    
    # Model path (generator only)
    GENERATOR_PATH = 'models/G_epoch_30.pth'
    
    # Model configuration
    MODEL_INPUT_SIZE = 64  # SRTransGAN expects 64x64 input
    MODEL_OUTPUT_SIZE = 128  # SRTransGAN outputs 128x128 (2x super-resolution)
    
    # Ensure directories exist
    for folder in [UPLOAD_FOLDER, ENHANCED_FOLDER, 'models']:
        os.makedirs(folder, exist_ok=True)