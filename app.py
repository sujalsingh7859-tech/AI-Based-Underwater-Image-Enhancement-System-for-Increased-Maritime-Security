from flask import Flask, request, jsonify, render_template, send_file
from flask_cors import CORS
import os
import secrets
from datetime import datetime
import threading
from werkzeug.utils import secure_filename

from config import Config
from model_loader import load_generator, enhance_image
from utils import allowed_file, resize_image_for_preview
from image_processor import calculate_psnr_ssim

# Initialize Flask app
app = Flask(__name__, static_folder='static', template_folder='templates')
app.config.from_object(Config)
CORS(app)

# Global variables
generator = None
device = None
model_loaded = False
model_loading = False
model_lock = threading.Lock()

def load_model_async():
    """Load the generator model asynchronously"""
    global generator, device, model_loaded, model_loading
    
    with model_lock:
        if model_loaded or model_loading:
            return
        
        model_loading = True
        print("🔧 Starting model loading...")
        
        try:
            generator, device = load_generator(app.config['GENERATOR_PATH'])
            model_loaded = True
            print("✅ SRTransGAN Generator loaded successfully!")
            print(f"  Device: {device}")
            print(f"  Model path: {app.config['GENERATOR_PATH']}")
        except Exception as e:
            print(f"❌ Failed to load generator model: {e}")
            generator = None
            device = None
        finally:
            model_loading = False

# Load model when app starts
print("=" * 60)
print("🚀 Starting Aqua Enhancer Server")
print("=" * 60)
print(f"📁 Upload folder: {os.path.abspath(app.config['UPLOAD_FOLDER'])}")
print(f"✨ Enhanced folder: {os.path.abspath(app.config['ENHANCED_FOLDER'])}")
print(f"🤖 Generator model: {app.config['GENERATOR_PATH']}")
print("=" * 60)

# Load model on startup
load_model_async()

def get_absolute_path(relative_path):
    """Convert relative path to absolute path"""
    # If it's already absolute, return as is
    if os.path.isabs(relative_path):
        return relative_path
    
    # Check if it's a relative path from static folder
    if relative_path.startswith('static/'):
        return os.path.join(app.root_path, relative_path)
    
    # Check if it's just a filename
    upload_folder = app.config['UPLOAD_FOLDER']
    if os.path.exists(os.path.join(upload_folder, relative_path)):
        return os.path.join(upload_folder, relative_path)
    
    # Try multiple locations
    possible_paths = [
        os.path.join(app.root_path, relative_path),
        os.path.join(app.root_path, 'static', relative_path),
        os.path.join(upload_folder, relative_path),
        os.path.join(os.getcwd(), relative_path),
        os.path.join(os.getcwd(), 'static', relative_path)
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            return path
    
    return None

@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html')

@app.route('/api/upload', methods=['POST'])
def upload_file():
    """Handle file upload"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file part'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400
        
        if not allowed_file(file.filename, app.config['ALLOWED_EXTENSIONS']):
            return jsonify({'error': 'File type not allowed. Please upload an image file (png, jpg, jpeg, bmp, gif).'}), 400
        
        # Generate unique filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_ext = os.path.splitext(file.filename)[1].lower()
        unique_filename = f"original_{timestamp}_{secrets.token_hex(4)}{file_ext}"
        
        # Save uploaded file
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)
        
        print(f"✅ File uploaded: {unique_filename}")
        print(f"📁 Saved at: {os.path.abspath(filepath)}")
        
        response_data = {
            'message': 'File uploaded successfully',
            'filename': unique_filename,
            'original_name': file.filename,
            'filepath': filepath,  # Send absolute path
            'absolute_path': os.path.abspath(filepath),
            'filesize': os.path.getsize(filepath),
            'preview_url': f'/static/uploads/{unique_filename}',
            'relative_path': f'static/uploads/{unique_filename}'
        }
        
        return jsonify(response_data), 200
        
    except Exception as e:
        print(f"❌ Upload error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/enhance', methods=['POST'])
def enhance():
    """Enhance the uploaded image using SRTransGAN"""
    try:
        if not model_loaded:
            load_model_async()
            if not model_loaded:
                return jsonify({'error': 'Generator model not loaded. Please check server logs.'}), 500
        
        data = request.json
        print(f"📨 Received enhancement request: {data}")
        
        # Get image path from request
        image_path = data.get('filename')
        
        if not image_path:
            return jsonify({'error': 'No image path provided'}), 400
        print(000)
        # Convert to absolute path
        absolute_path = get_absolute_path(image_path)
        print(absolute_path, flush=True)
        
        if not absolute_path or not os.path.exists(absolute_path):
            print(f"❌ Invalid image path:")
            print(f"   Provided: {image_path}")
            print(f"   Absolute: {absolute_path}")
            print(f"   Exists: {os.path.exists(absolute_path) if absolute_path else 'No absolute path'}")
            
            # List files in upload folder for debugging
            upload_folder = app.config['UPLOAD_FOLDER']
            if os.path.exists(upload_folder):
                files = os.listdir(upload_folder)
                print(f"   Files in upload folder: {files}")
            
            return jsonify({'error': f'Invalid image path: {image_path}. File not found.'}), 400
        
        print(f"🔍 Enhancing image: {absolute_path}")
        print(f"📁 File exists: {os.path.exists(absolute_path)}")
        print(f"📏 File size: {os.path.getsize(absolute_path) if os.path.exists(absolute_path) else 0} bytes")
        
        # Enhance image using SRTransGAN
        enhanced_image = enhance_image(generator, absolute_path, device)
        
        # Save enhanced image
        original_filename = os.path.basename(absolute_path)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        enhanced_filename = f"enhanced_{timestamp}_{secrets.token_hex(4)}.png"
        enhanced_filename = os.path.join(app.config['ENHANCED_FOLDER'], enhanced_filename)
        
        # Save as PNG for better quality
        enhanced_image.save(enhanced_filename, 'PNG', quality=95)
        
        print(f"✅ Enhanced image saved: {enhanced_filename}")
        print(f"📁 Saved at: {os.path.abspath(enhanced_filename)}")
        
        # Calculate metrics
        psnr_value, ssim_value = calculate_psnr_ssim(absolute_path, enhanced_filename)
        
        # Generate previews
        original_preview = resize_image_for_preview(absolute_path, max_size=(400, 300))
        enhanced_preview = resize_image_for_preview(enhanced_filename, max_size=(400, 300))
        
        # Mock threat detection
        threats = {
            "submarines": 0,
            "mines": 0,
            "divers": 0
        }
        
        # Calculate UIQM (placeholder)
        uiqm_value = 4.78
        #print(enhanced_filename, enhanced_preview)
        print(enhanced_filename)
        enhanced_url = f'{enhanced_filename}'
        download_url = f'/api/download/{enhanced_filename}'
        
        response_data = {
            'success': True,
            'message': 'Image enhanced successfully using SRTransGAN',
            'original_image': f'/static/uploads/{original_filename}',  # optional
            'enhanced_image': enhanced_url,
            'enhanced_preview': enhanced_url,
            'enhanced_filename': enhanced_filename,
            'download_url': download_url,
            'metrics': {
                'psnr': round(psnr_value, 2),
                'ssim': round(ssim_value, 3),
                'uiqm': round(uiqm_value, 2)
            },
            'threats': threats,
            'processing_info': {
                'model': 'SRTransGAN',
                'input_size': "64x64",
                'output_size': "128x128",
                'scale_factor': 2,
                'device': str(device)
            }
        }
        
        print(f"✅ Enhancement completed successfully")
        return jsonify(response_data), 200
        
    except Exception as e:
        print(f"❌ Enhancement error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e), 'success': False}), 500

@app.route('/api/download/<filename>')
def download_file(filename):
    """Download enhanced image"""
    try:
        file_path = os.path.join(app.config['ENHANCED_FOLDER'], filename)
        
        if not os.path.exists(file_path):
            return jsonify({'error': f'File not found: {filename}'}), 404
        
        # Get original name for download
        if filename.startswith('enhanced_'):
            download_name = filename
        else:
            download_name = f"enhanced_{filename}"
        
        return send_file(file_path, as_attachment=True, download_name=download_name)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    upload_folder = app.config['UPLOAD_FOLDER']
    enhanced_folder = app.config['ENHANCED_FOLDER']
    
    # Check if directories exist
    upload_exists = os.path.exists(upload_folder)
    enhanced_exists = os.path.exists(enhanced_folder)
    
    # Count files in directories
    upload_files = len(os.listdir(upload_folder)) if upload_exists else 0
    enhanced_files = len(os.listdir(enhanced_folder)) if enhanced_exists else 0
    
    return jsonify({
        'status': 'healthy' if model_loaded else 'loading',
        'generator_loaded': model_loaded,
        'model_loading': model_loading,
        'device': str(device) if device else 'None',
        'upload_folder': {
            'path': os.path.abspath(upload_folder),
            'exists': upload_exists,
            'file_count': upload_files
        },
        'enhanced_folder': {
            'path': os.path.abspath(enhanced_folder),
            'exists': enhanced_exists,
            'file_count': enhanced_files
        },
        'max_file_size': f"{app.config['MAX_CONTENT_LENGTH'] / (1024*1024):.0f}MB"
    }), 200

@app.route('/api/process_simple', methods=['POST'])
def process_simple():
    """Simple API that handles upload and enhancement in one step"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        if not model_loaded:
            return jsonify({'error': 'Model not loaded'}), 500
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400
        
        # Validate file type
        if not allowed_file(file.filename, app.config['ALLOWED_EXTENSIONS']):
            return jsonify({'error': 'Invalid file type'}), 400
        
        # Generate unique filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_ext = os.path.splitext(file.filename)[1].lower()
        unique_filename = f"temp_{timestamp}_{secrets.token_hex(4)}{file_ext}"
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        
        # Save file
        file.save(temp_path)
        
        try:
            print(f"🔍 Processing file: {unique_filename}")
            
            # Enhance image
            enhanced_image = enhance_image(generator, temp_path, device)
            
            # Save enhanced image
            enhanced_filename = f"enhanced_{timestamp}_{secrets.token_hex(4)}.png"
            enhanced_path = os.path.join(app.config['ENHANCED_FOLDER'], enhanced_filename)
            enhanced_image.save(enhanced_path, 'PNG', quality=95)
            
            # Generate preview
            enhanced_preview = resize_image_for_preview(enhanced_path)
            
            # Calculate metrics
            psnr_value, ssim_value = calculate_psnr_ssim(temp_path, enhanced_path)
            
            # Clean up temp file
            os.remove(temp_path)
            
            return jsonify({
                'success': True,
                'message': 'Image processed successfully',
                'enhanced_filename': enhanced_filename,
                'enhanced_preview': enhanced_preview,
                'download_url': f'/api/download/{enhanced_filename}',
                'metrics': {
                    'psnr': round(psnr_value, 2),
                    'ssim': round(ssim_value, 3)
                }
            }), 200
            
        except Exception as e:
            # Clean up temp file on error
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise e
            
    except Exception as e:
        print(f"❌ Process simple error: {e}")
        return jsonify({'error': str(e), 'success': False}), 500
    
@app.route('/api/debug_upload', methods=['POST'])
def debug_upload():
    """Debug endpoint to see what's being uploaded"""
    try:
        print("🔍 DEBUG UPLOAD REQUEST:")
        print(f"  Files: {request.files}")
        print(f"  Form: {request.form}")
        
        if 'file' not in request.files:
            return jsonify({'error': 'No file part'}), 400
        
        file = request.files['file']
        
        print(f"  File name: {file.filename}")
        print(f"  File type: {file.content_type}")
        print(f"  File size: {len(file.read())}")
        file.seek(0)  # Reset pointer
        
        # Save file to see what we get
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], 'debug_file.png')
        file.save(temp_path)
        
        print(f"  Saved to: {temp_path}")
        print(f"  File exists: {os.path.exists(temp_path)}")
        
        return jsonify({
            'success': True,
            'filename': file.filename,
            'saved_as': 'debug_file.png'
        }), 200
        
    except Exception as e:
        print(f"❌ Debug error: {e}")
        return jsonify({'error': str(e)}), 500

@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File too large. Maximum size is 50MB.'}), 413

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['ENHANCED_FOLDER'], exist_ok=True)
    
    print("=" * 60)
    print("🌐 Server starting on http://0.0.0.0:5000")
    print("📱 Open your browser to: http://127.0.0.1:5000")
    print("🛑 Press Ctrl+C to stop the server")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)