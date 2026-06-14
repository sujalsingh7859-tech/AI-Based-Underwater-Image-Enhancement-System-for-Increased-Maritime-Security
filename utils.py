import os
from PIL import Image
import io
import base64

def allowed_file(filename, allowed_extensions):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in allowed_extensions

def resize_image_for_preview(image_path, max_size=(400, 300)):
    """Resize image for web preview and convert to base64"""
    try:
        image = Image.open(image_path)
        
        # Convert to RGB if necessary
        if image.mode in ('RGBA', 'LA', 'P'):
            background = Image.new('RGB', image.size, (255, 255, 255))
            if image.mode == 'P':
                image = image.convert('RGBA')
            background.paste(image, mask=image.split()[-1] if image.mode == 'RGBA' else None)
            image = background
        elif image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize maintaining aspect ratio
        image.thumbnail(max_size, Image.Resampling.LANCZOS)
        
        # Convert to base64
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG", quality=85)
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        return f"data:image/jpeg;base64,{img_str}"
        
    except Exception as e:
        print(f"⚠️ Error creating preview: {e}")
        # Return placeholder
        return "data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iNDAwIiBoZWlnaHQ9IjMwMCIgdmlld0JveD0iMCAwIDQwMCAzMDAiIGZpbGw9IiNmNWY1ZjUiPjxyZWN0IHdpZHRoPSI0MDAiIGhlaWdodD0iMzAwIi8+PHRleHQgeD0iMjAwIiB5PSIxNTAiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIxNCIgZmlsbD0iIzk5OSIgdGV4dC1hbmNob3I9Im1pZGRsZSI+SW1hZ2UgUHJldmlldzwvdGV4dD48L3N2Zz4="

def validate_image(file):
    """Validate uploaded image file"""
    try:
        # Check file size
        file.seek(0, 2)
        size = file.tell()
        file.seek(0)
        
        if size > 50 * 1024 * 1024:  # 50MB
            return False, "File too large. Maximum size is 50MB."
        
        # Try to open as image
        image = Image.open(file)
        image.verify()
        file.seek(0)
        
        return True, "Valid image file"
        
    except Exception as e:
        return False, f"Invalid image: {str(e)}"

def get_file_info(filepath):
    """Get file information"""
    try:
        stat = os.stat(filepath)
        return {
            'size': stat.st_size,
            'modified': stat.st_mtime,
            'created': stat.st_ctime
        }
    except:
        return {}