import base64
import io
from PIL import Image

def image_to_base64(image: Image.Image, format: str = "PNG") -> str:
    """
    Convert PIL Image to Base64 string.
    """
    buffered = io.BytesIO()
    image.save(buffered, format=format)
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return img_str

def base64_to_image(base64_str: str) -> Image.Image:
    """
    Convert Base64 string to PIL Image.
    """
    img_data = base64.b64decode(base64_str)
    return Image.open(io.BytesIO(img_data))
