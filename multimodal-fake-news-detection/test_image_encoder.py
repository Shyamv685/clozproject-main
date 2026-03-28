import sys
import numpy as np
from PIL import Image
from pathlib import Path

# Add local path
sys.path.append(r"c:\Users\SHYAM KUMAR\OneDrive\Desktop\clozproject-main\multimodal-fake-news-detection")

try:
    from visual_features.image_encoder import get_image_encoder
except Exception as e:
    print("Failed to import modules:", e)
    sys.exit(1)

def test_visual_encoders():
    print("--- Visual Feature Extractor Test ---")
    
    # Create a dummy image
    test_image1 = Image.new('RGB', (512, 512), color='red')
    test_image2 = Image.new('RGB', (800, 600), color='blue')
    images = [test_image1, test_image2]
    
    try:
        print("\nTesting ResNet-50 WITH Data Augmentation (Flip/Rotation)...")
        resnet_encoder = get_image_encoder(encoder_type='resnet50', device='cpu', augment=True)
        resnet_features = resnet_encoder.extract_from_pil(images, batch_size=2)
        print("ResNet-50 Features Shape:", resnet_features.shape)
        assert resnet_features.shape == (2, 2048), f"Expected shape (2, 2048), got {resnet_features.shape}"
        print("ResNet-50 Extraction OK!")
        
        print("\nTesting ViT WITHOUT Data Augmentation...")
        vit_encoder = get_image_encoder(encoder_type='vit', device='cpu', augment=False)
        vit_features = vit_encoder.extract_from_pil(images, batch_size=2)
        print("ViT Features Shape:", vit_features.shape)
        assert vit_features.shape == (2, 768), f"Expected shape (2, 768), got {vit_features.shape}"
        print("ViT Extraction OK!")
        
    except Exception as e:
        print("Model encoding failed:", e)

if __name__ == "__main__":
    test_visual_encoders()
