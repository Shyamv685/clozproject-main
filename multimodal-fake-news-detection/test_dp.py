import os
import sys
import cv2
import numpy as np

# Add local path
sys.path.append(r"c:\Users\SHYAM KUMAR\OneDrive\Desktop\clozproject-main\multimodal-fake-news-detection")

from data_acquisition.dataset_downloader import DataPreprocessor, DatasetDownloader

def test_pipeline():
    print("Testing DataPreprocessor...")
    dp = DataPreprocessor()
    
    # 1. Test Text Cleaning
    text = "Check out this fake news: http://fakewebsite.com/xyz123 !!! It is 100% fake..."
    clean = dp.preprocess_text(text)
    print("Original text:", text)
    print("Cleaned text:", clean)
    assert "http" not in clean, "URL not removed"
    assert "!" not in clean, "Special characters not removed"
    print("Text cleaning OK!")
    
    # 2. Test Image Processing (Dummy image creation and loading)
    # Create a dummy image
    dummy_img_path = "dummy_test_img.jpg"
    dummy_img = np.zeros((300, 300, 3), dtype=np.uint8)
    cv2.imwrite(dummy_img_path, dummy_img)
    
    # Load and resize via preprocessor
    processed_img = dp.preprocess_image(dummy_img_path)
    print("Processed image shape:", processed_img.shape if processed_img is not None else "None")
    assert processed_img.shape == (224, 224, 3), "Image resize failed!"
    print("Image preprocessing OK!")
    
    # 3. Test prepare_sample_data to ensure basic data dropping runs smooth
    from data_acquisition.dataset_downloader import prepare_sample_data
    from config import DATA_DIR
    
    os.makedirs(DATA_DIR, exist_ok=True)
    splits_dir = prepare_sample_data(DATA_DIR)
    
    print("\ntest_pipeline completed successfully!")
    
if __name__ == "__main__":
    test_pipeline()
