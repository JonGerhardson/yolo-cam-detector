from ultralytics import YOLOWorld
import cv2
import os
import argparse
from pathlib import Path

def detect_cameras(image_path, model, output_dir, conf_threshold=0.1):
    """
    Detects cameras in an image and draws bounding boxes.
    """
    image_path = Path(image_path)
    # Perform detection
    results = model.predict(image_path, conf=conf_threshold, save=False, verbose=False, device='cpu')
    
    # Check for detections
    if not results or len(results[0].boxes) == 0:
        return False
    
    # Load image for drawing (results save functionality is good but we want control)
    # Actually ultralytics has a plot() method
    res = results[0]
    plot_img = res.plot() # Draws boxes and labels
    
    # Save
    output_path = output_dir / image_path.name
    cv2.imwrite(str(output_path), plot_img)
    return True

def main():
    parser = argparse.ArgumentParser(description="Detect cameras in images.")
    parser.add_argument("--test-one", action="store_true", help="Run on a single image for testing.")
    parser.add_argument("--input-dir", type=str, default=".", help="Directory containing images.")
    parser.add_argument("--output-dir", type=str, default="annotated", help="Directory to save annotated images.")
    parser.add_argument("--conf", type=float, default=0.05, help="Confidence threshold for detection.")
    args = parser.parse_args()
    
    # Initialize model
    print("Loading YOLO-World model...")
    model = YOLOWorld('yolov8x-worldv2.pt') 
    
    # Define custom classes
    classes = ["camera", "security camera", "surveillance camera", "webcam", "lens", 
               "digital camera", "camera lens", "optical sensor", "cctv"]
    model.set_classes(classes)
    
    # Force CPU to avail device mismatch errors
    # Actually, it's safer to pass device='cpu' in predict, but putting it here is fine.
    # YOLO.to('cpu')? No, it's model.to('cpu') usually. 
    # But usually predict(device='cpu') is the standard way in ultralytics.

    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Get images
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    images = [f for f in input_dir.iterdir() if f.suffix.lower() in extensions and f.is_file()]
    
    if args.test_one:
        if not images:
            print("No images found to test.")
            return
        images = [images[0]]
        print(f"Testing on single image: {images[0].name}")
    
    print(f"Processing {len(images)} images with conf={args.conf}...")
    
    count = 0
    for img_path in images:
        try:
            if detect_cameras(img_path, model, output_dir, conf_threshold=args.conf):
                print(f"Detected camera(s) in {img_path.name}")
                count += 1
            else:
                # print(f"No cameras found in {img_path.name}") # reduce noise
                pass
        except Exception as e:
            print(f"Error processing {img_path.name}: {e}")
            
    print(f"Done. Annotated {count} images saved to {output_dir.resolve()}")

if __name__ == "__main__":
    main()
