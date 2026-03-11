#!/usr/bin/env python3
"""
Simple Image Captioning Script

This script loads a pre-trained BLIP model and generates a caption for a single image.
It can be run from the command line with a path to an image file.

Usage:
    python3 src/simple_caption.py --image path/to/image.jpg
    python3 src/simple_caption.py --image path/to/image.jpg --prompt "a photo of"
"""

import argparse
import warnings
from typing import Optional

# Ignore future warnings from HuggingFace libraries (usually related to deprecated functions)
warnings.filterwarnings("ignore", category=FutureWarning)

# Import required libraries
from PIL import Image  # Python Imaging Library for image handling
from transformers import AutoProcessor, BlipForConditionalGeneration  # HuggingFace model components


def generate_caption(image_path: str, prompt: str = "the image of") -> str:
    """
    Generate a caption for an image using the BLIP model.
    
    Args:
        image_path (str): Path to the image file
        prompt (str): Initial text prompt to guide caption generation (default: "the image of")
    
    Returns:
        str: Generated caption for the image
    
    Raises:
        FileNotFoundError: If the image file doesn't exist
        Exception: For any other errors during processing
    """
    
    # Load the pre-trained processor and model from HuggingFace
    # The processor handles image transformations and text tokenization
    # The model is BLIP (Bootstrapping Language-Image Pre-training) for captioning
    print("🔄 Loading BLIP model... (this may take a few seconds the first time)")
    processor = AutoProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    print("✅ Model loaded successfully!")
    
    # Open the image file and convert to RGB format
    # RGB conversion ensures consistent color format regardless of input
    print(f"📸 Processing image: {image_path}")
    image = Image.open(image_path).convert('RGB')
    
    # Prepare the inputs for the model
    # - images: the processed image
    # - text: optional prompt to guide generation
    # - return_tensors="pt" returns PyTorch tensors
    inputs = processor(images=image, text=prompt, return_tensors="pt")
    
    # Generate caption
    # max_length=50 limits the caption length
    outputs = model.generate(**inputs, max_length=50)
    
    # Decode the generated token IDs back to text
    # skip_special_tokens=True removes special tokens like [CLS], [SEP], etc.
    caption = processor.decode(outputs[0], skip_special_tokens=True)
    
    return caption


def main():
    """
    Main function to handle command line arguments and execute caption generation.
    """
    
    # Set up argument parser for command line interface
    parser = argparse.ArgumentParser(
        description="Generate a caption for an image using the BLIP model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 src/simple_caption.py --image images/lion.jpg
  python3 src/simple_caption.py --image photos/beach.png --prompt "a beautiful scene of"
        """
    )
    
    # Required argument: path to the image
    parser.add_argument(
        "--image", 
        required=True, 
        help="Path to the image file (supports: jpg, png, jpeg, etc.)"
    )
    
    # Optional argument: custom prompt
    parser.add_argument(
        "--prompt", 
        default="the image of", 
        help="Initial text prompt to guide caption generation (default: 'the image of')"
    )
    
    # Parse command line arguments
    args = parser.parse_args()
    
    try:
        # Generate the caption
        caption = generate_caption(args.image, args.prompt)
        
        # Display the result with nice formatting
        print("\n" + "="*60)
        print("📝 GENERATED CAPTION")
        print("="*60)
        print(f"Image: {args.image}")
        print(f"Prompt: '{args.prompt}'")
        print("-"*60)
        print(caption)
        print("="*60 + "\n")
        
    except FileNotFoundError:
        print(f"❌ Error: Image file not found: {args.image}")
        print("   Please check the file path and try again.")
    except Exception as e:
        print(f"❌ Error during caption generation: {e}")
        print("   This could be due to an unsupported image format or corrupted file.")


# Entry point of the script
if __name__ == "__main__":
    main()