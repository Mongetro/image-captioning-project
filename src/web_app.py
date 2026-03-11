#!/usr/bin/env python3
"""
Web Application for Image Captioning

This script creates a Gradio web interface for the BLIP image captioning model.
Users can upload images and get instant captions through a user-friendly interface.
The app can be shared via a public link for 72 hours.

Usage:
    python3 src/web_app.py
"""

import warnings
import os
from typing import Optional, Union

# Ignore future warnings from HuggingFace libraries
warnings.filterwarnings("ignore", category=FutureWarning)

# Import required libraries
import gradio as gr  # Web interface library
import numpy as np  # For handling numpy arrays from Gradio
from PIL import Image  # Image processing
from transformers import AutoProcessor, BlipForConditionalGeneration  # HuggingFace model


class ImageCaptioningApp:
    """
    Main application class for the image captioning web interface.
    Encapsulates model loading and caption generation logic.
    """
    
    def __init__(self):
        """
        Initialize the application by loading the BLIP model and processor.
        The model is loaded once at startup and reused for all requests.
        """
        print("="*60)
        print("🚀 IMAGE CAPTIONING WEB APPLICATION")
        print("="*60)
        
        print("\n🔄 Loading BLIP model... (this may take 10-20 seconds the first time)")
        
        # Load pre-trained model and processor from HuggingFace
        # The processor handles image preprocessing and text tokenization
        self.processor = AutoProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        self.model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
        
        print("✅ Model loaded successfully!")
        print("📱 Ready to accept image uploads\n")
    
    def caption_image(self, input_image: Union[np.ndarray, Image.Image]) -> str:
        """
        Generate a caption for the uploaded image.
        
        Args:
            input_image: Either a numpy array (from Gradio) or PIL Image
        
        Returns:
            str: Generated caption or error message
        """
        try:
            # Convert numpy array to PIL Image if necessary
            # Gradio returns images as numpy arrays by default
            if isinstance(input_image, np.ndarray):
                raw_image = Image.fromarray(input_image).convert('RGB')
            else:
                raw_image = input_image.convert('RGB')
            
            # Prepare image for the model
            # No text prompt needed for basic captioning
            inputs = self.processor(images=raw_image, return_tensors="pt")
            
            # Generate caption
            # max_length=50 ensures captions are concise
            outputs = self.model.generate(**inputs, max_length=50)
            
            # Decode the generated tokens to text
            caption = self.processor.decode(outputs[0], skip_special_tokens=True)
            
            return caption
            
        except Exception as e:
            # Return user-friendly error message
            return f"❌ Error processing image: {str(e)}"
    
    def create_interface(self) -> gr.Interface:
        """
        Create and configure the Gradio interface.
        
        Returns:
            gr.Interface: Configured Gradio interface
        """
        
        # Define example images if they exist
        examples = []
        if os.path.exists("images/lion.jpg"):
            examples.append(["images/lion.jpg"])
        elif os.path.exists("images/lion.png"):
            examples.append(["images/lion.png"])
        
        # Create the Gradio interface
        interface = gr.Interface(
            # Function to call when processing
            fn=self.caption_image,
            
            # Input component: image upload
            inputs=gr.Image(
                label="📸 Upload an Image",
                type="numpy"  # Return as numpy array for compatibility
            ),
            
            # Output component: text display
            outputs=gr.Textbox(
                label="📝 Generated Caption",
                lines=4,
                placeholder="Your caption will appear here..."
            ),
            
            # App metadata
            title="🖼️ AI Image Captioning with BLIP",
            description="""
            ## Generate descriptive captions for your images automatically!
            
            This application uses Salesforce's **BLIP** (Bootstrapping Language-Image Pre-training) model, 
            a state-of-the-art AI model for image captioning. Simply upload an image and get a natural 
            language description in seconds.
            
            ### How to use:
            1. Click on the upload area or drag & drop an image
            2. Wait a few seconds for processing
            3. Read the generated caption below
            """,
            
            # Example images for quick testing
            examples=examples if examples else None
        )
        
        return interface
    
    def launch(self):
        """
        Launch the web application.
        """
        # Create the interface
        interface = self.create_interface()
        
        # Launch the app with theme in launch() instead of Interface constructor
        print("\n" + "="*60)
        print("🚀 STARTING WEB APPLICATION")
        print("="*60)
        print("\n📱 Local URL: http://localhost:7860")
        print("🌍 Public URL: Will be generated below (valid for 72 hours)")
        print("⏱️  Press Ctrl+C to stop the server\n")
        
        interface.launch(
            server_name="0.0.0.0",  # Allow external connections
            server_port=7860,        # Default Gradio port
            share=True,              # Generate public link
            debug=False,             # Disable debug mode for cleaner output
            theme="soft"             # Theme moved here for Gradio 4.8.0 compatibility
        )


# Entry point
if __name__ == "__main__":
    # Create and launch the application
    app = ImageCaptioningApp()
    app.launch()