#!/usr/bin/env python3
"""
Web Scraper with Automatic Image Captioning

This script scrapes all images from a given URL and generates captions for each image
using the BLIP model. Results are saved to a text file with image URLs and their captions.

Usage:
    python3 src/url_captioner.py https://example.com
    python3 src/url_captioner.py https://en.wikipedia.org/wiki/Paris --max-images 10
"""

import warnings
import requests
import os
import sys
from io import BytesIO
from urllib.parse import urljoin, urlparse
from datetime import datetime
from typing import Tuple, List, Optional
import argparse

# Ignore future warnings from HuggingFace
warnings.filterwarnings("ignore", category=FutureWarning)

# Import required libraries
from PIL import Image
from bs4 import BeautifulSoup  # HTML parsing library
from transformers import AutoProcessor, BlipForConditionalGeneration


class WebImageCaptioner:
    """
    Main class for web scraping and image captioning.
    Handles URL fetching, image extraction, and caption generation.
    """
    
    def __init__(self):
        """
        Initialize the captioner by loading the BLIP model.
        """
        print("="*60)
        print("🕷️  WEB SCRAPER WITH AI IMAGE CAPTIONING")
        print("="*60)
        
        print("\n🔄 Loading BLIP model... (this may take a few seconds)")
        self.processor = AutoProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        self.model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
        print("✅ Model loaded successfully!\n")
        
        # Set up headers to mimic a browser request
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
            "Connection": "keep-alive",
        }
    
    def is_valid_image_url(self, url: str) -> bool:
        """
        Check if a URL points to a valid image format.
        
        Args:
            url: Image URL to check
        
        Returns:
            bool: True if the URL is likely a valid image
        """
        # List of extensions to skip (non-image files or problematic formats)
        invalid_extensions = ['.svg', '.ico', '.gif', '.webp', '.bmp']
        
        # Convert to lowercase for case-insensitive comparison
        url_lower = url.lower()
        
        # Skip URLs with invalid extensions
        if any(url_lower.endswith(ext) for ext in invalid_extensions):
            return False
        
        # Skip data URLs (embedded images)
        if url_lower.startswith('data:'):
            return False
        
        return True
    
    def extract_image_urls(self, soup: BeautifulSoup, base_url: str) -> List[str]:
        """
        Extract all image URLs from parsed HTML.
        
        Args:
            soup: BeautifulSoup parsed HTML
            base_url: Base URL for resolving relative paths
        
        Returns:
            List[str]: List of absolute image URLs
        """
        image_urls = []
        
        # Find all img tags
        for img in soup.find_all('img'):
            # Try different common attributes for image URLs
            img_url = (
                img.get('src') or 
                img.get('data-src') or 
                img.get('data-original') or 
                img.get('data-lazy-src')
            )
            
            if not img_url:
                continue
            
            # Convert relative URLs to absolute
            if img_url.startswith('//'):
                # Protocol-relative URL
                img_url = 'https:' + img_url
            elif img_url.startswith('/'):
                # Root-relative URL
                img_url = urljoin(base_url, img_url)
            elif not img_url.startswith(('http://', 'https://')):
                # Other relative URL
                img_url = urljoin(base_url, img_url)
            
            # Validate the URL
            if self.is_valid_image_url(img_url):
                image_urls.append(img_url)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_urls = []
        for url in image_urls:
            if url not in seen:
                seen.add(url)
                unique_urls.append(url)
        
        return unique_urls
    
    def download_and_caption(self, img_url: str, index: int) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        Download an image and generate its caption.
        
        Args:
            img_url: URL of the image
            index: Image number for display
        
        Returns:
            Tuple[bool, Optional[str], Optional[str]]: 
                (success, caption, error_message)
        """
        print(f"\n[{index}] 📥 Downloading: {img_url[:80]}...")
        
        try:
            # Download the image with timeout
            response = requests.get(img_url, timeout=15, headers=self.headers)
            response.raise_for_status()
            
            # Check content type to ensure it's an image
            content_type = response.headers.get('content-type', '')
            if not content_type.startswith('image/'):
                print(f"   ⚠️  Not an image (content-type: {content_type})")
                return False, None, "Not an image"
            
            # Open the image with PIL
            img_data = Image.open(BytesIO(response.content))
            
            # Skip very small images (likely icons or thumbnails)
            if img_data.size[0] * img_data.size[1] < 400:
                print(f"   ⏭️  Image too small ({img_data.size[0]}x{img_data.size[1]})")
                return False, None, "Image too small"
            
            # Convert to RGB for consistent processing
            img_data = img_data.convert('RGB')
            
            # Generate caption
            print(f"   🤖 Generating caption...")
            inputs = self.processor(images=img_data, return_tensors="pt")
            outputs = self.model.generate(**inputs, max_new_tokens=50)
            caption = self.processor.decode(outputs[0], skip_special_tokens=True)
            
            print(f"   ✅ Caption: {caption}")
            return True, caption, None
            
        except requests.exceptions.Timeout:
            print(f"   ❌ Timeout: Download took too long")
            return False, None, "Timeout"
        except requests.exceptions.RequestException as e:
            print(f"   ❌ Download error: {type(e).__name__}")
            return False, None, f"Download error: {type(e).__name__}"
        except Exception as e:
            print(f"   ❌ Processing error: {type(e).__name__}")
            return False, None, f"Processing error: {type(e).__name__}"
    
    def process_url(self, url: str, max_images: int = 15, output_file: str = "outputs/captions.txt") -> int:
        """
        Main method to process a URL: fetch page, extract images, generate captions.
        
        Args:
            url: Website URL to scrape
            max_images: Maximum number of images to process
            output_file: Path to save results
        
        Returns:
            int: Number of successfully captioned images
        """
        
        print(f"\n📡 Accessing URL: {url}")
        
        try:
            # Fetch the webpage
            response = requests.get(url, headers=self.headers, timeout=20)
            response.raise_for_status()
            
            print(f"✅ Status: {response.status_code}")
            print(f"📄 HTML size: {len(response.text):,} characters")
            
        except Exception as e:
            print(f"❌ Failed to fetch URL: {e}")
            return 0
        
        # Parse HTML
        soup = BeautifulSoup(response.text, "html.parser")
        
        # Extract base URL for resolving relative paths
        parsed_url = urlparse(url)
        base_url = f"{parsed_url.scheme}://{parsed_url.netloc}"
        
        # Get all image URLs
        image_urls = self.extract_image_urls(soup, base_url)
        print(f"🖼️  Found {len(image_urls)} valid images")
        
        if not image_urls:
            print("❌ No valid images found on the page")
            return 0
        
        # Limit number of images
        image_urls = image_urls[:max_images]
        print(f"📋 Processing first {len(image_urls)} images...")
        
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        # Process each image and save results
        successful = 0
        
        with open(output_file, 'w', encoding='utf-8') as f:
            # Write header
            f.write("="*80 + "\n")
            f.write("WEB SCRAPING IMAGE CAPTIONING RESULTS\n")
            f.write("="*80 + "\n")
            f.write(f"Source URL: {url}\n")
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Images processed: {len(image_urls)}\n")
            f.write("="*80 + "\n\n")
            
            # Process each image
            for idx, img_url in enumerate(image_urls, 1):
                success, caption, error = self.download_and_caption(img_url, idx)
                
                if success:
                    successful += 1
                    # Write successful result to file
                    f.write(f"Image #{successful}\n")
                    f.write(f"URL: {img_url}\n")
                    f.write(f"Caption: {caption}\n")
                    f.write("-"*60 + "\n")
                else:
                    # Write error to file
                    f.write(f"Image #{idx} - FAILED\n")
                    f.write(f"URL: {img_url}\n")
                    f.write(f"Error: {error}\n")
                    f.write("-"*60 + "\n")
        
        print(f"\n🎉 Completed! {successful}/{len(image_urls)} images successfully captioned")
        print(f"📁 Results saved to: {output_file}")
        
        return successful


def main():
    """
    Main function with command line argument parsing.
    """
    
    parser = argparse.ArgumentParser(
        description="Scrape a webpage and generate captions for all images",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 src/url_captioner.py https://en.wikipedia.org/wiki/IBM
  python3 src/url_captioner.py https://en.wikipedia.org/wiki/Paris --max-images 10
  python3 src/url_captioner.py https://example.com --output my_captions.txt
        """
    )
    
    parser.add_argument(
        "url",
        help="URL of the webpage to scrape"
    )
    
    parser.add_argument(
        "--max-images",
        type=int,
        default=15,
        help="Maximum number of images to process (default: 15)"
    )
    
    parser.add_argument(
        "--output",
        default="outputs/captions.txt",
        help="Output file path (default: outputs/captions.txt)"
    )
    
    args = parser.parse_args()
    
    # Create and run the captioner
    captioner = WebImageCaptioner()
    captioner.process_url(args.url, args.max_images, args.output)


if __name__ == "__main__":
    main()