# 🖼️ AI Image Captioning with BLIP and Gradio

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![HuggingFace](https://img.shields.io/badge/🤗-Transformers-yellow)](https://huggingface.co/Salesforce/blip-image-captioning-base)
[![Gradio](https://img.shields.io/badge/🎨-Gradio-orange)](https://gradio.app)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

A professional image captioning project that uses Salesforce's **BLIP** (Bootstrapping Language-Image Pre-training) model to automatically generate descriptive captions for images. The project includes three different interfaces: command-line tool, web application, and web scraper.

## 📋 Table of Contents
- [Features](#-features)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
  - [Command Line Interface](#1-command-line-interface)
  - [Web Application](#2-web-application)
  - [Web Scraper](#3-web-scraper)
- [Examples](#-examples)
- [Model Details](#-model-details)
- [Dependencies](#-dependencies)
- [Troubleshooting](#-troubleshooting)
- [Contributing](#-contributing)
- [License](#-license)
- [Acknowledgements](#-acknowledgements)

## ✨ Features

- **🤖 State-of-the-art AI**: Uses Salesforce's BLIP model for high-quality image captioning
- **🖥️ Multiple Interfaces**: Three different ways to generate captions
  - Command-line tool for batch processing
  - Web application with intuitive GUI
  - Web scraper for automatic captioning of online images
- **🌐 Shareable Web App**: Gradio interface with public links (valid for 72 hours)
- **📊 Detailed Logging**: Comprehensive error handling and progress tracking
- **🔧 Easy Customization**: Modular code structure for easy modifications
- **📱 Responsive Design**: Web interface works on desktop and mobile devices


## 📁 Project Structure

```sh
image-captioning-project/
│
├── src/
│ ├── init.py
│ ├── simple_caption.py # Command-line image captioning
│ ├── web_app.py # Gradio web interface
│ └── url_captioner.py # Web scraper with image captioning
│
├── images/ # Example images for testing
│ └── lion.jpg # Sample image (you can add your own)
│
├── outputs/ # Generated captions from scraper
│ └── captions.txt # Example output file
│
├── requirements.txt # Project dependencies
├── README.md # This documentation
├── .gitignore # Git ignore rules
└── LICENSE # MIT License
```


## 🛠️ Installation

### Prerequisites
- Python 3.10 or higher (Python 3.12 recommended)
- pip package manager
- Git (optional, for cloning)

### Step-by-Step Installation

1. **Clone the repository**

```sh
git clone https://github.com/your-username/image-captioning-project.git
cd image-captioning-project
```

2. **Create a virtual environment (recommended)**

```sh
python3 -m venv venv
source venv/bin/activate      # On Linux/Mac
# or
venv\Scripts\activate         # On Windows
```

3. **Install dependencies**

```sh
pip3 install -r requirements.txt
```

4. **Download a test image (optional)**

```sh
wget https://upload.wikimedia.org/wikipedia/commons/7/73/Lion_waiting_in_Namibia.jpg -O images/lion.jpg
```

### 🚀 Usage

1. **Command Line Interface**

Generate a caption for a single image:

``` sh
python3 src/simple_caption.py --image images/lion.jpg
```

With a custom prompt:

``` sh
python3 src/simple_caption.py --image images/lion.jpg --prompt "a wildlife photo of"
```

Expected output:

``` sh
============================================================
📝 GENERATED CAPTION
============================================================
Image: images/lion.jpg
Prompt: 'the image of'
------------------------------------------------------------
the image of a lion
============================================================
```

2. **Web Application**

Launch the interactive Gradio web interface:

``` sh
python3 src/web_app.py
```

After running, you'll see:

``` sh
============================================================
🚀 STARTING WEB APPLICATION
============================================================

📱 Local URL: http://localhost:7860
🌍 Public URL: https://xxxx.gradio.live (valid for 72 hours)
```

Features:

- Drag and drop image upload
- Real-time caption generation
- Mobile-responsive design
- Shareable public link
- Example images for testing

3. **Web Scraper**

Scrape a webpage and generate captions for all images:

```sh
# Basic usage
python3 src/url_captioner.py "https://en.wikipedia.org/wiki/IBM"

# With custom parameters
python3 src/url_captioner.py "https://en.wikipedia.org/wiki/Paris" --max-images 20 --output my_captions.txt
```
Arguments:

- url: Website URL to scrape (required)

- --max-images: Maximum number of images to process (default: 15)

- --output: Output file path (default: outputs/captions.txt)

Results are saved in the specified output file with format:

```sh
================================================================================
WEB SCRAPING IMAGE CAPTIONING RESULTS
================================================================================
Source URL: https://en.wikipedia.org/wiki/IBM
Date: 2024-01-15 14:30:45
Images processed: 12
================================================================================

Image #1
URL: https://upload.wikimedia.org/logo.png
Caption: the image of a blue computer logo
------------------------------------------------------------
Image #2
URL: https://upload.wikimedia.org/ibm-building.jpg
Caption: the image of a modern office building
------------------------------------------------------------
```

**📊 Examples**

```sh

Input Image	Generated Caption
Lion	"the image of a lion"
Eiffel Tower	"the image of the eiffel tower"
Computer	"the image of a computer server"
Beach	"the image of a beach with waves"
Food	"the image of a plate of food"
```

## 🧠 Model Details

This project uses the **BLIP-base** model from Salesforce, a state-of-the-art vision-language model.

**Model Specifications:**
- **Architecture**: BLIP (Bootstrapping Language-Image Pre-training) with ViT-B/16 and BERT-base
- **Parameters**: ~223 million (approx. 230M)
- **Training Data**: COCO, Visual Genome, Conceptual Captions (3.3M+ image-text pairs)
- **Tasks**: Image captioning, visual question answering, image-text retrieval
- **Language**: English (primary), with some multilingual capabilities
- **Paper**: [BLIP: Bootstrapping Language-Image Pre-training](https://arxiv.org/abs/2201.12086) (Salesforce, 2022)
- **HuggingFace**: [Salesforce/blip-image-captioning-base](https://huggingface.co/Salesforce/blip-image-captioning-base)


Why BLIP?

- High-quality captions with natural language

- Fast inference on CPU (no GPU required)

- Well-documented and widely adopted

- Available on HuggingFace Hub


**🔧 Troubleshooting**

Common Issues and Solutions

1. "Module not found" errors

```sh
# Ensure you're in the virtual environment
source venv/bin/activate
# Reinstall dependencies
pip3 install -r requirements.txt
```

2. Model loading warnings
- The warnings about tied weights and unexpected keys are normal and can be safely ignored
- They don't affect the model's performance

3. Gradio theme warnings

- If you see theme-related warnings, update to the latest Gradio version:

```sh
pip3 install --upgrade gradio
```

4. Web scraper timeout

- Increase timeout values in url_captioner.py for slow websites

- Some websites may block automated requests; try different User-Agent headers

5. Out of memory errors

- Process fewer images with --max-images

- Close other applications to free up RAM