# NFT Generator  ❤️ ❤️

This project contains a Python script that uses a pre-trained Stable Diffusion model to generate a collection of unique images that can be used as NFTs.

## Description

The script programmatically generates 100 unique images by creating detailed text prompts from a wide range of predefined attributes, including subjects, styles, colors, and environments. It then uses the `diffusers` library to produce these images with a Stable Diffusion model.

## Features

- **Unique Image Generation**: Creates 100 distinct images in a single run.
- **Rich Prompts**: Dynamically constructs detailed prompts for a high degree of randomness and creativity.
- **High-Quality Model**: Utilizes the `CompVis/stable-diffusion-v1-4` model for image generation.
- **GPU Acceleration**: Automatically uses a CUDA-enabled GPU for faster processing if available.

## Requirements

- Python 3.6+
- PyTorch
- Diffusers
- Transformers
- Accelerate

## Installation

1.  **Clone the repository or download the script.**

2.  **Install the required Python libraries:**

    ```bash
    pip install torch diffusers transformers accelerate
    ```

    *Note: For GPU support, ensure you have a compatible NVIDIA graphics card with CUDA installed. Follow the official PyTorch installation guide for your specific CUDA version.*

## Usage

1.  **Run the script from your terminal:**

    ```bash
    python main.py
    ```

2.  **Find the generated images:**

    The script will create a folder named `generated_nft_images` in your system's **Downloads** directory and save the 100 generated PNG images there.

## Customization

You can customize the generated images by modifying the lists at the top of the `main.py` file. These lists control the vocabulary used for generating the prompts:

- `colors`
- `styles`
- `themes`
- `moods`
- `environments`
- `actions`
- `adjectives`
- `textures`
- `lighting`
- `subjects`

Feel free to add or remove items from these lists to guide the image generation process toward a specific aesthetic.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
