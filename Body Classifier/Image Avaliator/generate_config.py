#!/usr/bin/env python3
"""
Script to generate the configuration file (config.json) that lists all images
from subfolders for the HTML evaluator.

Usage:
    python3 generate_config.py

Expected structure:
    /
    ├── evaluator.html
    ├── generate_config.py
    ├── config.json (auto-generated)
    ├── folder1/
    │   ├── image1.png
    │   ├── image2.jpg
    ├── folder2/
    │   ├── image3.png
"""

import os
import json
from pathlib import Path

def generate_config():
    """Scans all subfolders and generates the config.json file"""
    
    # Current directory
    current_dir = Path('.')
    
    # Accepted image extensions
    extensions = {'.png', '.jpg', '.jpeg', '.gif', '.webp', '.bmp'}
    
    images = []
    
    # Scan all folders
    for folder in sorted(current_dir.iterdir()):
        if folder.is_dir() and folder.name not in {'.git', '__pycache__', '.venv'}:
            # Search for images in this folder
            for file in sorted(folder.iterdir()):
                if file.is_file() and file.suffix.lower() in extensions:
                    images.append({
                        "id": len(images),
                        # Keeping the original keys for HTML JSON integration
                        "pasta": folder.name,
                        "arquivo": file.name,
                        "caminho": f"{folder.name}/{file.name}"
                    })
    
    if not images:
        print("❌ No images found in the subfolders!")
        print("\nExpected structure:")
        print("  /")
        print("  ├── evaluator.html")
        print("  ├── generate_config.py")
        print("  ├── folder1/")
        print("  │   ├── image1.png")
        print("  │   ├── image2.jpg")
        print("  ├── folder2/")
        print("  │   ├── image3.png")
        return False
    
    # Create config.json file
    config = {"images": images}
    
    with open('config.json', 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    print(f"✅ config.json file generated successfully!")
    print(f"📊 Total images found: {len(images)}")
    print(f"\n📂 Distribution by folder:")
    
    folders_count = {}
    for img in images:
        folder_name = img['pasta']
        folders_count[folder_name] = folders_count.get(folder_name, 0) + 1
    
    for folder_name, count in sorted(folders_count.items()):
        print(f"   • {folder_name}: {count} images")
    
    return True

if __name__ == '__main__':
    generate_config()