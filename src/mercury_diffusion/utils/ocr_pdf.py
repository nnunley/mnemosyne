#!/usr/bin/env python3
"""
OCR utility to extract text from PDF files using mcp-ocr.
"""

import tempfile
import asyncio
import json
from pathlib import Path
from typing import Optional, Dict, Any
import fitz  # PyMuPDF
from PIL import Image
import pytesseract
import cv2
import numpy as np
import httpx


class PDFOCRExtractor:
    """Extract text from PDF files using OCR."""
    
    def __init__(self, lang: str = 'eng'):
        self.lang = lang
        
    def pdf_to_images(self, pdf_path: str, dpi: int = 300) -> list[Image.Image]:
        """Convert PDF pages to images."""
        doc = fitz.open(pdf_path)
        images = []
        
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            mat = fitz.Matrix(dpi / 72, dpi / 72)
            pix = page.get_pixmap(matrix=mat)
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            images.append(img)
            
        doc.close()
        return images
    
    def preprocess_image(self, image: Image.Image) -> np.ndarray:
        """Preprocess image for better OCR results."""
        # Convert PIL to cv2
        img_array = np.array(image)
        if len(img_array.shape) == 3:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        # Apply image processing
        img_array = cv2.medianBlur(img_array, 3)
        img_array = cv2.threshold(img_array, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        
        return img_array
    
    def extract_text_from_image(self, image: Image.Image) -> str:
        """Extract text from a single image using OCR."""
        # Preprocess image
        processed = self.preprocess_image(image)
        
        # Use pytesseract for OCR
        custom_config = r'--oem 3 --psm 6'
        text = pytesseract.image_to_string(processed, lang=self.lang, config=custom_config)
        
        return text.strip()
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF using OCR."""
        # First try to extract text directly
        try:
            doc = fitz.open(pdf_path)
            text = ""
            for page in doc:
                text += page.get_text() + "\n"
            doc.close()
            
            # If we got meaningful text, return it
            if len(text.strip()) > 100:
                return text.strip()
        except Exception as e:
            print(f"Direct text extraction failed: {e}")
        
        # If direct extraction fails, use OCR
        print("Using OCR for text extraction...")
        images = self.pdf_to_images(pdf_path)
        full_text = ""
        
        for i, img in enumerate(images):
            print(f"Processing page {i+1}/{len(images)}")
            page_text = self.extract_text_from_image(img)
            full_text += f"\n--- Page {i+1} ---\n{page_text}\n"
        
        return full_text.strip()


async def download_pdf(url: str, output_path: str) -> bool:
    """Download PDF from URL."""
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(url)
            response.raise_for_status()
            
            with open(output_path, 'wb') as f:
                f.write(response.content)
            return True
    except Exception as e:
        print(f"Error downloading PDF: {e}")
        return False


async def extract_mercury_paper_text() -> str:
    """Extract text from Mercury paper PDF."""
    pdf_url = "https://arxiv.org/pdf/2506.17298.pdf"
    temp_dir = Path(tempfile.mkdtemp())
    pdf_path = temp_dir / "mercury_paper.pdf"
    
    try:
        # Download PDF
        print("Downloading Mercury paper...")
        success = await download_pdf(pdf_url, str(pdf_path))
        if not success:
            return ""
        
        # Extract text
        print("Extracting text from PDF...")
        extractor = PDFOCRExtractor()
        text = extractor.extract_text_from_pdf(str(pdf_path))
        
        # Save extracted text
        text_path = temp_dir / "mercury_paper_text.txt"
        with open(text_path, 'w', encoding='utf-8') as f:
            f.write(text)
        
        print(f"Text extracted and saved to: {text_path}")
        return text
        
    except Exception as e:
        print(f"Error extracting text: {e}")
        return ""
    finally:
        # Clean up
        if pdf_path.exists():
            pdf_path.unlink()


if __name__ == "__main__":
    import io
    
    # Run the extraction
    text = asyncio.run(extract_mercury_paper_text())
    if text:
        print(f"Successfully extracted {len(text)} characters from Mercury paper")
        print("\nFirst 500 characters:")
        print(text[:500])
    else:
        print("Failed to extract text from Mercury paper")