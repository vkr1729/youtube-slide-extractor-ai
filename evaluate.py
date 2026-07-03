import os
import subprocess
import glob
from PIL import Image
import argparse
import sys

def extract_and_crop(pdf_path, page, out_path, crop_bottom=100):
    temp_prefix = "temp_page"
    # pdftoppm is 1-indexed for pages
    subprocess.run(["pdftoppm", "-png", "-f", str(page), "-l", str(page), pdf_path, temp_prefix], check=True)
    # pdftoppm outputs temp_page-1.png if we ask for page 1, or temp_page-01.png depending on total pages
    # so we just glob it
    png_files = glob.glob(f"{temp_prefix}-*.png")
    if not png_files:
        print(f"Error: Could not extract page {page} from {pdf_path}")
        return False
    
    img_path = png_files[0]
    img = Image.open(img_path)
    w, h = img.size
    # crop bottom X pixels
    cropped = img.crop((0, h - crop_bottom, w, h))
    cropped.save(out_path)
    print(f"Saved {out_path}")
    
    # cleanup temp
    for f in png_files:
        os.remove(f)
    return True

def get_pdf_page_count(pdf_path):
    # use pdfinfo
    result = subprocess.run(["pdfinfo", pdf_path], capture_output=True, text=True, check=True)
    for line in result.stdout.splitlines():
        if line.startswith("Pages:"):
            return int(line.split(":")[1].strip())
    return 0

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf_path")
    parser.add_argument("out_dir")
    parser.add_argument("prefix")
    parser.add_argument("--mode", choices=["baseline", "eval"], default="eval")
    args = parser.parse_args()
    
    if not os.path.exists(args.pdf_path):
        print(f"File not found: {args.pdf_path}")
        sys.exit(1)
        
    os.makedirs(args.out_dir, exist_ok=True)
    pages = get_pdf_page_count(args.pdf_path)
    if pages == 0:
        print("No pages found")
        sys.exit(1)
        
    if args.mode == "baseline":
        # last page
        extract_and_crop(args.pdf_path, pages, os.path.join(args.out_dir, f"{args.prefix}_last.png"), crop_bottom=100)
    else:
        # first, middle, last
        extract_and_crop(args.pdf_path, 1, os.path.join(args.out_dir, f"{args.prefix}_first.png"), crop_bottom=100)
        mid = max(1, pages // 2)
        extract_and_crop(args.pdf_path, mid, os.path.join(args.out_dir, f"{args.prefix}_mid.png"), crop_bottom=100)
        extract_and_crop(args.pdf_path, pages, os.path.join(args.out_dir, f"{args.prefix}_last.png"), crop_bottom=100)

if __name__ == "__main__":
    main()
