import os
import shutil
from pathlib import Path
from tqdm import tqdm

# ==========================================
# --- 1. SETTINGS ---
# ==========================================
# Your safe, local raw archive 
raw_archive = Path(r"C:\GIS4123C_Raw_Image_Archive")

# Your GitHub destination folder where the AI images were saved
results_dir = Path(r"C:\Wildlife-Capstone-Images\results\experiments")

# ==========================================
# --- 2. INDEX THE RAW JSONS ---
# ==========================================
print("Indexing raw archive JSON files... (this makes the search instant)")

# Build a dictionary so the script doesn't have to scan 10GB for every single file
json_map = {}
for p in raw_archive.rglob("*.json"):
    json_map[p.name] = p

# ==========================================
# --- 3. MATCH AND COPY ---
# ==========================================
result_images = [p for p in results_dir.rglob("*") if p.suffix.lower() in ['.jpg', '.jpeg', '.png']]
copied_count = 0

print(f"Found {len(result_images)} annotated images. Fetching matching JSONs...")

for img_path in tqdm(result_images, desc="Copying Metadata"):
    # Google Takeout uses two common formats: IMG.jpg.json OR IMG.json
    target_json_names = [img_path.name + ".json", img_path.stem + ".json"]
    
    for json_name in target_json_names:
        if json_name in json_map:
            src_json = json_map[json_name]
            dest_json = img_path.parent / src_json.name
            
            # Copy it if it isn't already there
            if not dest_json.exists():
                shutil.copy2(str(src_json), str(dest_json))
                copied_count += 1
            break # Stop looking once we find the match

print(f"\n🏁 Success! Copied {copied_count} JSON files to your GitHub results folders.")