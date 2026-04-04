"""
====================================================================================
WILDLIFE CAPSTONE: MULTITHREADED HYBRID AI PIPELINE (OBJECTIVE EDITION)
====================================================================================
OVERVIEW:
This pipeline automates the processing of wildlife image archives. It utilizes 
MegaDetector for computer vision and OpenAI for species classification.

PREREQUISITES:
1. OPENAI FUNDING: Ensure the OpenAI account is loaded with sufficient credits. 
   Running thousands of images through GPT-4o-mini requires a positive balance 
   to prevent mid-run execution failures.
2. GITHUB HOSTING: A GitHub repository is required to host the resulting 
   annotated images. ArcGIS Online will reference these hosted URLs to display 
   media in web map pop-ups.

REQUIRED FOLDER STRUCTURE:
Project_Root/
├── scripts/              <-- Location of this script
├── data/
│   └── processed/        <-- Destination for generated ArcGIS CSVs
└── results/
    └── experiments/
        └── conf_80/      <-- Destination for annotated images and metadata
====================================================================================
"""

# [BOOTUP] Verification: Script execution initiated. Loading core libraries...
import os, csv, json, torch, base64, shutil
import concurrent.futures
from io import BytesIO
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont, ImageOps
from tqdm import tqdm
from openai import OpenAI

# Loading specialized AI libraries. Initialization triggers the "Fusing Layers" message.
print("[BOOTUP] Libraries loaded. Initializing AI models...")
from PytorchWildlife.models import detection as pw_det

# ==========================================
# --- 1. CONFIGURATION & DIRECTORIES ---
# ==========================================
# TEST_MODE=True limits the run to a small sample for font and URL verification.
TEST_MODE = True
TEST_SIZE = 50  

# --- DIRECTORY CONFIGURATION ---
# Enter the path to the raw image archive (Source Data).
archive_path = r"C:\GIS4123C_Raw_Image_Archive"

# Enter the path to the local GitHub repository (Destination for ArcGIS Hosting).
# Images saved here must be pushed to GitHub to be viewable in ArcGIS Online.
github_folder = r"C:\Wildlife-Capstone-Images"
# -------------------------------

# Default coordinates: Applied only if image metadata lacks GPS information.
DEFAULT_LAT, DEFAULT_LON = 29.6516, -82.3248

# MAX_WORKERS: Determines the number of simultaneous OpenAI API requests.
MAX_WORKERS = 4  

print(f"[{datetime.now().strftime('%H:%M:%S')}] 🚀 MILESTONE: Initializing OpenAI client...")
# NOTE: Ensure the OpenAI API key is set in the system environment variables.
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# ==========================================
# --- 2. HARDWARE CONFIGURATION ---
# ==========================================
print(f"[{datetime.now().strftime('%H:%M:%S')}] ⚙️  MILESTONE: Configuring Hardware...")
# DEVICE is locked to "cpu" to ensure stability across diverse hardware environments 
# and to prevent common CUDA/GPU initialization delays on Windows.
DEVICE = "cpu"
print(f"✅ STATUS: Device locked to CPU for consistent performance.")

print(f"[{datetime.now().strftime('%H:%M:%S')}] 🧠 MILESTONE: Loading MegaDetector V5...")
detector = pw_det.MegaDetectorV5(device=DEVICE)
print(f"✅ STATUS: MegaDetector loaded. System ready for detection.")

# ==========================================
# --- 3. CORE UTILITIES ---
# ==========================================
def get_metadata_from_json(image_path):
    """
    Parses Google Takeout JSON files to extract Latitude and Longitude. 
    This spatial data is essential for plotting points in ArcGIS.
    """
    json_candidates = [image_path + ".json", os.path.splitext(image_path)[0] + ".json"]
    for json_path in json_candidates:
        if os.path.exists(json_path):
            try:
                with open(json_path, 'r') as f:
                    data = json.load(f)
                    geo = data.get('geoDataExif', {})
                    lat, lon = geo.get('latitude'), geo.get('longitude')
                    time_data = data.get('photoTakenTime', {})
                    timestamp = float(time_data.get('timestamp', os.path.getmtime(image_path)))
                    if lat and lon and lat != 0.0: return lat, lon, timestamp
            except: pass
    return DEFAULT_LAT, DEFAULT_LON, os.path.getmtime(image_path)

def copy_metadata_json(src_img_path, dest_dir):
    """
    Relocates the original JSON to the GitHub-synced directory. 
    Enables ArcGIS pop-ups to provide direct links to raw metadata files.
    """
    json_candidates = [src_img_path + ".json", os.path.splitext(src_img_path)[0] + ".json"]
    for json_path in json_candidates:
        if os.path.exists(json_path):
            json_filename = os.path.basename(json_path)
            dest_json_path = os.path.join(dest_dir, json_filename)
            shutil.copy2(json_path, dest_json_path)
            return json_filename
    return None

def encode_image(pil_img):
    """Encodes images to Base64 format for secure transmission to the OpenAI API."""
    buffered = BytesIO()
    pil_img.save(buffered, format="JPEG")
    return base64.b64encode(buffered.getvalue()).decode('utf-8')

# ==========================================
# --- 4. MULTITHREADED WORKER ---
# ==========================================
def process_single_image(img_path, t_val, conf_label, current_out_dir):
    """
    Processes an individual image. Designed for concurrent execution to 
    minimize total processing time for large datasets.
    """
    try:
        filename = os.path.basename(img_path)
        
        # --- RESUME LOGIC ---
        # Checks for existing files in the output directory to avoid redundant API charges.
        if os.path.exists(os.path.join(current_out_dir, filename)):
            return "SKIPPED"

        # --- PHASE 1: DETECTION ---
        results = detector.single_image_detection(img_path)
        dets = results.get('detections')
        if dets is None or len(dets) == 0: return None

        # Confidence Threshold: Filters for wildlife detections >= 0.80.
        det_ani_idxs = [i for i in range(len(dets)) if int(dets.class_id[i]) == 0 and float(dets.confidence[i]) >= t_val]
        if not det_ani_idxs: return None

        # --- PHASE 2: IMAGE PREPARATION ---
        img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
        draw = ImageDraw.Draw(img)
        
        # Font size 120pt selected for maximum legibility within ArcGIS Web Maps.
        try: font = ImageFont.truetype("arial.ttf", 120)
        except: font = ImageFont.load_default()

        best_species_conf, best_det_conf, best_common = 0.0, 0.0, "Unknown"
        valid_wildlife_saved = False
        
        for idx in det_ani_idxs:
            box = dets.xyxy[idx].tolist()
            det_score = float(dets.confidence[idx])
            
            # --- PHASE 3: CLASSIFICATION ---
            # Cropping to detected animal optimizes API accuracy and bandwidth.
            cropped_img = img.crop((box[0], box[1], box[2], box[3]))
            base64_image = encode_image(cropped_img)

            # NOTE: Verify OpenAI account balance periodically to ensure uninterrupted service.
            api_response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": [{"type": "text", "text": "Identify species: Common Name, 0.99. Format strictly. Human/Statue = Discard."}, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}]}],
                max_tokens=15
            )
            
            reply_text = api_response.choices[0].message.content.strip()
            try:
                label, s_conf_str = reply_text.split(",")
                label, s_conf = label.strip(), float(s_conf_str.strip())
            except: label, s_conf = "Unknown", 0.0

            # Filter: Discards false positives and low-confidence species identifications.
            if label in ["Statue", "Human"] or s_conf < 0.45: continue 

            valid_wildlife_saved = True
            if s_conf > best_species_conf:
                best_species_conf, best_det_conf, best_common = s_conf, det_score, label

            # --- PHASE 4: ANNOTATION ---
            # Labels are anchored to the bottom interior of the bounding box.
            draw.rectangle(box, outline="red", width=12)
            annotation_text = f"{label} S:{s_conf:.2f} D:{det_score:.2f}"
            
            try:
                text_bbox = draw.textbbox((0, 0), annotation_text, font=font)
                text_height = text_bbox[3] - text_bbox[1]
            except: text_height = 120 
            
            draw.text((box[0] + 8, box[3] - text_height - 15), annotation_text, fill="red", font=font)

        if not valid_wildlife_saved: return None 

        # --- PHASE 5: ASSET STORAGE ---
        # Assets must be pushed to a GitHub repository to be hosted for ArcGIS.
        img.save(os.path.join(current_out_dir, filename), quality=80)
        copied_json_name = copy_metadata_json(img_path, current_out_dir)
        
        # --- PHASE 6: DATA COMPILATION ---
        # Prepares record for the final CSV, integrating GitHub-hosted URLs.
        lat, lon, unix_ts = get_metadata_from_json(img_path)
        base_git_url = f"https://raw.githubusercontent.com/rharker-ufl/Wildlife-Capstone-Images/main/results/experiments/{conf_label}"
        
        return {
            "Filename": filename, "Species_Confidence": f"{best_species_conf:.2f}",
            "Detector_Confidence": f"{best_det_conf:.2f}", "Latitude": f"{lat:.5f}", 
            "Longitude": f"{lon:.5f}", "DateTime": datetime.fromtimestamp(unix_ts).strftime('%Y-%m-%d %H:%M:%S'),
            "Common_Name": best_common, "Image_URL": f"{base_git_url}/{filename}",
            "Metadata_URL": f"{base_git_url}/{copied_json_name}" if copied_json_name else "No JSON found"
        }
    except: return None

# ==========================================
# --- 5. EXECUTION CONTROL ---
# ==========================================
if __name__ == '__main__':
    print(f"[{datetime.now().strftime('%H:%M:%S')}] 📂 MILESTONE: Scanning archive...")
    image_files = [os.path.join(archive_path, f) for f in os.listdir(archive_path) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"✅ STATUS: Discovered {len(image_files)} images.")

    t_val = 0.80
    conf_label = f"conf_{int(t_val*100)}"
    
    # Establish folder hierarchy for result organization.
    current_out_dir = os.path.join(github_folder, "results", "experiments", conf_label)
    os.makedirs(current_out_dir, exist_ok=True)
    csv_dir = os.path.join(github_folder, "data", "processed")
    os.makedirs(csv_dir, exist_ok=True)
    
    output_csv = os.path.join(csv_dir, f"Data_{conf_label}.csv")
    csv_rows = []

    process_list = image_files[:TEST_SIZE] if TEST_MODE else image_files
    
    print(f"[{datetime.now().strftime('%H:%M:%S')}] 🧵 MILESTONE: Initiating Multithreaded Pool...")
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_img = {executor.submit(process_single_image, img_path, t_val, conf_label, current_out_dir): img_path for img_path in process_list}
        
        skipped_count = 0
        for future in tqdm(concurrent.futures.as_completed(future_to_img), total=len(process_list), desc=f"AI Processing"):
            result = future.result()
            if result == "SKIPPED":
                skipped_count += 1
            elif result: 
                csv_rows.append(result)

    if skipped_count > 0:
        print(f"⏩ INFO: Resume logic skipped {skipped_count} previously processed images.")

    print(f"[{datetime.now().strftime('%H:%M:%S')}] 📝 MILESTONE: Compiling ArcGIS CSV...")
    fieldnames = ["Filename", "Species_Confidence", "Detector_Confidence", "Latitude", "Longitude", "DateTime", "Common_Name", "Image_URL", "Metadata_URL"]
    
    # Merge new results with existing records to maintain data continuity.
    if os.path.exists(output_csv):
        with open(output_csv, mode='r', newline='') as f:
            reader = csv.DictReader(f)
            old_rows = list(reader)
            existing_filenames = {row['Filename'] for row in csv_rows}
            for row in old_rows:
                if row['Filename'] not in existing_filenames:
                    csv_rows.append(row)

    with open(output_csv, mode='w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"[{datetime.now().strftime('%H:%M:%S')}] 🏁 MILESTONE: Pipeline execution complete. Files prepared for GitHub synchronization.")