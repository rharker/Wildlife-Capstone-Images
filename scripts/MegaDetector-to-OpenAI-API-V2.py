"""
====================================================================================
WILDLIFE CAPSTONE: MULTITHREADED HYBRID AI PIPELINE (CPU VERBOSE EDITION)
====================================================================================
This script performs an end-to-end data processing pipeline using Multithreading:
1. Hardcoded for CPU processing to ensure stability and bypass GPU "hangs."
2. Scans a local, raw archive of camera trap/Google Takeout images.
3. Uses MegaDetector (AI) to find bounding boxes of potential animals.
4. Multithreads the OpenAI API calls (GPT-4o-mini) to rapidly identify species.
5. Filters out false positives (Humans, Statues, Vehicles, Low Confidence).
6. Saves the annotated image (120pt bottom-aligned fonts) and JSON to GitHub.
7. Generates an ArcGIS-ready CSV containing coordinates and GitHub URLs.

MILESTONE LOGGING: Added verbose print statements to track script progress.
====================================================================================
"""

import os, csv, json, torch, base64, shutil
import concurrent.futures
from io import BytesIO
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont, ImageOps
from tqdm import tqdm
from openai import OpenAI
from PytorchWildlife.models import detection as pw_det

# ==========================================
# --- 1. SETTINGS & PATHS ---
# ==========================================
TEST_MODE = False
TEST_SIZE = 50  

archive_path = r"C:\GIS4123C_Raw_Image_Archive"
github_folder = r"C:\Wildlife-Capstone-Images"

DEFAULT_LAT, DEFAULT_LON = 29.6516, -82.3248
MAX_WORKERS = 4  

print(f"[{datetime.now().strftime('%H:%M:%S')}] 🚀 MILESTONE: Script started. Initializing OpenAI client...")
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# ==========================================
# --- 2. HARDWARE INITIALIZATION ---
# ==========================================
print(f"[{datetime.now().strftime('%H:%M:%S')}] ⚙️  MILESTONE: Configuring Hardware...")
DEVICE = "cpu"
print(f"✅ STATUS: Device locked to CPU to bypass CUDA handshake delays.")

print(f"[{datetime.now().strftime('%H:%M:%S')}] 🧠 MILESTONE: Loading MegaDetector V5 (This step 'Fuses Layers' and may take 1-3 mins)...")
detector = pw_det.MegaDetectorV5(device=DEVICE)
print(f"✅ STATUS: MegaDetector loaded successfully.")

# ==========================================
# --- 3. HELPER FUNCTIONS ---
# ==========================================
def get_metadata_from_json(image_path):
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
    json_candidates = [src_img_path + ".json", os.path.splitext(src_img_path)[0] + ".json"]
    for json_path in json_candidates:
        if os.path.exists(json_path):
            json_filename = os.path.basename(json_path)
            dest_json_path = os.path.join(dest_dir, json_filename)
            shutil.copy2(json_path, dest_json_path)
            return json_filename
    return None

def encode_image(pil_img):
    buffered = BytesIO()
    pil_img.save(buffered, format="JPEG")
    return base64.b64encode(buffered.getvalue()).decode('utf-8')

# ==========================================
# --- 4. THE THREADED WORKER ---
# ==========================================
def process_single_image(img_path, t_val, conf_label, current_out_dir):
    try:
        filename = os.path.basename(img_path)
        results = detector.single_image_detection(img_path)
        dets = results.get('detections')
        if dets is None or len(dets) == 0: return None

        det_ani_idxs = [i for i in range(len(dets)) if int(dets.class_id[i]) == 0 and float(dets.confidence[i]) >= t_val]
        if not det_ani_idxs: return None

        img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
        draw = ImageDraw.Draw(img)
        
        try: font = ImageFont.truetype("arial.ttf", 120)
        except: font = ImageFont.load_default()

        best_species_conf, best_det_conf, best_common = 0.0, 0.0, "Unknown"
        valid_wildlife_saved = False
        
        for idx in det_ani_idxs:
            box = dets.xyxy[idx].tolist()
            det_score = float(dets.confidence[idx])
            cropped_img = img.crop((box[0], box[1], box[2], box[3]))
            base64_image = encode_image(cropped_img)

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

            if label in ["Statue", "Human"] or s_conf < 0.45: continue 

            valid_wildlife_saved = True
            if s_conf > best_species_conf:
                best_species_conf, best_det_conf, best_common = s_conf, det_score, label

            draw.rectangle(box, outline="red", width=12)
            annotation_text = f"{label} S:{s_conf:.2f} D:{det_score:.2f}"
            
            try:
                text_bbox = draw.textbbox((0, 0), annotation_text, font=font)
                text_height = text_bbox[3] - text_bbox[1]
            except: text_height = 120 
            
            draw.text((box[0] + 8, box[3] - text_height - 15), annotation_text, fill="red", font=font)

        if not valid_wildlife_saved: return None 

        img.save(os.path.join(current_out_dir, filename), quality=80)
        copied_json_name = copy_metadata_json(img_path, current_out_dir)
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
# --- 5. MAIN PIPELINE EXECUTION ---
# ==========================================
if __name__ == '__main__':
    print(f"[{datetime.now().strftime('%H:%M:%S')}] 📂 MILESTONE: Scanning source archive...")
    image_files = [os.path.join(archive_path, f) for f in os.listdir(archive_path) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"✅ STATUS: Found {len(image_files)} total images.")

    t_val = 0.80
    conf_label = f"conf_{int(t_val*100)}"
    current_out_dir = os.path.join(github_folder, "results", "experiments", conf_label)
    os.makedirs(current_out_dir, exist_ok=True)

    csv_dir = os.path.join(github_folder, "data", "processed")
    os.makedirs(csv_dir, exist_ok=True)
    output_csv = os.path.join(csv_dir, f"Data_{conf_label}.csv")
    csv_rows = []

    process_list = image_files[:TEST_SIZE] if TEST_MODE else image_files
    
    print(f"[{datetime.now().strftime('%H:%M:%S')}] 🧵 MILESTONE: Starting Multithreaded Pool (Workers: {MAX_WORKERS})...")
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_img = {executor.submit(process_single_image, img_path, t_val, conf_label, current_out_dir): img_path for img_path in process_list}
        
        for future in tqdm(concurrent.futures.as_completed(future_to_img), total=len(process_list), desc=f"AI Processing"):
            result = future.result()
            if result: csv_rows.append(result)

    print(f"[{datetime.now().strftime('%H:%M:%S')}] 📝 MILESTONE: Processing complete. Writing ArcGIS CSV...")
    fieldnames = ["Filename", "Species_Confidence", "Detector_Confidence", "Latitude", "Longitude", "DateTime", "Common_Name", "Image_URL", "Metadata_URL"]
    with open(output_csv, mode='w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"[{datetime.now().strftime('%H:%M:%S')}] 🏁 MILESTONE: All tasks complete. Results ready in: {github_folder}")