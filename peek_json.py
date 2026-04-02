import json
import os

json_path = r"C:\GEO-AI-Capstone2\SpeciesNet_Full_Output.json"

if not os.path.exists(json_path):
    print("Cannot find the file!")
    exit()

with open(json_path, 'r') as f:
    data = json.load(f)

# Look at the first image entry to see what's inside
if 'images' in data and len(data['images']) > 0:
    first_image = data['images'][0]
    print("--- JSON Structure Found ---")
    print(f"File: {first_image.get('file')}")
    
    detections = first_image.get('detections', [])
    if len(detections) > 0:
        print(f"Detections found: {len(detections)}")
        print(f"Keys inside detection: {detections[0].keys()}")
        if 'bbox' in detections[0]:
            print("✅ SUCCESS: Bounding boxes ARE in this file!")
        else:
            print("❌ MISSING: 'bbox' key not found in detections.")
    else:
        print("❌ EMPTY: No detections found for the first image.")
else:
    print("❌ ERROR: This JSON doesn't follow the standard MegaDetector/SpeciesNet format.")