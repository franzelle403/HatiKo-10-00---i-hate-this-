from flask import Flask, render_template, request, redirect
import pytesseract, pandas as pd, os, re, cv2 #cv2 = opencv, os = operating system, re = regular expressions
import cv2
import numpy as np
from ultralytics import YOLO

# Load YOLO model once at startup
yolo_model = YOLO("best.pt")

# Tesseract path
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
@app.before_request
def log_request():
    print(f"[{request.method}] {request.path}")

@app.route('/')
def home():
    print("🚀 Rendering index.html")
    return render_template('index.html')

def clean_price_value(raw):
    """
    Convert price strings like:
    $13,90 → 13.90
    PHP 80.50 → 80.50
    12,50CHF → 12.50
    """
    # remove all currency symbols and letters
    cleaned = re.sub(r"[^\d.,]", "", raw)

    # replace comma with dot
    cleaned = cleaned.replace(",", ".")

    return cleaned
#------------------

import uuid

@app.route('/create_trip', methods=['POST'])
def create_trip():
    trip_name = request.form["trip_name"]
    trip_id = str(uuid.uuid4())[:8]

    folder = os.path.join("trips", trip_id)
    os.makedirs(folder, exist_ok=True)

    # save outing name
    with open(os.path.join(folder, "meta.txt"), "w") as f:
        f.write(trip_name)

    return render_template(
        "trip_created.html",
        trip_id=trip_id,
        trip_name=trip_name
    )

@app.route('/trip/<trip_id>')
def trip_page(trip_id):
    trip_folder = os.path.join("trips", trip_id)

    # Read trip name
    try:
        with open(os.path.join(trip_folder, "meta.txt")) as f:
            trip_name = f.read()
    except FileNotFoundError:
        return "Trip not found", 404

    # List all CSV receipts uploaded for this trip
    receipts = [
        f for f in os.listdir(trip_folder)
        if f.lower().endswith(".csv")
    ]

    return render_template(
        "upload.html",
        trip_id=trip_id,
        trip_name=trip_name,
        receipts=receipts
    )


def detect_case(lines):
    combined_count = 0
    name_only = 0
    price_only = 0

    for line in lines:
        low = line.lower()
        if any(x in low for x in ["total", "subtotal", "tax", "vat", "qty", "qty.", "item"]):
            continue

        # price must be at END of line to be considered combined
        price_at_end = bool(re.search(r"(?:[0-9]+(?:[.,]\d{1,2})?)\s*$", line))

        has_letters = bool(re.search(r"[A-Za-z]", line))
        has_numbers = bool(re.search(r"\d", line))

        # a combined line must have letters AND a price at end
        if price_at_end and has_letters:
            combined_count += 1

        elif has_letters and not price_at_end:
            name_only += 1
        elif price_at_end and not has_letters:
            price_only += 1

    # CASE 1: mostly combined rows
    if combined_count >= max(name_only, price_only):
        return 1

    # CASE 2: names then prices
    if name_only > 0 and price_only > 0:
        return 2

    return 1
#################

@app.route('/trip/<trip_id>', methods=['GET'])
def upload_page(trip_id):
    trip_folder = os.path.join("trips", trip_id)

    try:
        with open(os.path.join(trip_folder, "meta.txt")) as f:
            trip_name = f.read()
    except FileNotFoundError:
        return "Trip not found", 404

    receipts = [
        f for f in os.listdir(trip_folder)
        if f.lower().endswith(".csv")
    ]

    selected_file = request.args.get("file", "")

    return render_template(
        "upload.html",
        trip_id=trip_id,
        trip_name=trip_name,
        receipts=receipts,
        selected_file=selected_file
    )


#################
@app.route('/trip/<trip_id>/upload', methods=['POST'])
def upload_receipt(trip_id):
    file = request.files['file']
    trip_folder = os.path.join("trips", trip_id)
    os.makedirs(trip_folder, exist_ok=True)

    filepath = os.path.join(trip_folder, file.filename)

    file.save(filepath)

    img = cv2.imread(filepath)

    # ---- YOLO INFERENCE ----
    results = yolo_model(img)[0]
    print("MODEL CLASSES:", yolo_model.names)

    # save YOLO bounding box visualization
    vis = results.plot()
    cv2.imwrite("debug_yolo_full.jpg", vis)

    # ---- COLLECT OCR CROPS ----
    ocr_targets = []

    for i, box in enumerate(results.boxes):
        cls = int(box.cls[0])
        label = yolo_model.names[cls]

        # process both item name blocks AND price blocks
        if label != "Item":
            continue

        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        crop = img[y1:y2, x1:x2]

        # save for debugging
        cv2.imwrite(f"debug_crop_{i}_{label}.jpg", crop)

        ocr_targets.append((label, crop))

    # ---- OCR all collected crops ----
    names = []
    prices = []

    for idx, (label, crop) in enumerate(ocr_targets):

        # SAVE ORIGINAL CROP
        cv2.imwrite(f"debug_crop_{idx}_{label}.jpg", crop)

        # ---- PREPROCESS ----
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

        # SAVE PROCESSED DEBUG (NUMBERED)
        cv2.imwrite(f"debug_processed_{idx}.jpg", gray)

        # ---- OCR ----
        text = pytesseract.image_to_string(gray)
        print(f"\n===== OCR BLOCK {idx} =====")
        print(text)

        # Split lines
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        if not lines:
            continue

        # 🔥 CASE DETECTION
        case_type = detect_case(lines)
        print("DETECTED CASE:", case_type)


        # ----------------------------------------------------
        # CASE 1: Name + price in same line
        # ----------------------------------------------------
        if case_type == 1:
            for line in lines:
                low = line.lower()
                if any(x in low for x in ["total", "subtotal", "tax", "vat"]):
                    continue

                # 1) Strong combined-line detector
                combined = re.search(
                    r"(.+?)\s+(?:[₱$€£]|PHP|EUR|USD|CHF|RM)?\s*([0-9]{1,5}(?:[.,]\d{1,2})?)",
                    line
                )

                if combined:
                    # item name
                    item_name = combined.group(1).strip()
                    item_name = re.sub(r"^\s*\d+\s*[A-Za-z]?\s+", "", item_name)  # REMOVE QTY

                    # remove leading quantity: "1 Venti Mocha Latte" → "Venti Mocha Latte"
                    item_name = re.sub(r"^\s*\d+\s+", "", item_name)

                    # FULL PRICE IS IN GROUP 2 (integer + optional decimals)
                    raw_price = combined.group(2)

                    # clean currency, commas → dots
                    item_price = clean_price_value(raw_price)

                    names.append(item_name)
                    prices.append(item_price)
                    continue

                # 2) OLD pattern fallback
                old_match = re.search(
                    r"(.+?)\s+(?:[₱$€£]|PHP|EUR|USD|CHF|RM)?\s*([0-9]+(?:[.,]\d{1,2}))$",
                    line
                )
                if old_match:
                    item_name = old_match.group(1).strip()
                    item_name = re.sub(r"^\s*\d+\s*[A-Za-z]?\s+", "", item_name)  # REMOVE QTY
                    item_name = re.sub(r"^\s*\d+\s+", "", item_name)  # remove qty
                    item_price = clean_price_value(old_match.group(2))
                    names.append(item_name)
                    prices.append(item_price)
                    continue

                # 3) Glued names like "Gyoza6"
                if re.match(r"^[A-Za-z\s]+[0-9]+$", line):
                    clean_name = re.match(r"^[A-Za-z\s]+", line).group(0)
                    names.append(clean_name.strip())
                    continue

                # # fallback: treat as name-only or price-only
                # if re.search(r"[A-Za-z]", line) and not re.search(r"[0-9]", line):
                #     names.append(line)
                # elif re.search(r"[0-9]", line) and not re.search(r"[A-Za-z]", line):
                #     prices.append(line.replace(",", "."))

        # ----------------------------------------------------
        # CASE 2: Names on top, Prices on bottom
        # ----------------------------------------------------
        else:
            name_lines = []
            price_lines = []

            for line in lines:
                low = line.lower()

                # 🔥 APPLY BLACKLIST for junk lines
                if any(x in low for x in [
                    "total", "subtotal", "tax", "vat",
                    "qty", "qty.", "item", "menu", "nenu"
                ]):
                    continue

                # detect price anywhere in line
                # supports: 8, 8.00, 8,00, $8, PHP 8.00
                has_price = bool(re.search(r"\d+(?:[.,]\d{1,2})?", line))

                # detect any letters
                has_letters = bool(re.search(r"[A-Za-z]", line))

                # -------------------------
                # NAME LINE (letters only)
                # -------------------------
                if has_letters and not has_price:
                    # remove leading quantity like "1", "1L", "1 M "
                    clean_name = re.sub(r"^\s*\d+\s*[A-Za-z]?\s+", "", line).strip()
                    name_lines.append(clean_name)

                # -------------------------
                # PRICE LINE (numbers only)
                # -------------------------
                elif has_price and not has_letters:
                    # remove currency and symbols
                    clean_price = re.sub(r"[^\d.,]", "", line)
                    clean_price = clean_price.replace(",", ".")

                    # Fix things like "8." → "8"
                    if clean_price.endswith("."):
                        clean_price = clean_price[:-1]

                    price_lines.append(clean_price)

                # -------------------------
                # MIXED LINE (letters + price)
                # Tesseract does this often
                # -------------------------
                elif has_price and has_letters:
                    # treat as name-only (to preserve order)
                    clean_mixed = re.sub(r"^\s*\d+\s*[A-Za-z]?\s+", "", line)  # remove qty
                    clean_mixed = re.sub(r"\d+(?:[.,]\d{1,2})?", "", clean_mixed).strip()
                    if clean_mixed:  # avoid blank names
                        name_lines.append(clean_mixed)

            # -------------------------
            # MATCH NAMES → PRICES
            # -------------------------
            for n, p in zip(name_lines, price_lines):
                names.append(n)
                prices.append(p)



    # ---- PAIR NAMES + PRICES ----
    items = []
    for n, p in zip(names, prices):
        try:
            items.append({"name": n, "price": float(p)})
        except:
            pass

    print("\nFINAL EXTRACTED ITEMS:", items)
    # Save extracted items as CSV

    ######
    df = pd.DataFrame(items)
    csv_filename = file.filename + ".csv"
    csv_path = os.path.join(trip_folder, csv_filename)
    df.to_csv(csv_path, index=False)
    ###### 

    return render_template(
        'items.html',
        items=items,
        trip_id=trip_id
    )

########

@app.route('/trip/<trip_id>/combined')
def combined_receipts(trip_id):
    trip_folder = os.path.join("trips", trip_id)

    # Load trip name
    try:
        with open(os.path.join(trip_folder, "meta.txt")) as f:
            trip_name = f.read()
    except:
        return "Trip not found", 404

    # Get all .csv files only
    csv_files = [
        f for f in os.listdir(trip_folder)
        if f.lower().endswith(".csv")
    ]

    grouped = []  # <-- THIS MUST BE A LIST

    for csv_file in csv_files:
        csv_path = os.path.join(trip_folder, csv_file)
        df = pd.read_csv(csv_path)

        items_list = []
        for _, row in df.iterrows():
            items_list.append({
                "name": row["name"],
                "price": float(row["price"])
            })

        grouped.append({
            "filename": csv_file.replace(".csv", ""),
            "items": items_list
        })

    return render_template(
        "combined.html",
        trip_id=trip_id,
        trip_name=trip_name,
        grouped=grouped
    )

######### rename 

#from flask import redirect#, url_for maybe not needed

# @app.route('/trip/<trip_id>/rename', methods=['POST'])
# def rename_receipt(trip_id):
#     trip_folder = os.path.join("trips", trip_id)

#     old_name = request.form['old_name']
#     new_raw = request.form['new_name']

#     new_raw = re.sub(r'[^A-Za-z0-9_\- ]', '', new_raw)
#     old_ext = os.path.splitext(old_name)[1]
#     new_base = os.path.splitext(new_raw)[0]

#     new_img_name = new_base + old_ext
#     new_csv_name = new_img_name + ".csv"

#     old_img_path = os.path.join(trip_folder, old_name)
#     old_csv_path = os.path.join(trip_folder, old_name + ".csv")

#     new_img_path = os.path.join(trip_folder, new_img_name)
#     new_csv_path = os.path.join(trip_folder, new_csv_name)

#     if os.path.exists(old_img_path):
#         os.rename(old_img_path, new_img_path)
#     if os.path.exists(old_csv_path):
#         os.rename(old_csv_path, new_csv_path)

#     # 🔥 redirect safely to upload screen (GET OK!)
#     return redirect(f"/trip/{trip_id}")


############

@app.route('/compute', methods=['POST'])
def compute():
    print("\n====================")
    print("🔥 ENTERED /compute")
    print("====================")

    # Raw form dump
    print("📩 RAW FORM DATA:", dict(request.form))

    total_rows = int(request.form.get('total_rows', 0))
    origin = request.form.get("origin", "single")
    selected_ids = set(request.form.getlist('pick'))
    trip_id = request.form.get("trip_id")

    print(f"👉 total_rows = {total_rows}")
    print(f"👉 selected_ids = {selected_ids}")
    print(f"👉 origin = '{origin}'")
    print(f"👉 trip_id = {trip_id}")

    breakdown, total = [], 0.0
    items = []

    print("\n----- STEP 1: READING ITEMS FROM FORM -----")
    for i in range(total_rows):
        name = request.form.get(f"name_{i}", "")
        price_raw = request.form.get(f"price_{i}", 0)
        price = float(price_raw or 0)

        print(f"[{i}] name={name} price={price_raw} parsed_price={price}")

        items.append({"name": name, "price": price})

        if str(i) in selected_ids:
            n = int(request.form.get(f"split_{i}", 1))
            share = price / max(n, 1)

            print(f"   ✔ Selected! n={n} → share={share}")

            breakdown.append({
                "name": name,
                "price": price,
                "n": n,
                "share": share
            })

            total += share

    print("\n----- STEP 2: FINAL BREAKDOWN -----")
    print("Breakdown list:", breakdown)
    print("TOTAL =", total)

    # =========================================
    #  ORIGIN: COMBINED / GROUPED
    # =========================================
    print("\n----- STEP 3: CHECKING ORIGIN -----")
    if origin == "combined":
        print("🔥 origin indicates COMBINED mode")

        trip_folder = os.path.join("trips", trip_id)
        print(f"📂 trip_folder = {trip_folder}")

        csv_files = [
            f for f in os.listdir(trip_folder)
            if f.lower().endswith(".csv")
        ]
        print("📄 CSV found:", csv_files)

        grouped = []

        for csv_file in csv_files:
            print(f"   ➤ Reading CSV: {csv_file}")
            csv_path = os.path.join(trip_folder, csv_file)
            df = pd.read_csv(csv_path)

            block_items = []
            for _, row in df.iterrows():
                block_items.append({
                    "name": row["name"],
                    "price": float(row["price"])
                })

            grouped.append({
                "filename": csv_file.replace(".csv", ""),
                "items": block_items
            })

            print("   Items loaded:", block_items)

        trip_name = "All Receipts"
        meta_path = os.path.join(trip_folder, "meta.txt")
        if os.path.exists(meta_path):
            try:
                with open(meta_path) as meta_file:
                    meta_val = meta_file.read().strip()
                    if meta_val:
                        trip_name = meta_val
            except Exception as err:
                print("⚠️ Unable to read trip name:", err)

        print("\n📤 RETURNING combined.html\n")
        return render_template(
            "combined.html",
            trip_id=trip_id,
            items=items,
            selected=selected_ids,
            grouped=grouped,
            breakdown=breakdown,
            total=total,
            trip_name=trip_name
        )

    # =========================================
    #  ORIGIN: SINGLE
    # =========================================
    print("🔥 origin indicates SINGLE mode")
    print("📤 RETURNING items.html\n")

    return render_template(
        "items.html",
        trip_id=trip_id,
        items=items,
        selected=selected_ids,
        breakdown=breakdown,
        total=total
    )



    

if __name__ == '__main__': #double check 
    app.run(debug=True)
