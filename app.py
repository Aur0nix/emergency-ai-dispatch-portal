import os
import csv
import io
import sqlite3
import math
import random
import time
import smtplib
import base64
import json
import urllib.request
import urllib.parse
from email.message import EmailMessage
from flask import Flask, request, render_template, redirect, url_for, session, Response, jsonify
from werkzeug.utils import secure_filename
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from gemini_triage import analyze_incident_with_gemini

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "super_secret_mini_project_key")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "emergency.db")

@app.template_filter("mask_contact")
def mask_contact(contact):
    if not contact:
        return ""
    if "@" in contact:
        local, domain = contact.split("@", 1)
        if len(local) <= 2:
            return local[0] + "***@" + domain
        return local[:2] + "***@" + domain
    if len(contact) >= 4:
        return contact[:2] + "*" * (len(contact) - 4) + contact[-2:]
    return "***"

def get_db():
    return sqlite3.connect(DB_PATH, timeout=10)

UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

ALL_DEPARTMENTS = [
    "Medical", "Fire", "Police", "Utility", "Flood",
    "Hazmat", "Disaster", "Structural", "Traffic", "Wildlife"
]

# --- 1A. AI MODEL FOR SEVERITY PREDICTION ---
severity_texts = [
    "major highway accident unconscious bleeding heavily critical",
    "heart attack chest pain not breathing cardiac arrest",
    "massive building fire trapped smoke explosion",
    "severe head injury multiple casualties collapsed",
    "building collapsed people trapped under debris critical",
    "toxic chemical gas leak people fainting explosion risk",
    "flash flood car submerged people drowning trapped",
    "high voltage live wire fallen on road electrocution danger",
    "minor leg sprain small cut need basic first aid",
    "fender bender car scratch no injuries",
    "smoke coming from trash can small spark",
    "small tree branch fallen on side road minor obstruction",
    "stray dog injured minor limping near park",
    "fractured arm road bike fall moderate pain",
    "high fever dizziness dehydration need ambulance",
    "waterlogging knee deep street stalled vehicles",
    "transformer sparking power outage neighborhood",
    "truck breakdown blocking highway lane traffic jam",
    "snake spotted inside house compound need wildlife rescue"
]
severity_labels = [
    "Critical", "Critical", "Critical", "Critical",
    "Critical", "Critical", "Critical", "Critical",
    "Low", "Low", "Low", "Low", "Low",
    "High", "High", "High", "High", "High", "High"
]

sev_vectorizer = TfidfVectorizer()
X_sev = sev_vectorizer.fit_transform(severity_texts)
severity_model = MultinomialNB()
severity_model.fit(X_sev, severity_labels)

# --- 1B. AI MODEL FOR AUTO-DEPARTMENT DETECTION ---
dept_texts = [
    "accident unconscious bleeding heart attack chest pain ambulance injury fever",
    "building fire flames smoke burning explosion forest fire",
    "robbery assault theft weapon threat crime patrol police safety",
    "live electric wire transformer blast power pole sparking electrocution",
    "flood waterlogging submerged car drowning overflowing lake drain",
    "gas leak lpg cylinder smell chemical spill toxic fumes acid",
    "uprooted tree fallen tree landslide storm debris blocking road",
    "building collapse cracked wall roof caved in trapped debris structural",
    "highway pileup overturned truck vehicle breakdown towing traffic jam",
    "injured animal stray dog cow hit snake rescue wildlife bird"
]
dept_labels = [
    "Medical", "Fire", "Police", "Utility", "Flood",
    "Hazmat", "Disaster", "Structural", "Traffic", "Wildlife"
]

dept_vectorizer = TfidfVectorizer()
X_dept = dept_vectorizer.fit_transform(dept_texts)
dept_model = MultinomialNB()
dept_model.fit(X_dept, dept_labels)

# --- PRE-ARRIVAL SAFETY INSTRUCTIONS FOR ALL 10 DEPARTMENTS ---
def get_safety_tips(etype, severity):
    tips = {
        "Medical": "1. Do NOT move the patient if a neck/spinal injury is suspected. 2. Apply firm pressure to bleeding wounds. 3. Check breathing—begin CPR immediately if unresponsive.",
        "Fire": "1. Evacuate immediately via stairs (NEVER use elevators). 2. Stay low under smoke and cover nose/mouth with a damp cloth. 3. Shut off gas/power only if safe.",
        "Police": "1. Move to a secure, locked location away from danger. 2. Keep your phone on silent if hiding. 3. Do not confront suspects; wait for patrol arrival.",
        "Utility": "1. Stay at least 10 meters (30 feet) away from downed power lines or sparking transformers. 2. Never touch wet surfaces near live wires. 3. Warn passersby away.",
        "Flood": "1. Move immediately to higher ground or upper floors. 2. Never walk or drive through fast-moving floodwater. 3. Avoid submerged electrical poles.",
        "Hazmat": "1. Move upwind (against the wind) away from gas/chemical fumes. 2. Do NOT light matches, switches, or phones near a gas leak. 3. Cover mouth/eyes and seek fresh air.",
        "Disaster": "1. Stay clear of unstable trees, loose rocks, and overhead cables. 2. Park vehicles safely away from blocked roads. 3. Watch for secondary landslides or falling branches.",
        "Structural": "1. Exit the building immediately if cracks widen or debris falls. 2. If trapped, cover your mouth with cloth and tap on pipes/walls so rescuers can hear you.",
        "Traffic": "1. Turn on hazard warning lights immediately. 2. Move passengers behind highway guardrails away from oncoming traffic. 3. Place warning triangles if safe.",
        "Wildlife": "1. Keep a safe distance and do not corner, touch, or provoke the animal. 2. Keep children and pets indoors. 3. Keep the animal in sight from afar for rescuers."
    }
    prefix = "🚨 CRITICAL PRIORITY: " if severity == "Critical" else ""
    return prefix + tips.get(etype, tips["Medical"])

# --- 2. HAVERSINE DISTANCE FORMULA (in km) ---
def calculate_distance(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2)**2
    return round(R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a)), 2)

# --- 3. DATABASE INITIALIZATION ---
def init_db():
    conn = get_db()
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS resources
                 (id INTEGER PRIMARY KEY, name TEXT, type TEXT, lat REAL, lon REAL, status TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS incidents
                 (id INTEGER PRIMARY KEY, description TEXT, type TEXT, severity TEXT, lat REAL, lon REAL,
                  assigned_unit TEXT, distance_km REAL, image_file TEXT, eta_mins INTEGER,
                  confidence REAL, status TEXT, backup_unit TEXT, ai_engine TEXT, ai_summary TEXT,
                  reporter_contact TEXT, citizen_email TEXT, report_count INTEGER DEFAULT 1,
                  created_at REAL DEFAULT 0)''')

    for col in [
        "image_file TEXT",
        "eta_mins INTEGER DEFAULT 0",
        "confidence REAL DEFAULT 88.5",
        "status TEXT DEFAULT 'Dispatched'",
        "backup_unit TEXT DEFAULT ''",
        "ai_engine TEXT DEFAULT 'Local Naive Bayes'",
        "ai_summary TEXT DEFAULT ''",
        "reporter_contact TEXT DEFAULT ''",
        "citizen_email TEXT DEFAULT ''",
        "report_count INTEGER DEFAULT 1",
        "created_at REAL DEFAULT 0"
    ]:
        try:
            c.execute(f"ALTER TABLE incidents ADD COLUMN {col}")
        except sqlite3.OperationalError:
            pass

    existing_types = {row[0] for row in c.execute("SELECT DISTINCT type FROM resources").fetchall()}
    seed_units = [
        ("Ambulance-101", "Medical", 12.9716, 77.5946, "Available"),
        ("Ambulance-102", "Medical", 12.9352, 77.6245, "Available"),
        ("Fire-Unit-201", "Fire", 12.9784, 77.6408, "Available"),
        ("Fire-Unit-202", "Fire", 12.9141, 77.6101, "Available"),
        ("Police-Patrol-301", "Police", 12.9279, 77.5831, "Available"),
        ("Power-Utility-401", "Utility", 12.9698, 77.7500, "Available"),
        ("Flood-Boat-501", "Flood", 12.9141, 77.6101, "Available"),
        ("Hazmat-Chem-601", "Hazmat", 13.0068, 77.5813, "Available"),
        ("Disaster-NDRF-701", "Disaster", 12.9716, 77.5946, "Available"),
        ("Structural-Rescue-801", "Structural", 12.9352, 77.6245, "Available"),
        ("Highway-Tow-901", "Traffic", 12.9141, 77.6101, "Available"),
        ("Wildlife-Squad-1001", "Wildlife", 12.9784, 77.6408, "Available")
    ]
    for unit in seed_units:
        if unit[1] not in existing_types:
            c.execute("INSERT INTO resources (name, type, lat, lon, status) VALUES (?, ?, ?, ?, ?)", unit)

    conn.commit()
    conn.close()

init_db()

def find_nearest_unit(cursor, dept_type, lat, lon):
    units = cursor.execute(
        "SELECT id, name, lat, lon FROM resources WHERE type=? AND status='Available'",
        (dept_type,)
    ).fetchall()
    best_id, best_name, min_dist = None, None, 0.0
    for u_id, name, u_lat, u_lon in units:
        d = calculate_distance(lat, lon, u_lat, u_lon)
        if best_id is None or d < min_dist:
            best_id = u_id
            best_name = name
            min_dist = d
    return best_id, best_name, min_dist

# --- 4. CITIZEN NOTIFICATION HELPERS & PUBLIC CITIZEN SOS ROUTES ---
def send_citizen_notification(contact, subject, message):
    if not contact:
        return False, "No contact provided"
    if "@" in contact:
        mail_user = os.environ.get("MAIL_EMAIL", "").strip()
        mail_pass = os.environ.get("MAIL_APP_PASSWORD", "").strip()
        if not mail_user or not mail_pass:
            return False, "Demo Mode (Gmail SMTP not configured)"
        try:
            msg = EmailMessage()
            msg["Subject"] = subject
            msg["From"] = mail_user
            msg["To"] = contact
            msg.set_content(message)
            with smtplib.SMTP("smtp.gmail.com", 587, timeout=10) as server:
                server.starttls()
                server.login(mail_user, mail_pass)
                server.send_message(msg)
            return True, "Email sent via Gmail SMTP"
        except Exception as e:
            return False, f"Demo Mode ({e})"
    else:
        fast2sms_key = os.environ.get("FAST2SMS_API_KEY", "").strip()
        if fast2sms_key:
            try:
                payload = urllib.parse.urlencode({
                    "message": message,
                    "route": "q",
                    "numbers": contact
                }).encode("utf-8")
                req = urllib.request.Request(
                    "https://www.fast2sms.com/dev/bulkV2",
                    data=payload,
                    headers={"authorization": fast2sms_key, "Content-Type": "application/x-www-form-urlencoded"}
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    if resp.status == 200:
                        return True, "SMS sent via Fast2SMS"
            except Exception as e:
                return False, f"Demo Mode ({e})"

        twilio_sid = os.environ.get("TWILIO_ACCOUNT_SID", "").strip()
        twilio_token = os.environ.get("TWILIO_AUTH_TOKEN", "").strip()
        twilio_from = os.environ.get("TWILIO_FROM_NUMBER", "").strip()
        if twilio_sid and twilio_token and twilio_from:
            try:
                to_number = contact if contact.startswith("+") else f"+91{contact}"
                data = urllib.parse.urlencode({
                    "To": to_number,
                    "From": twilio_from,
                    "Body": message
                }).encode("utf-8")
                auth_b64 = base64.b64encode(f"{twilio_sid}:{twilio_token}".encode("utf-8")).decode("utf-8")
                req = urllib.request.Request(
                    f"https://api.twilio.com/2010-04-01/Accounts/{twilio_sid}/Messages.json",
                    data=data,
                    headers={"Authorization": f"Basic {auth_b64}"}
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    if 200 <= resp.status < 300:
                        return True, "SMS sent via Twilio"
            except Exception as e:
                return False, f"Demo Mode ({e})"

        return False, "Demo Mode (SMS provider not configured)"

# --- 4. PUBLIC CITIZEN SOS ROUTES ---
@app.route("/")
def index():
    if not session.get("citizen_contact"):
        return redirect(url_for("citizen_login"))
    return render_template(
        "index.html",
        departments=ALL_DEPARTMENTS,
        citizen_contact=session.get("citizen_contact")
    )

@app.route("/citizen_login", methods=["GET", "POST"])
def citizen_login():
    error = None
    if request.method == "POST":
        contact = request.form.get("contact", "").strip()
        if not contact:
            error = "Please enter your Mobile Number or Gmail."
        elif ("@" in contact and "." in contact) or (contact.isdigit() and len(contact) == 10):
            session["citizen_contact"] = contact
            return redirect(url_for("index"))
        else:
            error = "Enter a valid 10-digit Mobile Number or Gmail address."
    return render_template("citizen_login.html", error=error)

@app.route("/citizen_logout")
def citizen_logout():
    session.pop("citizen_contact", None)
    return redirect(url_for("citizen_login"))

@app.route("/report", methods=["POST"])
def report():
    reporter_contact = session.get("citizen_contact", "")
    desc = request.form["description"]
    citizen_email = request.form.get("email", "").strip()
    selected_type = request.form["type"]
    lat = float(request.form["lat"])
    lon = float(request.form["lon"])

    image_filename = None
    image_full_path = None
    if "photo" in request.files:
        photo = request.files["photo"]
        if photo and photo.filename != "":
            image_filename = secure_filename(photo.filename)
            image_full_path = os.path.join(app.config["UPLOAD_FOLDER"], image_filename)
            photo.save(image_full_path)

    # AI Triage: Try Gemini Helium (multimodal text + photo), fall back to local Naive Bayes
    ai_detected = (selected_type == "Auto")
    gemini_result = analyze_incident_with_gemini(desc, selected_type, image_full_path)

    if gemini_result:
        etype = gemini_result["department"]
        severity = gemini_result["severity"]
        confidence = gemini_result["confidence"]
        safety_tips = gemini_result["safety_tips"] or get_safety_tips(etype, severity)
        ai_engine = gemini_result["engine"]
        ai_summary = gemini_result["visual_assessment"]
    else:
        # Fallback AI 1: Severity + Confidence
        sev_vec = sev_vectorizer.transform([desc])
        severity = severity_model.predict(sev_vec)[0]
        confidence = round(max(severity_model.predict_proba(sev_vec)[0]) * 100, 1)

        # Fallback AI 2: Auto-Department Detection when "Auto" is chosen
        if selected_type == "Auto":
            dept_vec = dept_vectorizer.transform([desc])
            etype = dept_model.predict(dept_vec)[0]
        else:
            etype = selected_type

        safety_tips = get_safety_tips(etype, severity)
        ai_engine = "Local Naive Bayes"
        ai_summary = ""

    conn = get_db()
    c = conn.cursor()
    now_ts = time.time()

    # Smart Clustering: check active same-department incidents within 500m (0.5 km) in last 15 mins
    recent_active = c.execute("""
        SELECT id, lat, lon, assigned_unit, distance_km, eta_mins, COALESCE(backup_unit, ''),
               COALESCE(confidence, 88.5), severity, COALESCE(report_count, 1)
        FROM incidents
        WHERE type=? AND COALESCE(status, 'Dispatched') != 'Resolved'
          AND COALESCE(created_at, 0) >= ?
        ORDER BY id DESC
    """, (etype, now_ts - 900)).fetchall()

    matched = None
    for row in recent_active:
        if calculate_distance(lat, lon, row[1], row[2]) <= 0.5:
            matched = row
            break

    if matched:
        incident_id, _, _, best_unit, min_dist, eta_mins, backup_unit, old_conf, old_sev, old_count = matched
        new_count = old_count + 1
        confidence = min(99.9, round(max(float(old_conf), float(confidence)) + 2.5, 1))
        severity = "Critical" if (old_sev == "Critical" or severity == "Critical" or new_count >= 3) else old_sev
        c.execute(
            "UPDATE incidents SET report_count=?, confidence=?, severity=? WHERE id=?",
            (new_count, confidence, severity, incident_id)
        )
        conn.commit()
        conn.close()

        notify_target = citizen_email or reporter_contact
        notif_preview = (
            f"Incident #{incident_id} Merged ({new_count} Citizens Reported) | Dept: {etype} | Severity: {severity} | "
            f"Unit: {best_unit} (ETA {eta_mins} mins). Safety Tips: {safety_tips}"
        )
        notif_sent, notif_status = send_citizen_notification(
            notify_target,
            f"Emergency SOS #{incident_id} Update ({etype} - {severity})",
            notif_preview
        )
        return render_template(
            "index.html",
            departments=ALL_DEPARTMENTS,
            citizen_contact=reporter_contact,
            citizen_name=session.get("citizen_name", ""),
            success=True,
            merged_duplicate=True,
            report_count=new_count,
            incident_id=incident_id,
            etype=etype,
            ai_detected=ai_detected,
            severity=severity,
            confidence=confidence,
            unit=best_unit,
            backup_unit=backup_unit,
            dist=min_dist,
            eta=eta_mins,
            first_aid=safety_tips,
            ai_engine=ai_engine,
            ai_summary=ai_summary,
            notif_sent=notif_sent,
            notif_status=notif_status,
            notif_preview=notif_preview
        )

    # Primary Unit Allocation
    best_id, best_unit, min_dist = find_nearest_unit(c, etype, lat, lon)
    eta_mins = 0
    if best_id:
        c.execute("UPDATE resources SET status='Busy' WHERE id=?", (best_id,))
        eta_mins = max(2, int(round(min_dist * 1.5)))
    else:
        best_unit = "Waitlisted (No Unit Free)"

    # Multi-Unit Dispatch: If Critical, also dispatch a secondary support unit
    backup_unit = ""
    if severity == "Critical":
        backup_dept = "Fire" if etype == "Medical" else "Medical"
        b_id, b_name, _ = find_nearest_unit(c, backup_dept, lat, lon)
        if b_id:
            c.execute("UPDATE resources SET status='Busy' WHERE id=?", (b_id,))
            backup_unit = b_name

    c.execute("""INSERT INTO incidents
                 (description, type, severity, lat, lon, assigned_unit, distance_km, image_file, eta_mins, confidence, status, backup_unit, ai_engine, ai_summary, reporter_contact, citizen_email, report_count, created_at)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Dispatched', ?, ?, ?, ?, ?, 1, ?)""",
              (desc, etype, severity, lat, lon, best_unit, min_dist, image_filename, eta_mins, confidence, backup_unit, ai_engine, ai_summary, reporter_contact, citizen_email, now_ts))
    incident_id = c.lastrowid
    conn.commit()
    conn.close()

    notify_target = citizen_email or reporter_contact
    notif_preview = (
        f"Incident #{incident_id} Dispatched | Dept: {etype} | Severity: {severity} | "
        f"Unit: {best_unit} (ETA {eta_mins} mins). Safety Tips: {safety_tips}"
    )
    notif_sent, notif_status = send_citizen_notification(
        notify_target,
        f"Emergency SOS #{incident_id} Dispatched ({etype} - {severity})",
        notif_preview
    )

    return render_template(
        "index.html",
        departments=ALL_DEPARTMENTS,
        citizen_contact=reporter_contact,
        citizen_name=session.get("citizen_name", ""),
        success=True,
        incident_id=incident_id,
        etype=etype,
        ai_detected=ai_detected,
        severity=severity,
        confidence=confidence,
        unit=best_unit,
        backup_unit=backup_unit,
        dist=min_dist,
        eta=eta_mins,
        first_aid=safety_tips,
        ai_engine=ai_engine,
        ai_summary=ai_summary,
        notif_sent=notif_sent,
        notif_status=notif_status,
        notif_preview=notif_preview
    )

@app.route("/api/status/<int:inc_id>")
def api_incident_status(inc_id):
    conn = get_db()
    row = conn.execute(
        "SELECT COALESCE(status, 'Dispatched'), assigned_unit, COALESCE(backup_unit, '') FROM incidents WHERE id=?",
        (inc_id,)
    ).fetchone()
    conn.close()
    if not row:
        return jsonify({"error": "Incident not found"}), 404
    return jsonify({"id": inc_id, "status": row[0], "unit": row[1], "backup_unit": row[2]})

@app.route("/api/admin_incidents")
def api_admin_incidents():
    if not session.get("admin_logged_in"):
        return jsonify({"error": "Unauthorized"}), 401
    conn = get_db()
    rows = conn.execute("""
        SELECT id, severity FROM incidents
        WHERE COALESCE(status, 'Dispatched') != 'Resolved'
        ORDER BY id DESC
    """).fetchall()
    conn.close()
    active_ids = [r[0] for r in rows]
    critical_ids = [r[0] for r in rows if r[1] == "Critical"]
    return jsonify({"active_ids": active_ids, "critical_ids": critical_ids, "count": len(active_ids)})

# --- 5. ADMIN AUTHENTICATION & COMMAND CENTER ---
@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        if request.form["username"] == "admin" and request.form["password"] == "admin123":
            session["admin_logged_in"] = True
            return redirect(url_for("admin_dashboard"))
        error = "Invalid Admin Credentials!"
    return render_template("login.html", error=error)

@app.route("/admin")
def admin_dashboard():
    if not session.get("admin_logged_in"):
        return redirect(url_for("login"))

    conn = get_db()
    active_incidents = conn.execute("""
        SELECT id, description, type, severity, lat, lon, assigned_unit, distance_km,
               image_file, eta_mins, confidence, COALESCE(status, 'Dispatched'),
               COALESCE(backup_unit, ''), COALESCE(ai_engine, 'Local Naive Bayes'),
               COALESCE(ai_summary, ''), COALESCE(NULLIF(citizen_email, ''), COALESCE(reporter_contact, '')),
               COALESCE(report_count, 1)
        FROM incidents
        WHERE COALESCE(status, 'Dispatched') != 'Resolved'
        ORDER BY CASE severity
            WHEN 'Critical' THEN 1
            WHEN 'High' THEN 2
            ELSE 3 END, id DESC
    """).fetchall()

    resolved_incidents = conn.execute("""
        SELECT id, description, type, severity, lat, lon, assigned_unit, distance_km,
               image_file, eta_mins, confidence, COALESCE(status, 'Dispatched'),
               COALESCE(backup_unit, ''), COALESCE(ai_engine, 'Local Naive Bayes'),
               COALESCE(ai_summary, ''), COALESCE(NULLIF(citizen_email, ''), COALESCE(reporter_contact, '')),
               COALESCE(report_count, 1)
        FROM incidents
        WHERE status = 'Resolved'
        ORDER BY id DESC
    """).fetchall()

    resources = conn.execute("SELECT * FROM resources ORDER BY type, name").fetchall()

    # Analytics counts & historical heatmap points across all incidents
    all_rows = conn.execute("SELECT type, severity FROM incidents").fetchall()
    heatmap_points = conn.execute("SELECT lat, lon, severity FROM incidents").fetchall()
    conn.close()

    dept_counts = {d: 0 for d in ALL_DEPARTMENTS}
    sev_counts = {"Critical": 0, "High": 0, "Low": 0}
    for d_type, s_val in all_rows:
        if d_type in dept_counts:
            dept_counts[d_type] += 1
        if s_val in sev_counts:
            sev_counts[s_val] += 1

    return render_template(
        "admin.html",
        incidents=active_incidents,
        resolved_incidents=resolved_incidents,
        resources=resources,
        departments=ALL_DEPARTMENTS,
        dept_counts=dept_counts,
        sev_counts=sev_counts,
        heatmap_points=heatmap_points
    )

# --- 6. RESPONDER / DRIVER VIEW ---
@app.route("/unit/<path:unit_name>")
def responder_view(unit_name):
    conn = get_db()
    unit = conn.execute(
        "SELECT id, name, type, lat, lon, status FROM resources WHERE name=?",
        (unit_name,)
    ).fetchone()
    incident = conn.execute("""
        SELECT id, description, type, severity, lat, lon, distance_km, eta_mins,
               image_file, COALESCE(status, 'Dispatched'), COALESCE(report_count, 1)
        FROM incidents
        WHERE (assigned_unit=? OR backup_unit=?) AND COALESCE(status, 'Dispatched') != 'Resolved'
        ORDER BY id DESC LIMIT 1
    """, (unit_name, unit_name)).fetchone()
    conn.close()
    return render_template("unit.html", unit_name=unit_name, unit=unit, incident=incident)

# Advance Incident Status Lifecycle: Dispatched -> En Route -> On Scene -> Resolved
@app.route("/advance_status/<int:inc_id>")
def advance_status(inc_id):
    if not session.get("admin_logged_in"):
        return redirect(url_for("login"))

    next_map = {
        "Dispatched": "En Route",
        "En Route": "On Scene",
        "On Scene": "Resolved"
    }

    conn = get_db()
    c = conn.cursor()
    row = c.execute(
        "SELECT COALESCE(status, 'Dispatched'), assigned_unit, COALESCE(backup_unit, ''), type, severity, eta_mins, COALESCE(reporter_contact, '') FROM incidents WHERE id=?",
        (inc_id,)
    ).fetchone()
    if row:
        curr_status, primary_u, backup_u, dept, sev, eta_m, rep_contact = row
        new_status = next_map.get(curr_status, "Resolved")
        c.execute("UPDATE incidents SET status=? WHERE id=?", (new_status, inc_id))
        if new_status == "Resolved":
            if primary_u:
                c.execute("UPDATE resources SET status='Available' WHERE name=?", (primary_u,))
            if backup_u:
                c.execute("UPDATE resources SET status='Available' WHERE name=?", (backup_u,))
        conn.commit()
        conn.close()
        if rep_contact:
            tips = get_safety_tips(dept, sev)
            msg = f"Incident #{inc_id} Update: Status is now '{new_status}' | Dept: {dept} | Severity: {sev} | Unit: {primary_u} (ETA {eta_m} mins). {tips}"
            send_citizen_notification(rep_contact, f"Emergency SOS #{inc_id} Status: {new_status}", msg)
    else:
        conn.close()
    return redirect(url_for("admin_dashboard"))

@app.route("/resolve/<int:inc_id>")
def resolve_incident(inc_id):
    if not session.get("admin_logged_in"):
        return redirect(url_for("login"))
    conn = get_db()
    c = conn.cursor()
    row = c.execute(
        "SELECT assigned_unit, COALESCE(backup_unit, ''), type, severity, eta_mins, COALESCE(reporter_contact, '') FROM incidents WHERE id=?",
        (inc_id,)
    ).fetchone()
    if row:
        if row[0]:
            c.execute("UPDATE resources SET status='Available' WHERE name=?", (row[0],))
        if row[1]:
            c.execute("UPDATE resources SET status='Available' WHERE name=?", (row[1],))
    c.execute("UPDATE incidents SET status='Resolved' WHERE id=?", (inc_id,))
    conn.commit()
    conn.close()
    if row and row[5]:
        dept, sev, eta_m, rep_contact = row[2], row[3], row[4], row[5]
        msg = f"Incident #{inc_id} Update: Status is now 'Resolved' | Dept: {dept} | Severity: {sev} | Unit: {row[0]}. Thank you for using Emergency SOS."
        send_citizen_notification(rep_contact, f"Emergency SOS #{inc_id} Resolved", msg)
    return redirect(url_for("admin_dashboard"))

@app.route("/export_csv")
def export_csv():
    if not session.get("admin_logged_in"):
        return redirect(url_for("login"))
    conn = get_db()
    rows = conn.execute("""
        SELECT id, description, type, severity, confidence, assigned_unit, COALESCE(backup_unit, ''), distance_km, eta_mins, COALESCE(status, 'Dispatched'), COALESCE(ai_engine, 'Local Naive Bayes'), COALESCE(ai_summary, '')
        FROM incidents ORDER BY id DESC
    """).fetchall()
    conn.close()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Incident ID", "Description", "Department", "AI Severity", "AI Confidence (%)", "Primary Unit", "Backup Unit", "Distance (km)", "ETA (mins)", "Lifecycle Status", "AI Engine", "AI Triage Summary"])
    writer.writerows(rows)

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=emergency_full_report.csv"}
    )

@app.route("/add_unit", methods=["POST"])
def add_unit():
    if not session.get("admin_logged_in"):
        return redirect(url_for("login"))
    conn = get_db()
    conn.execute(
        "INSERT INTO resources (name, type, lat, lon, status) VALUES (?, ?, ?, ?, 'Available')",
        (request.form["name"], request.form["type"], float(request.form["lat"]), float(request.form["lon"]))
    )
    conn.commit()
    conn.close()
    return redirect(url_for("admin_dashboard"))

@app.route("/release/<int:res_id>")
def release_unit(res_id):
    if not session.get("admin_logged_in"):
        return redirect(url_for("login"))
    conn = get_db()
    conn.execute("UPDATE resources SET status='Available' WHERE id=?", (res_id,))
    conn.commit()
    conn.close()
    return redirect(url_for("admin_dashboard"))

@app.route("/logout")
def logout():
    session.pop("admin_logged_in", None)
    return redirect(url_for("index"))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)