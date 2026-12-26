import base64
import json
import mimetypes
import os
from typing import Optional

try:
    from google import genai
except ImportError:
    genai = None

GEMINI_MODEL = "gemini-helium"

VALID_DEPARTMENTS = (
    "Medical", "Fire", "Police", "Utility", "Flood",
    "Hazmat", "Disaster", "Structural", "Traffic", "Wildlife"
)
VALID_SEVERITIES = ("Critical", "High", "Low")

TRIAGE_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "department": {
            "type": "string",
            "enum": list(VALID_DEPARTMENTS),
            "description": "Best matching emergency response department.",
        },
        "severity": {
            "type": "string",
            "enum": list(VALID_SEVERITIES),
            "description": "Urgency level: Critical, High, or Low.",
        },
        "confidence": {
            "type": "number",
            "description": "Confidence percentage from 0 to 100.",
        },
        "safety_tips": {
            "type": "string",
            "description": "3 concise, numbered pre-arrival safety/first-aid instructions tailored to this exact emergency.",
        },
        "visual_assessment": {
            "type": "string",
            "description": "One-sentence dispatcher triage summary combining text and any scene photo observations.",
        },
    },
    "required": ["department", "severity", "confidence", "safety_tips", "visual_assessment"],
}


def _strip_code_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def analyze_incident_with_gemini(
    description: str,
    selected_type: str = "Auto",
    image_path: Optional[str] = None,
) -> Optional[dict]:
    """Analyze an emergency description and optional scene photo using Gemini Helium.

    Returns a normalized triage dictionary on success, or None if the Gemini SDK
    is unavailable, GEMINI_API_KEY is not set, or the API call fails.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or genai is None:
        return None

    system_instruction = (
        "You are an emergency dispatch triage AI. Analyze the citizen's emergency "
        "description and any attached scene photo. Return ONLY a valid JSON object "
        "matching the requested schema.\n"
        f"- Valid departments: {', '.join(VALID_DEPARTMENTS)}.\n"
        "- Valid severities: Critical (life-threatening, trapped victims, major fire/hazmat/collapse), "
        "High (urgent injury, hazard, active outage/flooding), Low (minor, non-urgent).\n"
        "- Keep safety_tips concise (2-3 numbered steps) and tailored to the specific scene.\n"
        "- Keep visual_assessment to 1 clear sentence for the human dispatcher."
    )

    prompt_text = (
        f"Emergency description: {description}\n"
        f"Citizen selected department: {selected_type}\n"
        "Classify the emergency, assess severity, and provide tailored pre-arrival safety tips."
    )

    input_payload = [{"type": "text", "text": prompt_text}]
    has_image = False

    if image_path and os.path.isfile(image_path):
        mime_type, _ = mimetypes.guess_type(image_path)
        if not mime_type or not mime_type.startswith("image/"):
            mime_type = "image/jpeg"
        try:
            with open(image_path, "rb") as img_file:
                image_b64 = base64.b64encode(img_file.read()).decode("utf-8")
            input_payload.append({
                "type": "image",
                "data": image_b64,
                "mime_type": mime_type,
            })
            has_image = True
        except OSError:
            pass

    try:
        client = genai.Client(api_key=api_key, http_options={"timeout": 15_000})
        interaction = client.interactions.create(
            model=GEMINI_MODEL,
            system_instruction=system_instruction,
            input=input_payload,
            response_format=TRIAGE_JSON_SCHEMA,
            store=False,
        )
        raw_output = interaction.output_text
        if not raw_output:
            return None

        parsed = json.loads(_strip_code_fences(raw_output))

        dept = parsed.get("department")
        if selected_type != "Auto" and selected_type in VALID_DEPARTMENTS:
            dept = selected_type
        elif dept not in VALID_DEPARTMENTS:
            return None

        severity = parsed.get("severity")
        if severity not in VALID_SEVERITIES:
            severity = "High"

        try:
            confidence = round(max(0.0, min(100.0, float(parsed.get("confidence", 92.0)))), 1)
        except (TypeError, ValueError):
            confidence = 92.0

        safety_tips = str(parsed.get("safety_tips", "")).strip()
        if severity == "Critical" and safety_tips and not safety_tips.startswith("🚨"):
            safety_tips = "🚨 CRITICAL PRIORITY: " + safety_tips

        visual_assessment = str(parsed.get("visual_assessment", "")).strip()
        engine_label = "Gemini Helium (Multimodal)" if has_image else "Gemini Helium"

        return {
            "department": dept,
            "severity": severity,
            "confidence": confidence,
            "safety_tips": safety_tips,
            "visual_assessment": visual_assessment,
            "engine": engine_label,
        }
    except Exception:
        return None
