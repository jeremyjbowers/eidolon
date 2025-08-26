import base64
import copy
import json
import os
from typing import Any, Dict, Optional
import urllib.parse

import requests

from dotenv import load_dotenv
from flask import Flask, jsonify, request, render_template
from flask_cors import CORS

try:
    # OpenAI SDK v1.x
    from openai import OpenAI  # type: ignore
except Exception:  # pragma: no cover - fallback import name
    OpenAI = None  # type: ignore


load_dotenv()


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024  # 15MB uploads

    # CORS for local static server(s); customize via ALLOWED_ORIGINS
    allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "*")
    allowed_origins = [o.strip() for o in allowed_origins_env.split(",") if o.strip()] or ["*"]
    CORS(app, resources={r"/api/*": {"origins": allowed_origins}})

    # Initialize OpenAI client
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        # App can still start; requests will fail with a clear error
        app.logger.warning("OPENAI_API_KEY not set; OpenAI calls will fail until configured.")
    client = OpenAI(api_key=openai_api_key) if OpenAI else None

    @app.get("/health")
    def health() -> Any:
        return jsonify({"status": "ok"})

    @app.get("/")
    def root() -> Any:
        return render_template("index.html", snipe_base_url=os.getenv("SNIPE_BASE_URL", ""))

    @app.get("/api/snipe/by-serial/<path:serial>")
    def snipe_by_serial(serial: str) -> Any:
        base_url = os.getenv("SNIPE_BASE_URL")
        api_key = os.getenv("SNIPE_API_KEY")
        if not base_url or not api_key:
            return jsonify({
                "error": "SNIPE_BASE_URL or SNIPE_API_KEY not configured",
            }), 500

        # Normalize base URL (remove trailing slash)
        base_url = base_url.rstrip("/")
        # Docs: https://snipe-it.readme.io/reference/hardware-by-serial
        url = f"{base_url}/api/v1/hardware/byserial/{urllib.parse.quote(serial, safe='')}"
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

        debug_logs = os.getenv("DEBUG_SNIPE_LOGS", "0") == "1" or app.debug
        if debug_logs:
            redacted_key = f"{api_key[:6]}..." if len(api_key) > 6 else "***"
            app.logger.info(
                "Snipe-IT request -> URL: %s | Headers: {Accept: application/json, Authorization: Bearer %s}",
                url,
                redacted_key,
            )

        try:
            resp = requests.get(url, headers=headers, timeout=15)
            content_type = resp.headers.get("Content-Type", "application/json")
            if debug_logs:
                body_preview = resp.text[:800] if isinstance(resp.text, str) else str(resp.content[:800])
                app.logger.info(
                    "Snipe-IT response <- %s | Content-Type: %s | Body (preview): %s",
                    resp.status_code,
                    content_type,
                    body_preview,
                )
            # Proxy status code through but always return JSON
            if resp.ok:
                data = resp.json()
                return jsonify({
                    "ok": True,
                    "data": data,
                })
            else:
                try:
                    data = resp.json()
                except Exception:
                    data = {"raw": resp.text}
                return jsonify({
                    "ok": False,
                    "status": resp.status_code,
                    "error": data,
                }), resp.status_code
        except requests.RequestException as exc:
            return jsonify({
                "ok": False,
                "error": "Snipe-IT request failed",
                "detail": str(exc),
            }), 502

    @app.post("/api/extract-serial")
    def extract_serial() -> Any:
        if "image" not in request.files:
            return jsonify({
                "error": "Missing file part 'image' in multipart/form-data.",
            }), 400

        uploaded_file = request.files["image"]
        if uploaded_file.filename == "":
            return jsonify({"error": "No selected file."}), 400

        mime_type = uploaded_file.mimetype or "application/octet-stream"
        if not mime_type.startswith("image/"):
            return jsonify({"error": f"Unsupported MIME type: {mime_type}"}), 400

        image_bytes = uploaded_file.read()
        if not image_bytes:
            return jsonify({"error": "Empty image upload."}), 400

        if client is None:
            return jsonify({"error": "OpenAI client unavailable. Check dependencies and API key."}), 500

        model = os.getenv("OPENAI_MODEL", "gpt-5-mini")
        debug_logs = os.getenv("DEBUG_OPENAI_LOGS", "0") == "1" or app.debug

        # Build data URL for vision input
        image_b64 = base64.b64encode(image_bytes).decode("ascii")
        data_url = f"data:{mime_type};base64,{image_b64}"

        system_instructions = (
            "You are an expert at reading computer serial numbers from photos of laptops, desktops,"
            " labels, stickers, packaging, and screens."
            " Return ONLY compact JSON: {\"serial_number\": string|null, \"confidence\": number, \"context\": string}"
            " where confidence is between 0.0 and 1.0. Do not use code fences or additional text."
        )

        user_task = (
            "Find the computer's serial number in the image."
            " If multiple candidates exist, choose the most likely serial number and note others in context."
            " If none is visible, set serial_number to null and explain briefly in context."
        )

        try:
            # Build messages and log (with image redacted) if debugging
            messages: Any = [
                {"role": "system", "content": system_instructions},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_task},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ]

            if debug_logs:
                redacted = copy.deepcopy(messages)
                try:
                    redacted[1]["content"][1]["image_url"]["url"] = f"[data-url-redacted mime={mime_type} len={len(image_b64)}]"
                except Exception:
                    pass
                app.logger.info("OpenAI request payload: %s", json.dumps({
                    "model": model,
                    "temperature": 0,
                    "messages": redacted,
                }, ensure_ascii=False))

            # Use Chat Completions multimodal for broad compatibility
            response = client.chat.completions.create(
                model=model,
                messages=messages,
            )

            raw_text = (response.choices[0].message.content or "").strip()
            if debug_logs:
                app.logger.info("OpenAI raw response text: %s", raw_text)
                try:
                    app.logger.debug("OpenAI full response: %s", json.dumps(response.model_dump(), ensure_ascii=False))
                except Exception:
                    pass

            parsed: Optional[Dict[str, Any]] = None
            try:
                parsed = json.loads(raw_text)
            except json.JSONDecodeError:
                # Attempt to salvage JSON if the model returned extra text
                start = raw_text.find("{")
                end = raw_text.rfind("}")
                if start != -1 and end != -1 and end > start:
                    try:
                        parsed = json.loads(raw_text[start : end + 1])
                    except Exception:
                        parsed = None

            if not parsed or not isinstance(parsed, dict):
                parsed = {
                    "serial_number": None,
                    "confidence": 0.0,
                    "context": "Model returned unexpected output.",
                    "raw": raw_text,
                }

            # Hardening: normalize keys and types
            serial_value = parsed.get("serial_number")
            if serial_value is not None and not isinstance(serial_value, str):
                serial_value = str(serial_value)

            confidence_value = parsed.get("confidence")
            try:
                confidence_value = float(confidence_value)
            except Exception:
                confidence_value = 0.0
            confidence_value = max(0.0, min(1.0, confidence_value))

            context_value = parsed.get("context")
            if context_value is not None and not isinstance(context_value, str):
                context_value = str(context_value)

            result: Dict[str, Any] = {
                "serial_number": serial_value,
                "confidence": confidence_value,
                "context": context_value,
            }

            return jsonify(result)

        except Exception as exc:  # Broad catch to translate to JSON error
            app.logger.exception("OpenAI request failed")
            error_body: Dict[str, Any] = {
                "error": "OpenAI request failed",
                "detail": str(exc),
            }
            if debug_logs:
                error_body["debug"] = {
                    "model": model,
                    "mime_type": mime_type,
                    "image_bytes": len(image_bytes),
                }
            return jsonify(error_body), 502

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=os.getenv("FLASK_DEBUG", "1") == "1")


