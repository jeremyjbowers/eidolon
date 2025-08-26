# Eidolon Backend (Flask)

Simple Flask API that accepts an uploaded image and asks OpenAI to extract a computer serial number.

## Setup

1. Create a `.env` file at the repo root (one `KEY=VALUE` per line):

```ini
# OpenAI (required)
OPENAI_API_KEY=sk-your-key-here
OPENAI_MODEL=gpt-5-mini

# Snipe-IT (optional but recommended)
# Base instance URL WITHOUT /api/v1, e.g. https://your-company.snipe-it.io
SNIPE_BASE_URL=
SNIPE_API_KEY=

# CORS (comma-separated origins)
ALLOWED_ORIGINS=http://localhost:5000,http://localhost:8000

# Flask runtime
PORT=5000
FLASK_DEBUG=1

# Debug logging (prints request/response info in server logs)
DEBUG_OPENAI_LOGS=0
DEBUG_SNIPE_LOGS=0
```

2. Create a virtual environment and install dependencies:

```bash
cd server
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

3. Run the server:

```bash
python app.py
# or
gunicorn -w 2 -b 0.0.0.0:5000 app:app
```

## API

POST `/api/extract-serial`

- Content-Type: `multipart/form-data`
- Field: `image` (the image file)

Example:

```bash
curl -X POST \
  -F "image=@/path/to/photo.jpg" \
  http://localhost:5000/api/extract-serial
```

Response:

```json
{
  "serial_number": "C02XXXXXXX",
  "confidence": 0.92,
  "context": "Found on the bottom label."
}
```


