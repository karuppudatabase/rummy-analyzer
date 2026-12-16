import os
from flask import Flask, request, jsonify, render_template_string
from google import genai
from PIL import Image

app = Flask(__name__)

# Initialize Gemini client (Set GEMINI_API_KEY in your environment variables)
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
  <title>Rummy Move Advisor</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body { background-color: #0d1117; color: #f0f6fc; padding: 12px; display: flex; flex-direction: column; height: 100vh; }
    .header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; border-bottom: 1px solid #30363d; padding-bottom: 8px; }
    .header h2 { font-size: 16px; color: #58a6ff; }
    .upload-btn {
      background: #238636; color: white; border: none; padding: 14px; border-radius: 8px;
      font-size: 16px; font-weight: bold; width: 100%; cursor: pointer; text-align: center;
      display: block; margin-bottom: 10px; box-shadow: 0 2px 6px rgba(0,0,0,0.4);
    }
    .upload-btn:active { background: #2ea043; }
    input[type="file"] { display: none; }
    #preview { max-height: 90px; width: auto; object-fit: contain; border-radius: 6px; margin: 0 auto 10px auto; display: none; border: 1px solid #30363d; }
    .card-box {
      background: #161b22; border: 1px solid #30363d; border-radius: 8px;
      padding: 12px; flex-grow: 1; overflow-y: auto; font-size: 15px; line-height: 1.5;
    }
    .loading { color: #d29922; font-weight: bold; text-align: center; margin-top: 20px; }
    .error { color: #f85149; font-weight: bold; }
    ul { padding-left: 18px; }
    li { margin-bottom: 8px; }
    strong { color: #79c0ff; }
  </style>
</head>
<body>
  <div class="header">
    <h2>♠️ Rummy AI Advisor</h2>
    <span style="font-size: 12px; color: #8b949e;">101 Pool / Points</span>
  </div>

  <label class="upload-btn" for="screenshotInput">📸 Select Lobby Screenshot</label>
  <input type="file" id="screenshotInput" accept="image/*" onchange="processScreenshot(event)">

  <img id="preview" alt="Lobby Preview">

  <div class="card-box" id="outputBox">
    <p style="color: #8b949e; text-align: center; margin-top: 20px;">
      Tap the button above and select your latest game screenshot for instant Pick & Drop advice.
    </p>
  </div>

  <script>
    async function processScreenshot(event) {
      const file = event.target.files[0];
      if (!file) return;

      // Show tiny thumbnail preview
      const preview = document.getElementById('preview');
      preview.src = URL.createObjectURL(file);
      preview.style.display = 'block';

      const outputBox = document.getElementById('outputBox');
      outputBox.innerHTML = '<div class="loading">⚡ Analyzing cards & calculating best drop...</div>';

      const formData = new FormData();
      formData.append('screenshot', file);

      try {
        const response = await fetch('/analyze', {
          method: 'POST',
          body: formData
        });
        const data = await response.json();

        if (data.error) {
          outputBox.innerHTML = `<div class="error">Error: ${data.error}</div>`;
        } else {
          // Format bold markdown to HTML cleanly
          let formatted = data.advice
            .replace(/\\*\\*(.*?)\\*\\*/g, '<strong>$1</strong>')
            .replace(/\\n/g, '<br>');
          outputBox.innerHTML = formatted;
        }
      } catch (err) {
        outputBox.innerHTML = `<div class="error">Network error: ${err.message}</div>`;
      }
      
      // Reset input so you can upload the next turn's screenshot easily
      event.target.value = '';
    }
  </script>
</body>
</html>
"""

RUMMY_PROMPT = """
You are an expert 13-card Indian Rummy (101 Pool & Points) strategist. Analyze this cropped Roz Rummy game table and give a fast, 3-second action guide:

1. **Table Info:**
   - **Wild Joker:** Check the card tucked under the left side of the closed deck (marked with a small joker hat/crown icon). State its rank and suit.
   - **Open Deck:** Read the face-up card above 'OPEN DECK'.

2. **Hand Summary:**
   - Read the player's card groups at the bottom, noting which are Pure Sequence, Impure Sequence, or Invalid, and state the current Score.

3. **Action Decision (Pick vs Draw):**
   - Explicitly state whether to **PICK OPEN CARD** or **DRAW FROM CLOSED DECK** (only pick the open card if it immediately forms a sequence/set or cuts high deadwood).

4. **Exact Card to Drop:**
   - Name the exact single highest-point ungrouped card to **DROP** (e.g., K♠, Q♦, A♣) to reduce points safely.

Keep the response strictly in 4 short bullet points. Use bold text for card names and actions.
"""

def crop_rummy_table(img: Image.Image) -> Image.Image:
    """Crops out top headers and empty side edges to reduce upload size and boost AI speed."""
    width, height = img.size
    left = int(width * 0.12)
    top = int(height * 0.18)
    right = int(width * 0.88)
    bottom = int(height * 0.96)
    return img.crop((left, top, right, bottom))

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route("/analyze", methods=["POST"])
def analyze():
    if "screenshot" not in request.files:
        return jsonify({"error": "No screenshot uploaded"}), 400

    file = request.files["screenshot"]
    if file.filename == "":
        return jsonify({"error": "Empty file"}), 400

    try:
        img = Image.open(file.stream).convert("RGB")
        cropped_img = crop_rummy_table(img)

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[cropped_img, RUMMY_PROMPT]
        )
        return jsonify({"advice": response.text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
