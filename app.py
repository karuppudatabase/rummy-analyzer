import os
from flask import Flask, request, jsonify, render_template
from google import genai
from PIL import Image

app = Flask(__name__)

# Initialize Gemini client (Reads GEMINI_API_KEY from Render Environment Variables)
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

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
    return render_template("index.html")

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
            model="gemini-3.5-flash-lite",
            contents=[cropped_img, RUMMY_PROMPT]
        )
        return jsonify({"advice": response.text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
