import os
import json
import time
from flask import Flask, request, jsonify, render_template
from google import genai
from PIL import Image

app = Flask(__name__)
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

# Try fastest primary model first, automatically fall back if 503 high demand occurs
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3-flash-preview"
]

SEEN_CARDS = set()

VISION_JSON_PROMPT = """
Read this 13-card Indian Rummy screenshot and return ONLY valid JSON (no markdown, no backticks) in this exact format:
{
  "wild_joker": "2S",
  "open_card": "4D",
  "hand": ["8S", "9S", "10S", "2H", "6H", "7H", "8H", "9H", "8C", "KC", "AC", "9D", "QD"],
  "pure_sequences": [["8S", "9S", "10S"]],
  "impure_sequences": [["2H", "6H", "7H", "8H", "9H"]],
  "ungrouped_cards": ["8C", "KC", "AC", "9D", "QD"],
  "current_points": 47
}
Use standard short codes: Rank (A,2,3,4,5,6,7,8,9,10,J,Q,K) + Suit (S=Spades, H=Hearts, D=Diamonds, C=Clubs).
Check the card tucked under the left side of the closed deck for wild_joker.
"""

RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
SUITS = ["S", "H", "D", "C"]
FULL_DECK = {f"{r}{s}" for r in RANKS for s in SUITS}

def parse_card(card: str):
    return card[:-1], card[-1]

def calculate_closed_deck_odds(data: dict) -> dict:
    wild_rank = parse_card(data["wild_joker"])[0] if data.get("wild_joker") else None
    hand = set(data.get("hand", []))
    open_card = data.get("open_card", "")
    ungrouped = data.get("ungrouped_cards", [])

    SEEN_CARDS.update(hand)
    if data.get("wild_joker"):
        SEEN_CARDS.add(data["wild_joker"])
    if open_card:
        SEEN_CARDS.add(open_card)

    unseen_cards = FULL_DECK - SEEN_CARDS
    useful_outs = set()

    if wild_rank:
        for s in SUITS:
            joker_card = f"{wild_rank}{s}"
            if joker_card in unseen_cards:
                useful_outs.add(joker_card)

    for c in ungrouped:
        r, s = parse_card(c)
        if r not in RANKS:
            continue
        r_idx = RANKS.index(r)

        for offset in [-2, -1, 1, 2]:
            if 0 <= r_idx + offset < len(RANKS):
                target = f"{RANKS[r_idx + offset]}{s}"
                if target in unseen_cards:
                    useful_outs.add(target)

        for other_s in SUITS:
            if other_s != s:
                target = f"{r}{other_s}"
                if target in unseen_cards:
                    useful_outs.add(target)

    pick_open = open_card in useful_outs or (wild_rank and open_card.startswith(wild_rank))

    total_unseen = max(len(unseen_cards), 1)
    hit_chance = round((len(useful_outs) / total_unseen) * 100, 1)

    point_map = {"A": 10, "K": 10, "Q": 10, "J": 10, "10": 10}
    non_joker_ungrouped = [c for c in ungrouped if not (wild_rank and c.startswith(wild_rank))]
    drop_candidates = sorted(
        non_joker_ungrouped,
        key=lambda c: point_map.get(parse_card(c)[0], int(parse_card(c)[0]) if parse_card(c)[0].isdigit() else 0),
        reverse=True
    )
    best_drop = drop_candidates[0] if drop_candidates else (ungrouped[0] if ungrouped else "None")

    return {
        "pick_open": pick_open,
        "hit_chance": hit_chance,
        "useful_outs_count": len(useful_outs),
        "sample_outs": sorted(list(useful_outs))[:8],
        "unseen_count": total_unseen,
        "best_drop": best_drop
    }

def crop_rummy_table(img: Image.Image) -> Image.Image:
    width, height = img.size
    return img.crop((int(width * 0.12), int(height * 0.18), int(width * 0.88), int(height * 0.96)))

def generate_with_fallback(cropped_img: Image.Image):
    last_error = None
    for model_name in FALLBACK_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=[cropped_img, VISION_JSON_PROMPT]
            )
            return response.text, model_name
        except Exception as e:
            last_error = e
            err_str = str(e)
            # If temporary 503 overload or 429 rate limit, immediately try next model
            if "503" in err_str or "UNAVAILABLE" in err_str or "429" in err_str or "404" in err_str:
                time.sleep(0.3)
                continue
            raise e
    raise last_error

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/reset", methods=["POST"])
def reset_deck():
    SEEN_CARDS.clear()
    return jsonify({"status": "Deck memory cleared for new round!"})

@app.route("/analyze", methods=["POST"])
def analyze():
    if "screenshot" not in request.files:
        return jsonify({"error": "No screenshot uploaded"}), 400

    file = request.files["screenshot"]
    try:
        img = Image.open(file.stream).convert("RGB")
        cropped_img = crop_rummy_table(img)

        raw_response, used_model = generate_with_fallback(cropped_img)
        raw_text = raw_response.strip().removeprefix("```json").removesuffix("```").strip()
        board_data = json.loads(raw_text)
        logic = calculate_closed_deck_odds(board_data)

        action_text = f"PICK {board_data['open_card']} (Open Deck)" if logic["pick_open"] else f"DRAW FROM CLOSED DECK (Skip {board_data['open_card']})"

        advice_html = f"""
        <ul>
          <li><strong>Wild Joker:</strong> {board_data.get('wild_joker')} | <strong>Open Card:</strong> {board_data.get('open_card')}</li>
          <li><strong>Best Action:</strong> {action_text}</li>
          <li><strong>Closed Deck Prediction:</strong> <strong>{logic['hit_chance']}% chance</strong> ({logic['useful_outs_count']} useful cards left in {logic['unseen_count']} unseen).<br>
              <span style="color:#8b949e; font-size:13px;">Target cards needed: {', '.join(logic['sample_outs'])}</span></li>
          <li><strong>Best Card to Drop:</strong> <strong>{logic['best_drop']}</strong> (Current Score: {board_data.get('current_points')} pts)</li>
        </ul>
        <div style="font-size:11px; color:#484f58; text-align:right; margin-top:6px;">Model: {used_model}</div>
        """
        return jsonify({"advice": advice_html})
    except Exception as e:
        return jsonify({"error": f"Analysis failed: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
