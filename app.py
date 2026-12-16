from flask import Flask, render_template, request, jsonify
from itertools import combinations
import os
import json
from PIL import Image
from google import genai
from google.genai import types


app = Flask(__name__)

SUITS = ['S', 'H', 'D', 'C']  # Spades, Hearts, Diamonds, Clubs
RANKS = ['A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K']
RANK_VAL = {r: i + 1 for i, r in enumerate(RANKS)}
POINTS = {
    'A': 10, 'K': 10, 'Q': 10, 'J': 10, '10': 10,
    '9': 9, '8': 8, '7': 7, '6': 6, '5': 5, '4': 4, '3': 3, '2': 2, 'PJ': 0
}


def card_points(card, wild_rank):
    if card == 'PJ':
        return 0
    rank = card[:-1]
    if rank == wild_rank:
        return 0
    return POINTS[rank]


def is_joker(card, wild_rank):
    return card == 'PJ' or card[:-1] == wild_rank


def is_pure_sequence(cards):
    if len(cards) < 3 or any(c == 'PJ' for c in cards):
        return False
    suits = {c[-1] for c in cards}
    if len(suits) != 1:
        return False
    vals = sorted(RANK_VAL[c[:-1]] for c in cards)
    if len(set(vals)) != len(vals):
        return False
    if vals == list(range(vals[0], vals[0] + len(vals))):
        return True
    if 1 in vals:
        ace_high = sorted([14 if v == 1 else v for v in vals])
        if ace_high == list(range(ace_high[0], ace_high[0] + len(ace_high))):
            return True
    return False


def is_impure_sequence(cards, wild_rank):
    if len(cards) < 3:
        return False
    jokers = [c for c in cards if is_joker(c, wild_rank)]
    non_jokers = [c for c in cards if not is_joker(c, wild_rank)]
    if len(non_jokers) == 0:
        return True
    suits = {c[-1] for c in non_jokers}
    if len(suits) != 1:
        return False
    vals = sorted(RANK_VAL[c[:-1]] for c in non_jokers)
    if len(set(vals)) != len(vals):
        return False

    for use_ace_high in (False, True):
        v_list = sorted([14 if (use_ace_high and v == 1) else v for v in vals])
        span = v_list[-1] - v_list[0] + 1
        gaps = span - len(v_list)
        if gaps <= len(jokers) and span <= 13:
            return True
    return False


def is_set(cards, wild_rank):
    if len(cards) not in (3, 4):
        return False
    non_jokers = [c for c in cards if not is_joker(c, wild_rank)]
    if len(non_jokers) == 0:
        return True
    ranks = {c[:-1] for c in non_jokers}
    suits = [c[-1] for c in non_jokers]
    return len(ranks) == 1 and len(suits) == len(set(suits))


def find_best_grouping(hand, wild_rank):
    remaining = list(hand)
    pure_seqs, impure_seqs, sets = [], [], []

    # 1. Pure Sequences (4-card then 3-card)
    for size in (4, 3):
        found = True
        while found and len(remaining) >= size:
            found = False
            for combo in combinations(remaining, size):
                if is_pure_sequence(combo):
                    pure_seqs.append(list(combo))
                    for c in combo:
                        remaining.remove(c)
                    found = True
                    break

    # 2. Impure Sequences (4-card then 3-card)
    for size in (4, 3):
        found = True
        while found and len(remaining) >= size:
            found = False
            for combo in combinations(remaining, size):
                if is_impure_sequence(combo, wild_rank):
                    impure_seqs.append(list(combo))
                    for c in combo:
                        remaining.remove(c)
                    found = True
                    break

    # 3. Sets (4-card then 3-card)
    for size in (4, 3):
        found = True
        while found and len(remaining) >= size:
            found = False
            for combo in combinations(remaining, size):
                if is_set(combo, wild_rank):
                    sets.append(list(combo))
                    for c in combo:
                        remaining.remove(c)
                    found = True
                    break

    has_pure = len(pure_seqs) >= 1
    total_seqs = len(pure_seqs) + len(impure_seqs)

    if not has_pure:
        deadwood = list(hand)
    elif total_seqs < 2:
        deadwood = [c for grp in (impure_seqs + sets) for c in grp] + remaining
    else:
        deadwood = remaining

    points = min(80, sum(card_points(c, wild_rank) for c in deadwood))
    return pure_seqs, impure_seqs, sets, remaining, points, has_pure, total_seqs >= 2


def predict_next_cards(ungrouped, hand, seen_cards, wild_rank):
    non_jokers = [c for c in ungrouped if not is_joker(c, wild_rank)]
    needed_reasons = {}

    for c1, c2 in combinations(non_jokers, 2):
        r1, s1 = c1[:-1], c1[-1]
        r2, s2 = c2[:-1], c2[-1]
        v1, v2 = RANK_VAL[r1], RANK_VAL[r2]

        if s1 == s2:
            low, high = min(v1, v2), max(v1, v2)
            diff = high - low
            if diff == 1:
                if low > 1:
                    target = f"{RANKS[low - 2]}{s1}"
                    needed_reasons[target] = f"Completes {c1}-{c2} pure sequence"
                if high < 13:
                    target = f"{RANKS[high]}{s1}"
                    needed_reasons[target] = f"Completes {c1}-{c2} pure sequence"
                elif high == 13:
                    target = f"A{s1}"
                    needed_reasons[target] = f"Completes {c1}-{c2}-A pure sequence"
            elif diff == 2:
                target = f"{RANKS[low]}{s1}"
                needed_reasons[target] = f"Fills gap in {c1}-{c2} pure sequence"
            elif low == 1 and high in (12, 13):
                missing_v = 13 if high == 12 else 12
                target = f"{RANKS[missing_v - 1]}{s1}"
                needed_reasons[target] = "Completes A-Q-K pure sequence"

        if r1 == r2 and s1 != s2:
            for s in SUITS:
                if s not in (s1, s2):
                    target = f"{r1}{s}"
                    needed_reasons[target] = f"Completes {r1} set ({c1}, {c2})"

    total_cards = 106
    used_cards = hand + seen_cards
    unseen_total = max(1, total_cards - len(used_cards))

    predictions = []
    for card, reason in needed_reasons.items():
        copies_used = used_cards.count(card)
        copies_left = max(0, 2 - copies_used)
        prob = round((copies_left / unseen_total) * 100, 1)
        predictions.append({
            "card": card,
            "reason": reason,
            "copies_left": copies_left,
            "probability": prob
        })

    joker_cards = ['PJ'] + [f"{wild_rank}{s}" for s in SUITS]
    jokers_used = sum(used_cards.count(jc) for jc in joker_cards)
    jokers_left = max(0, 10 - jokers_used)
    predictions.append({
        "card": f"Any Joker ({wild_rank}/PJ)",
        "reason": "Connects any 2-card partial meld",
        "copies_left": jokers_left,
        "probability": round((jokers_left / unseen_total) * 100, 1)
    })

    predictions.sort(key=lambda x: x["probability"], reverse=True)
    return predictions[:6]


def suggest_discard(ungrouped, seen_cards, wild_rank):
    candidates = [c for c in ungrouped if not is_joker(c, wild_rank)]
    if not candidates:
        return None

    scored = []
    for c in candidates:
        r, s = c[:-1], c[-1]
        v = RANK_VAL[r]
        pts = POINTS[r]

        synergy = 0
        for other in candidates:
            if other == c:
                continue
            orank, osuit = other[:-1], other[-1]
            ov = RANK_VAL[orank]
            if osuit == s and abs(v - ov) <= 2:
                synergy += 15
            if orank == r and osuit != s:
                synergy += 12

        middle_bonus = 5 if 5 <= v <= 8 else 0
        seen_adjacent = sum(
            1 for sc in seen_cards
            if sc != 'PJ' and sc[-1] == s and abs(RANK_VAL[sc[:-1]] - v) == 1
        )

        discard_score = pts + (seen_adjacent * 4) - synergy - middle_bonus
        scored.append((discard_score, c, pts, synergy))

    scored.sort(reverse=True)
    best = scored[0]
    reason = f"High penalty ({best[2]} pts)" if best[2] >= 10 else f"Isolated card ({best[2]} pts)"
    if best[3] == 0:
        reason += ", no sequence/set links"
    return {"card": best[1], "reason": reason}


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/analyze', methods=['POST'])
def analyze():
    data = request.get_json(silent=True) or {}
    hand = data.get('hand', [])
    seen = data.get('seen', [])
    wild_rank = data.get('wild_rank', 'A')

    pure_seqs, impure_seqs, sets, ungrouped, points, has_pure, has_two_seqs = find_best_grouping(hand, wild_rank)
    predictions = predict_next_cards(ungrouped, hand, seen, wild_rank)
    best_discard = suggest_discard(ungrouped, seen, wild_rank)

    return jsonify({
        "pure_sequences": pure_seqs,
        "impure_sequences": impure_seqs,
        "sets": sets,
        "ungrouped": ungrouped,
        "points": points,
        "has_pure": has_pure,
        "has_two_seqs": has_two_seqs,
        "predictions": predictions,
        "best_discard": best_discard
    })

@app.route('/api/scan-screenshot', methods=['POST'])
def scan_screenshot():
    if 'image' not in request.files:
        return jsonify({"error": "No screenshot uploaded"}), 400

    file = request.files['image']
    img = Image.open(file.stream)

    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    prompt = """
    Extract the playing cards from this Indian Rummy mobile game screenshot.
    Use card codes: Rank + Suit (S=Spades, H=Hearts, D=Diamonds, C=Clubs), e.g., 8S, 10H, KD, AC, or PJ for Printed Joker.
    1. wild_rank: Rank of the sideways joker card tucked under the closed deck (e.g., "2", "K", "A").
    2. hand: List of the 13 or 14 cards in the player's bottom hand row from left to right.
    3. open_deck: The face-up card on the OPEN DECK pile (or null if empty).
    Return ONLY valid JSON:
    {"wild_rank": "2", "hand": ["8S", "9S", ...], "open_deck": "4D"}
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[img, prompt],
        config=types.GenerateContentConfig(response_mime_type="application/json")
    )

    parsed = json.loads(response.text)
    hand = parsed.get("hand", [])
    wild_rank = parsed.get("wild_rank", "A")
    open_deck = parsed.get("open_deck")
    seen = [open_deck] if open_deck else []

    pure_seqs, impure_seqs, sets, ungrouped, points, has_pure, has_two_seqs = find_best_grouping(hand, wild_rank)
    predictions = predict_next_cards(ungrouped, hand, seen, wild_rank)
    best_discard = suggest_discard(ungrouped, seen, wild_rank)

    return jsonify({
        "detected_hand": hand,
        "detected_wild": wild_rank,
        "detected_open": open_deck,
        "pure_sequences": pure_seqs,
        "impure_sequences": impure_seqs,
        "sets": sets,
        "ungrouped": ungrouped,
        "points": points,
        "has_pure": has_pure,
        "has_two_seqs": has_two_seqs,
        "predictions": predictions,
        "best_discard": best_discard
    })



if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
    
