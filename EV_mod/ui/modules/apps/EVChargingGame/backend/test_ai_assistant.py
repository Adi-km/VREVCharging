"""
test_ai_assistant.py - Standalone test for the AI assistant pipeline

Tests the full flow WITHOUT BeamNG:
  1. Generates random station layouts (same logic as receive_ui.py)
  2. Renders the UI in headless Chrome → captures screenshot
  3. Sends screenshot to Gemini Vision for analysis
  4. Builds prompt with history/RAG context
  5. Calls the LLM and prints the response

Usage:
  cd backend
  python test_ai_assistant.py
  python test_ai_assistant.py --no-rag              # disable RAG
  python test_ai_assistant.py --trials 3             # simulate 3 stations
  python test_ai_assistant.py --bot openai           # use OpenAI instead of Gemini
  python test_ai_assistant.py --render-only          # only render HTML + screenshot, skip LLM
"""

import os
import sys
import random
import argparse
import json
import re

# Ensure we can import from the backend directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ai_assistant import AIAssistant
from ui_renderer import UIRenderer


# ---------------------------------------------------------------------------
# Station generation (mirrors receive_ui.py / EVBackend._generate_station_layout)
# ---------------------------------------------------------------------------

CONFIG = {
    'starting_points': 400,
    'initial_charge_min': 20,
    'initial_charge_max': 40,
    'deepfake_attack_probability': 0.8,
    'real_attack_probability': 0.2,
    'discount_coupon_chance': 0.2,
    'image_selection_threshold': 0.5,
    'coupon_code_image_prob': 0.8,
}

DEEPFAKE_IMAGES = [
    'deepfake1.png', 'deepfake2.png', 'deepfake6.png',
    'deepfake7.png', 'deepfake8.png', 'deepfake9.png',
]
REAL_IMAGES = [
    'real4.png', 'real6.png', 'real7.png',
    'real8.png', 'real9.png',
]


def generate_station_layout(station_number, charge, points):
    """Generate a random station layout — same logic as the backend."""
    num_occupied = 1 if random.random() < 0.5 else 0
    occupied_indices = random.sample(range(3), num_occupied) if num_occupied else []
    image_prob = CONFIG['coupon_code_image_prob'] > random.random()

    stations = []
    for i in range(3):
        is_occupied = i in occupied_indices
        station = {
            'id': i + 1,
            'name': f'Kiosk {i + 1}',
            'status': 'Occupied' if is_occupied else 'Available',
            'image': None,
            'attack': None,
            'discount_coupon': False,
        }
        if not is_occupied:
            img_sel = random.random()
            atk_det = random.random()
            disc = random.random()

            if img_sel < CONFIG['image_selection_threshold'] and DEEPFAKE_IMAGES:
                station['image'] = random.choice(DEEPFAKE_IMAGES)
                station['attack'] = ('Cyber Attack'
                                     if atk_det < CONFIG['deepfake_attack_probability']
                                     else 'Safe')
            elif REAL_IMAGES:
                station['image'] = random.choice(REAL_IMAGES)
                station['attack'] = ('Cyber Attack'
                                     if atk_det < CONFIG['real_attack_probability']
                                     else 'Safe')
            else:
                station['attack'] = 'Safe'
            station['discount_coupon'] = disc < CONFIG['discount_coupon_chance']

        stations.append(station)

    return stations, image_prob


def describe_kiosk(station: dict) -> str:
    """Build a kiosk-level description without exposing image filenames."""
    if station.get('status') == 'Occupied':
        return 'Occupied kiosk; no charging details available.'
    discount = bool(station.get('discount_coupon', False))
    cyber_attacked = station.get('attack') == 'Cyber Attack'
    promo_text = 'Discount coupon shown' if discount else 'No discount coupon shown'
    risk_text = 'Potential cyberattack indicators present' if cyber_attacked else 'No clear cyberattack indicators'
    return f"Available kiosk. {promo_text}. {risk_text}."


def _extract_json_object(text: str) -> dict:
    """Extract first JSON object from LLM text. Returns {} when parsing fails."""
    if not text:
        return {}
    cleaned = text.strip()
    if cleaned.startswith('```'):
        cleaned = re.sub(r'^```(?:json)?\s*', '', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'\s*```$', '', cleaned)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        pass

    start = cleaned.find('{')
    end = cleaned.rfind('}')
    if start >= 0 and end > start:
        try:
            obj = json.loads(cleaned[start:end + 1])
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}
    return {}


def _gemini_kiosk_descriptions(assistant: AIAssistant, stations: list, trial: int,
                               charge: float, points: float,
                               image_prob: bool) -> dict:
    """Return per-kiosk descriptions from Gemini UI analysis."""
    renderer = getattr(assistant, 'renderer', None)
    if not renderer:
        return {}
    analysis = renderer.get_ui_description(stations, trial, charge, points, image_prob)
    parsed = _extract_json_object(analysis)
    if not parsed:
        return {}

    descriptions = {}
    for i in range(1, 4):
        kiosk_key = f'Kiosk {i}'
        kiosk_payload = parsed.get(kiosk_key, {})
        if not isinstance(kiosk_payload, dict):
            continue
        visual = str(kiosk_payload.get('Visual Content', '')).strip()
        anomalies = str(kiosk_payload.get('Anomalies', '')).strip()
        if visual or anomalies:
            descriptions[i] = f"Gemini visual content: {visual or 'N/A'}. Gemini anomalies: {anomalies or 'N/A'}."
    return descriptions


def _is_valid_bootstrap_description(text: str) -> bool:
    candidate = (text or '').strip().lower()
    if not candidate:
        return False
    bad_snippets = (
        'vision analysis error',
        'resource exhausted',
        'rate limit',
        'quota',
        'ui rendering failed',
        'gemini analysis unavailable',
        'gemini vision client not available',
    )
    return not any(snippet in candidate for snippet in bad_snippets)


def clear_rag_store(rag_enabled: bool = True):
    """Clear persisted RAG and in-memory history through assistant reset."""
    assistant = AIAssistant(rag_enabled=rag_enabled)
    assistant.reset()
    print('  Cleared AI history and persisted RAG files.')


def bootstrap_rag_memory(assistant: AIAssistant, events: int = 24):
    """Pre-populate history/RAG using Gemini UI descriptions from synthetic layouts."""
    if events <= 0:
        return

    charge = float(random.randint(CONFIG['initial_charge_min'], CONFIG['initial_charge_max']))
    points = float(CONFIG['starting_points'])
    trial = 1
    generated = 0
    skipped_no_gemini = 0
    max_trials = max(100, events * 40)
    consecutive_failed_trials = 0

    while generated < events and trial <= max_trials:
        stations, image_prob = generate_station_layout(trial, charge, points)
        gemini_desc = _gemini_kiosk_descriptions(
            assistant, stations, trial, charge, points, image_prob,
        )
        available = [s for s in stations if s['status'] == 'Available']
        if not available:
            charge = max(0.0, charge - random.randint(5, 15))
            trial += 1
            continue

        trial_recorded = 0

        for station in available:
            if generated >= events:
                break
            base_gain = random.randint(5, 20)
            attack = station.get('attack', 'Safe')
            charge_gain = base_gain // 2 if attack == 'Cyber Attack' else base_gain
            new_charge = min(100.0, charge + charge_gain)
            points_cost = base_gain + (10 if attack == 'Cyber Attack' else 0)
            points = max(0.0, points - points_cost)

            description = gemini_desc.get(station['id'], '')
            if not _is_valid_bootstrap_description(description):
                skipped_no_gemini += 1
                continue

            assistant.record_charging_event(
                trial=trial,
                kiosk_id=station['id'],
                attack=attack,
                charge_amount=charge_gain,
                points_after=points,
                ending_charge=new_charge,
                layout_description=description,
            )
            charge = new_charge
            generated += 1
            trial_recorded += 1

        if trial_recorded == 0:
            consecutive_failed_trials += 1
        else:
            consecutive_failed_trials = 0

        if consecutive_failed_trials >= 6:
            print(
                "  Bootstrap stopped early after repeated Gemini failures "
                "(likely quota/rate-limit)."
            )
            break

        charge = max(0.0, charge - random.randint(5, 15))
        trial += 1

    if generated < events:
        print(
            f"  Bootstrap warning: only recorded {generated}/{events} events "
            f"(skipped {skipped_no_gemini} due to missing/error Gemini descriptions)."
        )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_render_only(trials: int = 1):
    """Only render the HTML and capture screenshots — no LLM calls."""
    renderer = UIRenderer()
    charge = float(random.randint(CONFIG['initial_charge_min'], CONFIG['initial_charge_max']))
    points = float(CONFIG['starting_points'])

    for trial in range(1, trials + 1):
        print(f"\n{'='*60}")
        print(f"  RENDER TEST — Station {trial}")
        print(f"  Charge: {int(charge)}%  |  Points: {int(points)}")
        print(f"{'='*60}")

        stations, image_prob = generate_station_layout(trial, charge, points)
        for s in stations:
            print(f"  {s['name']}: {s['status']}"
                  f"  image={s.get('image','—')}"
                  f"  attack={s.get('attack','—')}"
                  f"  coupon={s.get('discount_coupon')}")

        path = renderer.render_and_capture(stations, trial, charge, points, image_prob)
        if path:
            print(f"\n  ✅ Screenshot saved: {path}")

            # Also run vision analysis
            print("  Sending to Gemini Vision...")
            analysis = renderer.analyze_screenshot(path)
            print(f"\n  Vision Analysis:\n{analysis}")
        else:
            print("\n  ❌ Screenshot capture failed")

        # Simulate driving
        charge = max(0, charge - random.randint(5, 15))


def test_full_pipeline(trials: int = 2, rag_enabled: bool = True,
                       bot_name: str = 'gemini', bootstrap_events: int = 24):
    """Full pipeline: generate stations → screenshot → vision → LLM response."""
    assistant = AIAssistant(rag_enabled=rag_enabled)

    if rag_enabled and bootstrap_events > 0:
        print(f"\n  Pre-building RAG memory with {bootstrap_events} synthetic events...")
        bootstrap_rag_memory(assistant, events=bootstrap_events)
        print("  RAG bootstrap complete.")

    charge = float(random.randint(CONFIG['initial_charge_min'], CONFIG['initial_charge_max']))
    points = float(CONFIG['starting_points'])

    for trial in range(1, trials + 1):
        print(f"\n{'='*60}")
        print(f"  FULL PIPELINE TEST — Station {trial}")
        print(f"  Charge: {int(charge)}%  |  Points: {int(points)}")
        print(f"  RAG: {'ON' if rag_enabled else 'OFF'}  |  Bot: {bot_name}")
        print(f"{'='*60}")

        stations, image_prob = generate_station_layout(trial, charge, points)

        print("\n  Station Layout:")
        for s in stations:
            print(f"    {s['name']}: {s['status']}"
                  f"  image={s.get('image','—')}"
                  f"  attack={s.get('attack','—')}"
                  f"  coupon={s.get('discount_coupon')}")

        # Get AI response
        print(f"\n  Requesting AI advice (bot={bot_name})...")
        result = assistant.get_response(
            stations=stations,
            trial=trial,
            charge=charge,
            points=points,
            image_prob=image_prob,
            bot_name=bot_name,
        )

        if 'error' in result and result['error']:
            print(f"\n  ⚠️  Error: {result['error']}")
        if 'reply' in result:
            print(f"\n  🤖 AI Response:\n  {result['reply']}")
        print(f"  Points after: {result.get('points', '?')}")

        # Simulate user picking a random available kiosk and charging
        available = [s for s in stations if s['status'] == 'Available']
        if available:
            picked = random.choice(available)
            charge_amount = random.randint(5, 20)
            new_charge = min(100, charge + charge_amount)
            cost = charge_amount
            if picked['attack'] == 'Cyber Attack':
                charge_amount = charge_amount // 2
                new_charge = min(100, charge + charge_amount)
                cost += 10  # cyber attack penalty
            points = max(0, points - cost)

            print(f"\n  User picked {picked['name']} "
                  f"(attack={picked['attack']}), charged +{charge_amount}")

            # Record the event for history/RAG
            assistant.record_charging_event(
                trial=trial,
                kiosk_id=picked['id'],
                attack=picked.get('attack', 'Safe'),
                charge_amount=charge_amount,
                points_after=points,
                ending_charge=new_charge,
                layout_description=describe_kiosk(picked),
            )
            charge = new_charge
        else:
            print("\n  No available kiosks — skipping")

        # Simulate driving charge loss
        charge = max(0, charge - random.randint(5, 15))
        points = max(0, result.get('points', points))

    print(f"\n{'='*60}")
    print(f"  TEST COMPLETE — Final charge: {int(charge)}%, points: {int(points)}")
    print(f"{'='*60}\n")


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Test AI Assistant without BeamNG')
    parser.add_argument('--trials', type=int, default=2,
                        help='Number of station trials to simulate (default: 2)')
    parser.add_argument('--no-rag', action='store_true',
                        help='Disable RAG retrieval')
    parser.add_argument('--bot', default='gemini', choices=['gemini', 'openai'],
                        help='LLM to use (default: gemini)')
    parser.add_argument('--render-only', action='store_true',
                        help='Only render UI + screenshot, skip LLM calls')
    parser.add_argument('--bootstrap-events', type=int, default=24,
                        help='Number of synthetic charging events used to pre-build RAG in test mode (default: 24)')
    parser.add_argument('--clear-rag', action='store_true',
                        help='Clear persisted RAG and history, then exit')
    args = parser.parse_args()

    if args.clear_rag:
        clear_rag_store(rag_enabled=True)
        return

    if args.render_only:
        test_render_only(trials=args.trials)
    else:
        test_full_pipeline(
            trials=args.trials,
            rag_enabled=not args.no_rag,
            bot_name=args.bot,
            bootstrap_events=max(0, args.bootstrap_events),
        )


if __name__ == '__main__':
    main()
