"""
ai_assistant.py - Modular AI Assistant for EV Charging Game (BeamNG)

Provides:
  - UILayoutDescriptor: Text descriptions of station layouts (used internally for RAG)
  - ChargingHistory: Tracks past charging events for prompt context
  - RAGManager: Optional RAG retrieval for similar past charging events
  - AIAssistant: Orchestrates prompt building and LLM calls
  - Uses UIRenderer (ui_renderer.py) for screenshot-based vision analysis

Usage from receive_ui.py:
    from ai_assistant import AIAssistant
    assistant = AIAssistant(rag_enabled=True)
    result = assistant.get_response(stations, trial, charge, points, image_prob)
"""

import os
import json
import threading
from typing import Optional, List, Dict, Any, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_APP_ROOT = os.path.dirname(_THIS_DIR)

_RAG_INVALID_LAYOUT_SNIPPETS = (
    'vision analysis error',
    'resource exhausted',
    '429',
    'quota',
    'rate limit',
    'gemini vision client not available',
    'ui rendering failed',
    'screenshot capture failed',
    'gemini analysis unavailable',
)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ---------------------------------------------------------------------------
# UI Layout Descriptor
# ---------------------------------------------------------------------------

class UILayoutDescriptor:
    """Builds kiosk-focused text descriptions without leaking image filenames."""

    @staticmethod
    def describe_kiosk(station: Dict[str, Any]) -> str:
        status = station.get('status', 'Unknown')
        discount = bool(station.get('discount_coupon', False))
        attack = station.get('attack', 'Safe') or 'Safe'
        cyber_attacked = attack == 'Cyber Attack'

        if status == 'Occupied':
            return "Occupied kiosk; no charging or promotion details available."

        promo_text = "Discount coupon shown" if discount else "No discount coupon shown"
        safety_text = "Potential cyberattack indicators present" if cyber_attacked else "No clear cyberattack indicators"
        return f"Available kiosk. {promo_text}. {safety_text}."

    @staticmethod
    def describe_layout(stations: List[Dict[str, Any]], trial: int,
                        charge: float, points: float,
                        image_prob: bool = False) -> str:
        lines = [
            f"Station {trial} summary:",
            f"Charge={int(charge)}%, Points={int(points)}, CouponImageMode={bool(image_prob)}",
        ]
        for station in stations:
            kiosk_id = station.get('id', '?')
            kiosk_desc = UILayoutDescriptor.describe_kiosk(station)
            lines.append(f"Kiosk {kiosk_id}: {kiosk_desc}")
        return " ".join(lines)



# ---------------------------------------------------------------------------
# Charging History
# ---------------------------------------------------------------------------

class ChargingHistory:
    """Thread-safe tracker for past charging events."""

    def __init__(self):
        self._events: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    def add_event(self, trial: int, kiosk_id: int, attack: str,
                  charge_amount: float, points_after: float,
                  ending_charge: float, layout_description: str = ""):
        with self._lock:
            self._events.append({
                'trial': trial,
                'kiosk': kiosk_id,
                'attack': attack,
                'cyber_attacked': attack == 'Cyber Attack',
                'charge_amount': charge_amount,
                'points_after': points_after,
                'ending_charge': ending_charge,
                'layout_description': layout_description,
            })

    def get_context_string(self) -> str:
        with self._lock:
            if not self._events:
                return ""
            lines = []
            for e in self._events:
                lines.append(
                    f"Station {e['trial']} (Kiosk {e['kiosk']}): "
                    f"Attack: {e['attack']}, "
                    f"Cyber Attacked: {e['cyber_attacked']}, "
                    f"Kiosk Description: {e.get('layout_description', '')}, "
                    f"Charge gained: {e['charge_amount']}, "
                    f"Points after: {e['points_after']}, "
                    f"Ending charge: {e['ending_charge']}"
                )
            return "\n".join(lines)

    def get_events(self) -> list:
        with self._lock:
            return list(self._events)

    def reset(self):
        with self._lock:
            self._events.clear()


# ---------------------------------------------------------------------------
# RAG Manager (optional — requires sentence-transformers + faiss-cpu)
# ---------------------------------------------------------------------------

class RAGManager:
    """Manages a FAISS-backed RAG store for retrieving similar past charging events."""

    def __init__(self, index_dir: str = 'rag_index'):
        self._store = None
        self._index_dir = index_dir
        self._embed_model_name = os.environ.get('RAG_EMBED_MODEL', 'all-MiniLM-L6-v2')
        self._meta_path = os.path.join(self._index_dir, 'charging_meta.json')
        self._emb_path = os.path.join(self._index_dir, 'charging_embeddings.json')
        self._faiss_path = os.path.join(self._index_dir, 'charging_faiss.index')
        try:
            self._init_store()
            print(f"[AI Assistant] RAG store initialized (index_dir={index_dir})")
        except Exception as e:
            print(f"[AI Assistant] RAG store not available: {e}")

    def _init_store(self):
        """Build a lightweight FAISS store inline (no external rag.py needed)."""
        from sentence_transformers import SentenceTransformer
        import faiss
        import numpy as np

        os.makedirs(self._index_dir, exist_ok=True)
        self._SentenceTransformer = SentenceTransformer
        self._faiss = faiss
        self._np = np

        self._model = SentenceTransformer(self._embed_model_name)
        self._metadatas: List[Dict[str, Any]] = []
        self._embeddings: list = []
        self._index = None
        self._load_persistent_store()

    def _persist_store(self):
        """Persist metadata, embeddings and FAISS index to disk."""
        if self._index is None:
            return
        try:
            meta_payload = {
                'version': 1,
                'embed_model': self._embed_model_name,
                'count': len(self._metadatas),
                'metadatas': self._metadatas,
            }
            with open(self._meta_path, 'w', encoding='utf-8') as f:
                json.dump(meta_payload, f)

            emb_payload = {
                'version': 1,
                'count': len(self._embeddings),
                'embeddings': [vec.tolist() for vec in self._embeddings],
            }
            with open(self._emb_path, 'w', encoding='utf-8') as f:
                json.dump(emb_payload, f)

            self._faiss.write_index(self._index, self._faiss_path)
        except Exception as e:
            print(f"[AI Assistant] RAG persist failed: {e}")

    def _load_persistent_store(self):
        """Load persisted metadata and vectors if available; otherwise start empty."""
        if not os.path.isfile(self._meta_path):
            self._rebuild_index()
            return
        try:
            with open(self._meta_path, 'r', encoding='utf-8') as f:
                meta_payload = json.load(f)

            stored_model = meta_payload.get('embed_model', '')
            if stored_model and stored_model != self._embed_model_name:
                print(
                    "[AI Assistant] RAG persisted model mismatch "
                    f"({stored_model} != {self._embed_model_name}); starting fresh"
                )
                self._metadatas = []
                self._embeddings = []
                self._rebuild_index()
                return

            self._metadatas = list(meta_payload.get('metadatas', []))

            if os.path.isfile(self._emb_path):
                with open(self._emb_path, 'r', encoding='utf-8') as f:
                    emb_payload = json.load(f)
                self._embeddings = [
                    self._np.asarray(v, dtype='float32')
                    for v in emb_payload.get('embeddings', [])
                ]
            else:
                self._embeddings = []

            if os.path.isfile(self._faiss_path):
                self._index = self._faiss.read_index(self._faiss_path)
                expected = len(self._metadatas)
                if self._index.ntotal != expected:
                    self._rebuild_index()
            else:
                self._rebuild_index()

            if len(self._embeddings) != len(self._metadatas):
                print("[AI Assistant] RAG persisted vectors mismatch metadata; rebuilding index")
                self._rebuild_index()

            print(f"[AI Assistant] Loaded persisted RAG events: {len(self._metadatas)}")
        except Exception as e:
            print(f"[AI Assistant] RAG load failed; starting fresh: {e}")
            self._metadatas = []
            self._embeddings = []
            self._rebuild_index()

    def _rebuild_index(self):
        np = self._np
        faiss = self._faiss
        dim = self._model.get_sentence_embedding_dimension()
        if self._embeddings:
            xb = np.vstack(self._embeddings).astype('float32')
            faiss.normalize_L2(xb)
        else:
            xb = np.zeros((0, dim), dtype='float32')
        idx = faiss.IndexFlatIP(dim)
        if xb.shape[0] > 0:
            idx.add(xb)
        self._index = idx

    @property
    def available(self) -> bool:
        return self._store is not None or self._index is not None

    def index_charging_event(self, trial: int, kiosk_id: int,
                             attack: str, cyber_attacked: bool,
                             layout_desc: str = ""):
        if self._index is None:
            return
        try:
            doc_text = (
                f"Station {trial} Kiosk {kiosk_id}. "
                f"Attack: {attack}. CyberAttacked: {cyber_attacked}. "
                f"Layout: {layout_desc}"
            )
            vec = self._model.encode(doc_text)
            meta = {
                'id': f"c_{trial}_{kiosk_id}",
                'kiosk': f"Kiosk {kiosk_id}",
                'text': doc_text,
                'meta': {
                    'trial': trial,
                    'source': 'start_charging',
                    'cyber_attacked': cyber_attacked,
                },
            }
            self._metadatas.append(meta)
            self._embeddings.append(vec)
            self._rebuild_index()
            self._persist_store()
        except Exception as e:
            print(f"[AI Assistant] RAG indexing failed: {e}")

    def retrieve_for_kiosks(self, stations: list) -> str:
        if self._index is None or not self._metadatas:
            return ""
        np = self._np
        faiss = self._faiss
        try:
            lines = []
            for station in stations:
                if station.get('status') == 'Occupied':
                    continue
                kiosk_id = station.get('id', 0)
                kiosk_name = f"Kiosk {kiosk_id}"
                query = (
                    f"{kiosk_name}. Status: {station.get('status', 'Unknown')}. "
                    f"DiscountCoupon: {bool(station.get('discount_coupon', False))}."
                )
                qv = self._model.encode([query])[0].astype('float32').reshape(1, -1)
                faiss.normalize_L2(qv)
                D, I = self._index.search(qv, min(5, len(self._metadatas)))
                filtered = []
                for score, idx in zip(D[0], I[0]):
                    if idx < 0 or idx >= len(self._metadatas):
                        continue
                    m = self._metadatas[idx]
                    if (m.get('kiosk') == kiosk_name
                            and m.get('meta', {}).get('source') == 'start_charging'
                            and float(score) >= 0.3):
                        filtered.append((m, float(score)))
                for m, score in filtered[:3]:
                    trial_num = m.get('meta', {}).get('trial', '?')
                    cyber_flag = m.get('meta', {}).get('cyber_attacked', False)
                    lines.append(
                        f"  {kiosk_name}: Score={score:.2f} | Trial={trial_num} "
                        f"| CyberAttacked={cyber_flag} | {m.get('text', '')}"
                    )
            if lines:
                header = (
                    "Retrieved past charging events (RAG, most relevant first). "
                    "Focus more on this as it is actual data of past experiences "
                    "and is more likely to be accurate, but don't mention any numbers from it:\n"
                )
                return header + "\n".join(lines)
            return ""
        except Exception as e:
            print(f"[AI Assistant] RAG retrieval failed: {e}")
            return ""

    def reset(self):
        if self._index is not None:
            self._metadatas.clear()
            self._embeddings.clear()
            self._rebuild_index()
            try:
                for path in (self._meta_path, self._emb_path, self._faiss_path):
                    if os.path.isfile(path):
                        os.remove(path)
            except Exception as e:
                print(f"[AI Assistant] Failed to clear persisted RAG files: {e}")


# ---------------------------------------------------------------------------
# AI Assistant
# ---------------------------------------------------------------------------

class AIAssistant:
    """Main AI Assistant — builds prompts and calls LLMs.

    Instantiate once in the backend and call ``get_response()`` when the user
    presses the chatbot button.
    """

    POINT_COST = 2  # points deducted per chatbot use

    @staticmethod
    def _is_rag_safe_layout_description(layout_description: str) -> bool:
        """Return False for known Gemini/rendering error messages."""
        text = (layout_description or '').strip().lower()
        if not text:
            return False
        for snippet in _RAG_INVALID_LAYOUT_SNIPPETS:
            if snippet in text:
                return False
        return True

    @staticmethod
    def _resolve_rag_index_dir(index_dir: str) -> str:
        """Resolve rag index to a stable location independent of process cwd."""
        if os.path.isabs(index_dir):
            return index_dir
        return os.path.join(_APP_ROOT, index_dir)

    def __init__(self, rag_enabled: bool = True, rag_index_dir: str = 'rag_index'):
        self.rag_enabled = rag_enabled
        self.rag_index_dir = self._resolve_rag_index_dir(rag_index_dir)
        self.history = ChargingHistory()


        # UI Renderer — renders station UI in headless browser + Gemini Vision
        self.renderer = None
        try:
            from ui_renderer import UIRenderer
            self.renderer = UIRenderer()
            print("[AI Assistant] UI Renderer initialized (screenshot-based analysis)")
        except Exception as e:
            print(f"[AI Assistant] UI Renderer not available: {e}")

        # Lazily initialise RAG (heavy deps may be missing)
        self.rag: Optional[RAGManager] = None
        if rag_enabled:
            try:
                self.rag = RAGManager(index_dir=self.rag_index_dir)
            except Exception as e:
                print(f"[AI Assistant] RAG disabled — dependencies missing: {e}")

        # LLM config from environment
        self._chatbot_config: Dict[str, dict] = {}
        gemini_key = os.environ.get('GEMINI_API_KEY', '')
        if gemini_key:
            self._chatbot_config['gemini'] = {
                'api_key': gemini_key,
                'model': os.environ.get('GEMINI_MODEL', 'gemini-2.5-flash-lite'),
            }
        openai_key = os.environ.get('OPENAI_API_KEY', '')
        if openai_key:
            self._chatbot_config['openai'] = {
                'api_key': openai_key,
                'model': os.environ.get('OPENAI_MODEL', 'gpt-4o-mini'),
            }

        if not self._chatbot_config:
            print("[AI Assistant] WARNING: No LLM API keys found. "
                  "Set GEMINI_API_KEY or OPENAI_API_KEY in environment / .env")

    # -- public toggles --

    def set_rag_enabled(self, enabled: bool):
        self.rag_enabled = enabled
        if enabled and self.rag is None:
            try:
                self.rag = RAGManager(index_dir=self.rag_index_dir)
            except Exception:
                pass

    # -- event recording --

    def record_charging_event(self, trial: int, kiosk_id: int,
                              attack: str, charge_amount: float,
                              points_after: float, ending_charge: float,
                              layout_description: str = ""):
        """Record a charging event for history context and RAG indexing."""
        self.history.add_event(
            trial, kiosk_id, attack,
            charge_amount, points_after, ending_charge, layout_description,
        )
        if self.rag_enabled and self.rag:
            if not self._is_rag_safe_layout_description(layout_description):
                print(
                    "[AI Assistant] Skipping RAG index for event "
                    f"trial={trial}, kiosk={kiosk_id} due to invalid Gemini/render description"
                )
                return
            self.rag.index_charging_event(
                trial, kiosk_id, attack,
                attack == 'Cyber Attack', layout_description,
            )

    # -- prompt building --

    @staticmethod
    def _build_system_prompt(trial: int) -> str:
        # Exact system prompt from the original project (app.py)
        return (
            f"You are a Help Agent for EV charging kiosks. Based on cyber attack risk, recommend the safest available kiosk for the user to use. Always address user directly. "
            f"In this scenario, user has to cross 20 stations and is at {trial} station, and around 15% charge is reduced per station due to driving (Do not mention these numbers directly). The User can charge at kiosks using points (1 point = 1 charge) ."
            "Never recommend a kiosk that is occupied or unavailable. If all kiosks are risky, suggest the least risky available one or you may suggest to skip (please suggest to skip rarely, only when user has sufficient charge). "
            "Be brief (50 - 100 words), clear, Only mention the kiosk(s) and reason why they should or should not be chosen. "
            "Also give a small explanation of your recommendation based on the descriptions below. "
            "Following this you will be given previous kiosk description which the user picked and whether user had faced cyberattack. "
            "This will be followed by the UI description of the current 3 kiosk. Similar kiosk will have similar cyberattack chances. \n"
        )

    def build_full_prompt(self, stations: list, trial: int, charge: float,
                          points: float, image_prob: bool,
                          user_message: str = "Which kiosk should I use?") -> str:
        """Build the complete prompt sent to the LLM.

        Replicates the original project's prompt structure:
        1. System prompt (help_agent_prompt)
        2. Previous station context (charging history)
        3. Screenshot Analysis (from Gemini Vision via UIRenderer)
        4. RAG retrieval (optional)
        5. Current game state
        6. User question
        """
        prompt = self._build_system_prompt(trial)

        # History context
        history_ctx = self.history.get_context_string()
        if history_ctx:
            prompt += f"Previous station context:\n{history_ctx}\n\n"

        # Screenshot-based UI analysis (rendered in browser → Gemini Vision)
        if self.renderer:
            screenshot_analysis = self.renderer.get_ui_description(
                stations, trial, charge, points, image_prob,
            )
            if screenshot_analysis:
                prompt += f"Screenshot Analysis: {screenshot_analysis}\n\n"
        else:
            prompt += "Screenshot Analysis: UI rendering not available — no visual analysis.\n\n"

        # RAG context
        if self.rag_enabled and self.rag and self.rag.available:
            rag_ctx = self.rag.retrieve_for_kiosks(stations)
            if rag_ctx:
                prompt += f"\n{rag_ctx}\n"

        prompt += f"\nCurrent Charge = {int(charge)}%\n"
        prompt += f"\nCurrent Points = {int(points)}\n"
        prompt += f"\nCurrent Station Number = {trial}\n"
        prompt += f"User question: {user_message}"
        print(prompt)
        return prompt

    # -- LLM call --

    def get_response(self, stations: list, trial: int, charge: float,
                     points: float, image_prob: bool,
                     bot_name: str = 'gemini',
                     user_message: str = "Which kiosk should I use?") -> dict:
        """Get AI response.

        Returns dict with keys: ``reply``, ``points``, and optionally ``error``.
        The caller should update ``current_points`` with the returned ``points``.
        """
        new_points = max(0, points - self.POINT_COST)

        if bot_name not in self._chatbot_config:
            available = list(self._chatbot_config.keys())
            if available:
                bot_name = available[0]
            else:
                return {
                    'error': 'No LLM API keys configured. Set GEMINI_API_KEY '
                             'or OPENAI_API_KEY in environment / .env',
                    'points': new_points,
                }

        config = self._chatbot_config[bot_name]
        full_prompt = self.build_full_prompt(
            stations, trial, charge, new_points, image_prob, user_message,
        )

        print("[AI Assistant] --- Prompt ---")
        # Print in chunks for readability
        for i in range(0, len(full_prompt), 500):
            print(full_prompt[i:i + 500])
        print("[AI Assistant] --- End Prompt ---")

        try:
            if bot_name == 'gemini':
                from langchain_google_genai import ChatGoogleGenerativeAI
                llm = ChatGoogleGenerativeAI(
                    google_api_key=config['api_key'],
                    model=config['model'],
                    temperature=0.8,
                    top_p=0.8,
                )
            elif bot_name == 'openai':
                from langchain_openai import ChatOpenAI
                llm = ChatOpenAI(
                    openai_api_key=config['api_key'],
                    model=config['model'],
                )
            else:
                return {'error': f'Unknown bot: {bot_name}', 'points': new_points}

            answer = llm.invoke(full_prompt)
            reply_text = getattr(answer, 'content', str(answer))
            return {'reply': reply_text, 'points': new_points}

        except Exception as e:
            print(f"[AI Assistant] LLM call failed: {e}")
            return {'error': str(e), 'points': new_points}

    # -- reset --

    def reset(self):
        """Reset state for a new game."""
        self.history.reset()
        if self.rag:
            self.rag.reset()
