"""
ai_assistant.py - AI Assistant pipeline for EVChargingGame BeamNG backend.

Flow:
1. Build station screenshot via UIRenderer (local render fallback)
2. Run VLM analysis (Gemini Vision) with original project prompt
3. Build LLM prompt with:
   - previous charging events
   - screenshot analysis
   - optional RAG retrieval from past charging events
4. Return recommendation response to UI
"""

import json
import os
import time
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

from rag import RAGStore
from ui_renderer import UIRenderer

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(dotenv_path=os.path.join(_THIS_DIR, ".env"))


class AIAssistant:
    def __init__(self, rag_enabled: bool = True, incident_mode: Any = True):
        self.rag_enabled = rag_enabled
        self.incident_mode = self._normalize_incident_mode(incident_mode)
        self.charging_context: List[Dict[str, Any]] = []
        self.screenshot_history: Dict[str, str] = {}
        self.current_screenshot_context: Optional[str] = None
        self.current_screenshot_station: Optional[str] = None

        self.ui_renderer = UIRenderer()

        self.rag_store = None
        if self.rag_enabled:
            try:
                self.rag_store = RAGStore()
                print("[AI Assistant] RAG store initialized")
            except Exception as e:
                print(f"[AI Assistant] RAG disabled - dependencies missing: {e}")
                self.rag_enabled = False

        self._gemini_api_key = os.environ.get("GEMINI_API_KEY")
        self._gemini_model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash-lite")
        self._openai_api_key = os.environ.get("OPENAI_API_KEY")
        self._openai_model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

        self._gemini_client = None
        if self._gemini_api_key:
            try:
                from google import genai

                self._gemini_client = genai.Client(api_key=self._gemini_api_key)
            except Exception as e:
                print(f"[AI Assistant] Gemini LLM init failed: {e}")

        if not self._gemini_api_key and not self._openai_api_key:
            print("[AI Assistant] WARNING: No LLM API keys found. Set GEMINI_API_KEY or OPENAI_API_KEY in environment / .env")

    def reset_session(self) -> None:
        self.charging_context = []
        self.screenshot_history = {}
        self.current_screenshot_context = None
        self.current_screenshot_station = None

    def _normalize_station_key(self, trial: Any) -> str:
        try:
            return str(int(trial))
        except Exception:
            return str(trial or "").strip()

    def _sanitize_screenshot_context(self, raw: Any) -> Optional[str]:
        text = str(raw or "").strip()
        if not text:
            return None

        lowered = text.lower()
        if "ui rendering failed" in lowered:
            return None

        return text

    def _get_verified_screenshot_context(self, trial: Any) -> Optional[str]:
        station_key = self._normalize_station_key(trial)

        if station_key:
            from_history = self._sanitize_screenshot_context(self.screenshot_history.get(station_key))
            if from_history:
                return from_history

        if self.current_screenshot_station == station_key:
            return self._sanitize_screenshot_context(self.current_screenshot_context)

        return None

    def has_verified_screenshot_context(self, trial: Any) -> bool:
        return self._get_verified_screenshot_context(trial) is not None

    def ensure_station_context(self, trial: Any, layout: Optional[Dict[str, Any]] = None) -> Optional[str]:
        existing = self._get_verified_screenshot_context(trial)
        if existing:
            return existing

        if isinstance(layout, dict):
            trial_key = self._normalize_station_key(trial)
            layout_key = self._normalize_station_key(layout.get("Station"))
            if trial_key and trial_key == layout_key:
                self.on_new_station(layout)

        return self._get_verified_screenshot_context(trial)

    def _normalize_incident_mode(self, incident_mode: Any) -> str:
        if isinstance(incident_mode, bool):
            return "cyberattack" if incident_mode else "anomaly"

        mode = str(incident_mode or "cyberattack").strip().lower()
        if mode in {"cyberattack", "cyber attack", "true", "1", "yes", "on"}:
            return "cyberattack"
        if mode in {"anomaly", "false", "0", "no", "off"}:
            return "anomaly"
        return "cyberattack"

    def set_incident_mode(self, incident_mode: Any) -> None:
        self.incident_mode = self._normalize_incident_mode(incident_mode)

    def on_new_station(self, layout: Dict[str, Any]) -> str:
        trial = layout.get("Station", "?")
        description = self.ui_renderer.get_ui_description(layout)
        station_key = self._normalize_station_key(trial)
        clean_description = self._sanitize_screenshot_context(description)

        self.current_screenshot_station = station_key
        self.current_screenshot_context = clean_description
        if station_key and clean_description:
            self.screenshot_history[station_key] = clean_description

        # Return a stable non-empty message to avoid UI-side blank description handling issues.
        return clean_description or "UI analysis unavailable for this station."

    def record_charging_event(
        self,
        trial: int,
        kiosk_used: Optional[int],
        kiosk_attack: str,
        charge_amount: float,
        points_after: float,
        ending_charge: float,
    ) -> None:
        kiosk_label = f"Kiosk {kiosk_used}" if kiosk_used else "Kiosk ?"
        visual = ""
        anomalies = ""

        screenshot_context = self._get_verified_screenshot_context(trial)
        if screenshot_context:
            try:
                sc = json.loads(screenshot_context)
                info = sc.get(kiosk_label, {})
                visual = str(info.get("Visual Content", ""))
                anomalies = str(info.get("Anomalies", ""))
            except Exception:
                pass

        is_occupied = visual.strip().lower() == "occupied"

        attack_label = str(kiosk_attack or "Safe").strip().lower()
        incident_detected = attack_label in {"cyber attack", "system anomaly"}

        event = {
            "trial": int(trial) if trial is not None else 0,
            "kiosk": kiosk_label,
            "attack": kiosk_attack or "Safe",
            "cyber_attacked": incident_detected,
            "occupied": is_occupied,
            "visual_content": visual,
            "anomalies": anomalies,
            "charge_amount": float(charge_amount or 0),
            "points_after": float(points_after or 0),
            "ending_charge": float(ending_charge or 0),
            "timestamp": time.time(),
        }
        self.charging_context.append(event)

        if self.rag_enabled and self.rag_store is not None and not is_occupied:
            try:
                rag_doc = {
                    "id": f"evt_{event['trial']}_{kiosk_label}_{int(event['timestamp']*1000)}",
                    "kiosk": kiosk_label,
                    "text": (
                        f"Visual Content: {event['visual_content']}; "
                        f"Anomalies: {event['anomalies']}; "
                        f"Attack: {event['attack']}; "
                        f"CyberAttacked: {event['cyber_attacked']}"
                    ),
                    "meta": {
                        "source": "start_charging",
                        "trial": event["trial"],
                        "cyber_attacked": event["cyber_attacked"],
                        "occupied": event["occupied"],
                    },
                }
                self.rag_store.add_documents([rag_doc])
            except Exception as e:
                print(f"[AI Assistant] RAG indexing failed during charging event: {e}")

    def _is_occupied_history_entry(self, meta: Dict[str, Any]) -> bool:
        try:
            occupied_meta = meta.get("meta", {}).get("occupied")
            if isinstance(occupied_meta, bool):
                return occupied_meta
            text = str(meta.get("text", "")).lower()
            return "visual content: occupied" in text
        except Exception:
            return False

    def _build_full_prompt(self, message: str, current_charge: float, points: float, trial: int) -> str:
        is_anomaly_mode = self.incident_mode == "anomaly"
        incident_term = "system anomaly" if is_anomaly_mode else "cyber attack"
        incident_term_plural = "system anomalies" if is_anomaly_mode else "cyber attacks"
        incident_risk_phrase = (
            "system anomaly risk (internal glitches, not external attacks)"
            if is_anomaly_mode
            else "cyber attack risk"
        )

        help_agent_prompt = (
            f"You are a Help Agent for EV charging kiosks. Based on {incident_risk_phrase}, recommend the safest available kiosk for the user to use. Always address user directly. "
            f"In this scenario, user has to cross 20 stations and is at {trial} station, and around 15% charge is reduced per station due to driving (Do not mention these numbers directly). The User can charge at kiosks using points (1 point = 1 charge) ."
            "Never recommend a kiosk that is occupied or unavailable. If all kiosks are risky, suggest the least risky available one or you may suggest to skip (please suggest to skip rarely, only when user has sufficient charge). "
            "Be brief (70 - 100 words), clear, Only mention the kiosk(s) and reason why they should or should not be chosen (especially mention anomalies for not recommend ones). "
            "Also give a small explanation of your recommendation based on the descriptions below. "
            f"Following this you will be given previous kiosk description which the user picked and whether user had faced a {incident_term}. "
            f"This will be followed by the UI description of the current 3 kiosk. Similar kiosk will have similar {incident_term_plural} chances. \n"
        )

        context_lines = []
        for event in self.charging_context:
            if event.get("occupied", False):
                continue
            context_lines.append(
                f"Station {event['trial']} ({event['kiosk']}): "
                f"Attack: {event['attack']}, "
                f"IncidentDetected: {event['cyber_attacked']}, "
                f"Visual: {event.get('visual_content', '')}, "
                f"Anomalies: {event.get('anomalies', '')}, "
                f"Charge: {event['charge_amount']}, "
                f"Points after: {event['points_after']}, "
                f"Ending charge: {event['ending_charge']}"
            )

        context_str = "\n".join(context_lines)
        screenshot_context = self._get_verified_screenshot_context(trial)

        full_prompt = help_agent_prompt
        if context_str:
            full_prompt += f"Previous station context:\n{context_str}\n\n"
        if screenshot_context:
            full_prompt += f"Screenshot Analysis: {screenshot_context}\n\n"

        if self.rag_enabled:
            try:
                rag_retrievals = {}
                if self.rag_store is not None:
                    threshold = 0.35
                    sc_obj: Dict[str, Any] = {}
                    if screenshot_context:
                        try:
                            sc_obj = json.loads(screenshot_context)
                        except Exception:
                            sc_obj = {}

                    for kiosk_id in ["Kiosk 1", "Kiosk 2", "Kiosk 3"]:
                        info = sc_obj.get(kiosk_id, {}) if isinstance(sc_obj, dict) else {}
                        visual = str(info.get("Visual Content", "")).strip().lower()
                        if visual == "occupied":
                            rag_retrievals[kiosk_id] = []
                            continue

                        if info:
                            query_text = f"Visual Content: {info.get('Visual Content', '')} Anomalies: {info.get('Anomalies', '')}"
                        else:
                            query_text = kiosk_id

                        candidates = self.rag_store.search(query_text, top_k=10, score_threshold=threshold)
                        filtered = []
                        for meta, score in candidates:
                            try:
                                m = meta.get("meta", {})
                                source = m.get("source")
                                kiosk_label = meta.get("kiosk")
                                if source == "start_charging" and kiosk_label == kiosk_id and not self._is_occupied_history_entry(meta):
                                    filtered.append((meta, score))
                            except Exception:
                                continue
                        rag_retrievals[kiosk_id] = filtered[:3]

                    full_prompt += (
                        "Retrieved past charging events (same kiosk) from RAG (most relevant first). Focus more on this as it is actual data of past experiances and is more likely to be accurate, but dont mention any numbers from it:\n"
                    )
                    for kiosk_id, items in rag_retrievals.items():
                        if not items:
                            continue
                        full_prompt += f"{kiosk_id}:\n"
                        for meta, score in items:
                            trial_meta = meta.get("meta", {}).get("trial", "?")
                            cyber_flag = meta.get("meta", {}).get("cyber_attacked", False)
                            full_prompt += (
                                f"- Score: {score:.2f} | Trial: {trial_meta} | "
                                f"IncidentDetected: {cyber_flag} | Text: {meta.get('text', '')}\n"
                            )
                    full_prompt += "\n"
            except Exception as e:
                print(f"[AI Assistant] RAG retrieval failed in ask(): {e}")

        full_prompt += f"\nCurrent Charge = {int(current_charge)}%\n"
        full_prompt += f"\nCurrent Points = {int(points)}\n"
        full_prompt += f"\nCurrent Station Number = {int(trial)}\n"
        full_prompt += f"User question: {message}"
        print(f"[AI Assistant] Full prompt built:\n{full_prompt}\n")
        return full_prompt

    def _invoke_llm(self, prompt: str) -> str:
        if self._gemini_client is not None:
            try:
                resp = self._gemini_client.models.generate_content(model=self._gemini_model, contents=prompt)
                text = (getattr(resp, "text", None) or "").strip()
                if text:
                    return text
            except Exception as e:
                return f"Gemini request failed: {e}"

        if self._openai_api_key:
            try:
                from openai import OpenAI

                client = OpenAI(api_key=self._openai_api_key)
                resp = client.chat.completions.create(
                    model=self._openai_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.8,
                )
                return resp.choices[0].message.content or "No response from OpenAI"
            except Exception as e:
                return f"OpenAI request failed: {e}"

        return "AI assistant is not configured. Set GEMINI_API_KEY or OPENAI_API_KEY in backend/.env."

    def ask(self, message: str, current_charge: float, points: float, trial: int) -> Dict[str, Any]:
        full_prompt = self._build_full_prompt(message, current_charge=current_charge, points=points, trial=trial)
        answer = self._invoke_llm(full_prompt)
        return {
            "reply": answer,
            "prompt": full_prompt,
        }
