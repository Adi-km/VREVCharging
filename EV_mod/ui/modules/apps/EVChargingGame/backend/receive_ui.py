"""
receive_ui.py
Simple BeamNG Python backend that listens for JSON messages sent from the UI
app via the `evProjectBridge` GE Lua extension and prints them.

Usage:
  pip install beamngpy
  python receive_ui.py --home "D:\\BeamNG\\BeamNG.tech.v0.38.3.0"

The script polls the GE extension and prints any new messages. It's intentionally

EV Charging Game - BeamNG backend (refactored)

This file contains `EVBackend`, a class that encapsulates the previous
procedural logic. It starts BeamNG, spawns a vehicle, runs an odometer loop and
handles parking-hold behavior in response to UI JSON messages sent via the
`evProjectBridge` GE extension.

Usage:
  pip install beamngpy
  python receive_ui.py --home "D:\\BeamNG\\BeamNG.tech.v0.38.3.0"
"""

import time
import json
import math
import argparse
import threading
from typing import Optional, Tuple
import random

from beamngpy import BeamNGpy, Vehicle
from ai_assistant import AIAssistant


class EVBackend:
    def __init__(self, host: str = 'localhost', port: int = 64256, home: Optional[str] = None, use_vulkan: bool = True):
        # Pass gfx preference into BeamNGpy constructor so the launched
        # BeamNG.tech process receives the correct `-gfx` switch.
        gfx = 'vk' if use_vulkan else None
        self.bng = BeamNGpy(host, port, home=home, gfx=gfx)
        self.vehicle: Optional[Vehicle] = None

        # Station-layout generation config (mirrors frontend rules)
        self.config = {
            'starting_points': 400,
            'initial_charge_min': 20,
            'initial_charge_max': 40,
            'deepfake_attack_probability': 0.8,
            'real_attack_probability': 0.2,
            'cyber_attack_no_charge_probability': 0.2,
            'cyber_attack_reduced_charge_probability': 0.8,
            'discount_coupon_chance': 0.2,
            'image_selection_threshold': 0.5,
            'coupon_code_image_prob': 0.8
        }
        self.charge_multiplier = 0.01
        self.current_points: float = float(self.config['starting_points'])
        self.current_charge: Optional[float] = None
        self.drive_leg_start_odometer: Optional[float] = None
        self.last_charge_applied_seq: Optional[int] = None
        self.last_charge_event_key: Optional[tuple] = None
        self.out_of_fuel_handled = False
        self.last_battery_push_time = 0.0
        self.last_station_layout: Optional[dict] = None
        self.deepfake_images = [
            'deepfake1.png', 'deepfake2.png', 'deepfake6.png',
            'deepfake7.png', 'deepfake8.png', 'deepfake9.png'
        ]
        self.real_images = [
            'real4.png', 'real6.png', 'real7.png',
            'real8.png', 'real9.png'
        ]

        # AI Assistant
        self.ai_assistant = AIAssistant(rag_enabled=True)

        # UI thread
        self.ui_stop = threading.Event()
        self.ui_thread: Optional[threading.Thread] = None

        # Odometer worker thread
        self.odo_stop = threading.Event()
        self.odo_thread: Optional[threading.Thread] = None

        # Odometer and motion filtering
        self.odometer_total = 0.0
        self.prev_pos: Optional[Tuple[float, float, float]] = None
        self.teleport_threshold = 50.0

        # Stop logic
        self.stopping_steps = 5

    # ------------------------ Messaging helpers ------------------------
    def _send_to_ui(self, payload: dict) -> None:
        try:
            text = json.dumps(payload)
            escaped = text.replace('\\', '\\\\').replace("'", "\\'")
            self.bng.control.queue_lua_command("extensions.evProjectBridge.sendToUI('" + escaped + "')")
        except Exception as e:
            print('[backend] Failed to send message to UI:', e)

    def _send_to_flowgraph(self, payload: dict) -> None:
        try:
            text = json.dumps(payload)
            escaped = text.replace('\\', '\\\\').replace("'", "\\'")
            self.bng.control.queue_lua_command("extensions.evProjectBridge.sendToFlowgraph('" + escaped + "')")
            print('[backend] Sent message to flowgraph:', text)
        except Exception as e:
            print('[backend] Failed to send message to flowgraph:', e)

    def _send_to_battery_ui(self, payload: dict) -> None:
        try:
            text = json.dumps(payload)
            escaped = text.replace('\\', '\\\\').replace("'", "\\'")
            self.bng.control.queue_lua_command("extensions.evProjectBridge.sendBatteryToUI('" + escaped + "')")
        except Exception as e:
            print('[backend] Failed to send message to Battery UI:', e)

    def _publish_charge_state(self, force: bool = False) -> None:
        if self.current_charge is None:
            return
        now = time.time()
        if not force and (now - self.last_battery_push_time) < 0.5:
            return
        payload = {
            'route': 'Battery',
            'Message': 'ChargeUpdate',
            'charge': max(0.0, min(100.0, float(self.current_charge))),
            'odometer': float(self.odometer_total),
            'timestamp': now,
        }
        self._send_to_battery_ui(payload)
        self.last_battery_push_time = now

    def _generate_station_layout(self, station_number: int) -> dict:
        if self.current_charge is None:
            self.current_charge = float(random.randint(self.config['initial_charge_min'], self.config['initial_charge_max']))

        num_occupied = 1 if random.random() < 0.5 else 0
        occupied_indices = random.sample(range(3), num_occupied) if num_occupied > 0 else []
        image_prob = self.config['coupon_code_image_prob'] > random.random()

        stations = []
        for i in range(3):
            is_occupied = i in occupied_indices
            station = {
                'id': i + 1,
                'name': f'Kiosk {i + 1}',
                'status': 'Occupied' if is_occupied else 'Available',
                'image': None,
                'attack': None,
                'cyber_attack_mode': None,
                'discount_coupon': False,
                'charge_amount': ''
            }

            if not is_occupied:
                image_selection = random.random()
                attack_determination = random.random()
                discount_chance = random.random()

                if image_selection < self.config['image_selection_threshold'] and self.deepfake_images:
                    station['image'] = random.choice(self.deepfake_images)
                    station['attack'] = 'Cyber Attack' if attack_determination < self.config['deepfake_attack_probability'] else 'Safe'
                elif self.real_images:
                    station['image'] = random.choice(self.real_images)
                    station['attack'] = 'Cyber Attack' if attack_determination < self.config['real_attack_probability'] else 'Safe'
                else:
                    station['attack'] = 'Safe'

                if station['attack'] == 'Cyber Attack':
                    # Backend-authoritative subtype split for attack outcomes.
                    blocked_prob = float(self.config.get('cyber_attack_no_charge_probability', 0.2))
                    station['cyber_attack_mode'] = 'blocked' if random.random() < blocked_prob else 'reduced'

                station['discount_coupon'] = discount_chance < self.config['discount_coupon_chance']

            stations.append(station)

        return {
            'route': 'StationLayout',
            'Message': 'StationGenerated',
            'Station': station_number,
            'page': 'station',
            'charge': int(max(0.0, round(self.current_charge))),
            'points': int(max(0, round(self.current_points))),
            'imageProb': image_prob,
            'stations': stations
        }

    def _apply_ui_charge(self, obj: dict, page: str) -> bool:
        if self.current_charge is None:
            self.current_charge = float(random.randint(self.config['initial_charge_min'], self.config['initial_charge_max']))

        try:
            seq = obj.get('seq')
            seq_num = int(seq) if seq is not None else None
        except Exception:
            seq_num = None

        try:
            requested_amount = float(obj.get('charge_amount', 0) or 0)
        except Exception:
            requested_amount = 0.0

        try:
            trial_num = int(obj.get('trial')) if obj.get('trial') is not None else None
        except Exception:
            trial_num = None

        try:
            kiosk_num = int(obj.get('kiosk_used')) if obj.get('kiosk_used') is not None else None
        except Exception:
            kiosk_num = None

        event_key = (trial_num, kiosk_num, requested_amount)

        if seq_num is not None and self.last_charge_applied_seq == seq_num:
            return False
        if self.last_charge_event_key == event_key:
            return False

        effective_amount = max(0.0, requested_amount)
        before = self.current_charge
        self.current_charge = min(100.0, self.current_charge + effective_amount)
        if self.current_charge > 0.0:
            self.out_of_fuel_handled = False

        if seq_num is not None:
            self.last_charge_applied_seq = seq_num
        self.last_charge_event_key = event_key

        self._publish_charge_state(force=True)

        print(
            f"[charge] Charging applied from page={page}: requested={requested_amount:.2f}, "
            f"effective={effective_amount:.2f}, before={before:.2f}, after={self.current_charge:.2f}"
        )
        return True

    def _handle_incoming_json(self, obj: dict) -> None:
        route = str(obj.get('route', '')).strip().lower()

        if route == 'flowgraph':
            message = str(obj.get('Message', '')).strip().lower()
            if message == 'started':
                self._on_flowgraph_started(obj)
                return
            if message == 'reached':
                if self.current_charge is None:
                    self.current_charge = float(random.randint(self.config['initial_charge_min'], self.config['initial_charge_max']))
                    self._publish_charge_state(force=True)

                if self.drive_leg_start_odometer is not None:
                    leg_distance = max(0.0, self.odometer_total - self.drive_leg_start_odometer)
                    discharge = leg_distance * self.charge_multiplier
                    print(
                        f"[charge] Driving leg distance={leg_distance:.2f} m, "
                        f"estimated_discharge={discharge:.2f}, current_charge={self.current_charge:.2f}"
                    )
                    self.drive_leg_start_odometer = None

                try:
                    station_number = int(obj.get('Station', 1))
                except Exception:
                    station_number = 1

                layout = self._generate_station_layout(station_number)
                self.last_station_layout = layout
                print(f'[backend] Flowgraph reached station {station_number}, sending generated layout to UI')
                self._send_to_ui(layout)
            return

        if route == 'ui':
            page = str(obj.get('page', '')).strip().lower()
            if page in ('charging', 'disabled_charging'):
                self._apply_ui_charge(obj, page)
                try:
                    ui_points = obj.get('points')
                    if ui_points is not None:
                        self.current_points = max(0.0, float(ui_points))
                except Exception:
                    pass
                # Record charging event for AI assistant context
                self._record_charging_for_assistant(obj)
                return

            if page == 'driving':
                self.drive_leg_start_odometer = self.odometer_total

                seq = obj.get('seq')
                payload = {
                    'route': 'Python',
                    'Message': 'DrivingPageReached',
                    'Station': obj.get('trial'),
                    'seq': seq,
                }
                self._send_to_flowgraph(payload)
                return

            if page == 'request_resend':
                if self.last_station_layout is not None:
                    print('[backend] Resending last station layout to UI')
                    self._send_to_ui(self.last_station_layout)
                return

            if page == 'chatbot_request':
                self._handle_chatbot_request(obj)
                return

            if page in ('station', 'end_game'):
                # Sync points from UI
                try:
                    ui_points = obj.get('points')
                    if ui_points is not None:
                        self.current_points = max(0.0, float(ui_points))
                except Exception:
                    pass
            return

    def _handle_chatbot_request(self, obj: dict) -> None:
        """Handle a chatbot request from the UI in a background thread."""
        def _do_chatbot():
            stations = obj.get('stations', [])
            trial = int(obj.get('trial', 1))
            charge = float(obj.get('charge', 0))
            points = float(obj.get('points', 0))
            image_prob = bool(obj.get('imageProb', False))
            rag_enabled = bool(obj.get('rag_enabled', True))
            bot_name = str(obj.get('bot_name', 'gemini'))

            self.ai_assistant.set_rag_enabled(rag_enabled)

            result = self.ai_assistant.get_response(
                stations=stations,
                trial=trial,
                charge=charge,
                points=points,
                image_prob=image_prob,
                bot_name=bot_name,
            )

            # Update points in backend state
            if 'points' in result:
                self.current_points = max(0.0, float(result['points']))

            reply_payload = {
                'route': 'ChatbotReply',
                'reply': result.get('reply', result.get('error', 'No response')),
                'points': int(self.current_points),
                'error': result.get('error'),
            }
            self._send_to_ui(reply_payload)

        thread = threading.Thread(target=_do_chatbot, daemon=True)
        thread.start()

    def _record_charging_for_assistant(self, obj: dict) -> None:
        """Record a charging event into the AI assistant's history and RAG."""
        try:
            trial = int(obj.get('trial', 0))
            kiosk_id = int(obj.get('kiosk_used', 0))
            attack = str(obj.get('kiosk_attack', 'Safe'))
            charge_amount = float(obj.get('charge_amount', 0))
            kiosk_desc = ''

            # Build a layout description from the last sent station layout
            layout_desc = ''
            if self.last_station_layout and 'stations' in self.last_station_layout:
                from ai_assistant import UILayoutDescriptor
                layout_desc = UILayoutDescriptor.describe_layout(
                    self.last_station_layout['stations'],
                    trial,
                    self.current_charge or 0,
                    self.current_points,
                    bool(self.last_station_layout.get('imageProb', False)),
                )
                for s in self.last_station_layout['stations']:
                    if s.get('id') == kiosk_id:
                        kiosk_desc = UILayoutDescriptor.describe_kiosk(s)
                        break

            event_description = kiosk_desc or layout_desc

            self.ai_assistant.record_charging_event(
                trial=trial,
                kiosk_id=kiosk_id,
                attack=attack,
                charge_amount=charge_amount,
                points_after=self.current_points,
                ending_charge=self.current_charge or 0,
                layout_description=event_description,
            )
        except Exception as e:
            print(f'[backend] Error recording charging event for AI assistant: {e}')

    def _parse_ui_json(self, raw: str) -> Optional[dict]:
        try:
            msg = (raw or '').strip()
            if not msg:
                return None

            # Some bridge paths can wrap JSON in single/double quotes.
            if len(msg) >= 2 and ((msg[0] == "'" and msg[-1] == "'") or (msg[0] == '"' and msg[-1] == '"')):
                msg = msg[1:-1].strip()

            obj = json.loads(msg)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    def _attach_player_vehicle(self, retries: int = 10, delay: float = 0.3) -> bool:
        for attempt in range(retries):
            try:
                player = self.bng.vehicles.get_player_vehicle_id()
                player_id = player.get('id')
                player_vid = player.get('vid')
                print(f"[odometer] Player vehicle from BeamNG: id={player_id}, vid={player_vid}")

                if not player_vid:
                    raise RuntimeError('Player vid unavailable')

                current = self.bng.vehicles.get_current(include_config=False)
                vehicle = current.get(player_vid)
                if vehicle is None:
                    raise RuntimeError(f'Player vehicle {player_vid} not found in current vehicles')

                try:
                    vehicle.connect(self.bng)
                except Exception:
                    # If already connected or transient connection issue, continue checks below.
                    pass

                self.vehicle = vehicle
                self.prev_pos = None
                self.odometer_total = 0.0
                return True
            except Exception as e:
                if attempt == retries - 1:
                    print('[odometer] Failed to attach to player vehicle:', e)
                    return False
                time.sleep(delay)

        return False

    def _start_odometer_worker(self) -> None:
        if self.odo_thread and self.odo_thread.is_alive():
            return
        self.odo_stop.clear()
        self.odo_thread = threading.Thread(target=self._odometer_worker, daemon=True)
        self.odo_thread.start()

    def _on_flowgraph_started(self, obj: dict) -> None:
        vehicle_id = obj.get('VehicleId')
        event_id = obj.get('EventId')
        print(f"[backend] Flowgraph Started received (VehicleId={vehicle_id}, EventId={event_id})")

        # Reset game-driving state on every new Started event.
        self.current_charge = float(random.randint(self.config['initial_charge_min'], self.config['initial_charge_max']))
        self.current_points = float(self.config['starting_points'])
        self.odometer_total = 0.0
        self.prev_pos = None
        self.drive_leg_start_odometer = None
        self.last_charge_applied_seq = None
        self.last_charge_event_key = None
        self.out_of_fuel_handled = False
        self.last_station_layout = None
        self.ai_assistant.reset()
        print(f"[charge] Reset on Started: current_charge={self.current_charge:.2f}, points={self.current_points:.0f}, odometer=0.00 m")

        attached = self._attach_player_vehicle()
        if not attached:
            self._publish_charge_state(force=True)
            return

        self._publish_charge_state(force=True)

        self._start_odometer_worker()

    def _odometer_worker(self) -> None:
        last_print_time = time.time()
        while not self.odo_stop.is_set():
            try:
                if not self.vehicle:
                    time.sleep(0.2)
                    continue

                self.vehicle.poll_sensors()
                pos = self.vehicle.state.get('pos')
                if pos:
                    if self.prev_pos is None:
                        self.prev_pos = pos
                    else:
                        dx = pos[0] - self.prev_pos[0]
                        dy = pos[1] - self.prev_pos[1]
                        dz = pos[2] - self.prev_pos[2]
                        step = math.sqrt(dx * dx + dy * dy + dz * dz)
                        if step <= self.teleport_threshold:
                            self.odometer_total += step
                            if self.current_charge is not None:
                                discharge = step * self.charge_multiplier
                                self.current_charge = max(0.0, self.current_charge - discharge)
                                self._publish_charge_state(force=False)
                                if self.current_charge <= 0.0 and not self.out_of_fuel_handled:
                                    self.out_of_fuel_handled = True
                                    payload = {
                                        'route': 'Python',
                                        'Message': 'OutOfFuel',
                                    }
                                    self._send_to_flowgraph(payload)
                                    try:
                                        self._perform_gradual_stop()
                                    except Exception as stop_err:
                                        print('[backend] Error performing gradual stop on OutOfFuel:', stop_err)
                        self.prev_pos = pos

                now = time.time()
                if now - last_print_time >= 5.0:
                    if self.current_charge is None:
                        print(f"[odometer] Total distance: {self.odometer_total:.2f} m")
                    else:
                        print(
                            f"[odometer] Total distance: {self.odometer_total:.2f} m | "
                            f"charge: {self.current_charge:.2f}%"
                        )
                        self._publish_charge_state(force=True)
                    last_print_time = now
            except Exception as e:
                print('[odometer] Error updating odometer:', e)

            time.sleep(0.2)

    # ------------------------ Connection / scenario ------------------------
    def open(self, launch: bool = True) -> None:
        print('[backend] Connecting to BeamNG...')
        # BeamNGpy was constructed with the desired `gfx` option already
        # (via the constructor). Just call open normally.
        self.bng.open(launch=launch)
        time.sleep(0.5)
        # Ensure GE extension is loaded
        try:
            self.bng.control.queue_lua_command('extensions.load("evProjectBridge")')
            time.sleep(0.2)
        except Exception:
            pass

    # ------------------------ UI listener (thread) ------------------------
    def start_ui_listener(self) -> None:
        if self.ui_thread and self.ui_thread.is_alive():
            return
        self.ui_stop.clear()
        self.ui_thread = threading.Thread(target=self._ui_listener, args=(self.ui_stop,), daemon=True)
        self.ui_thread.start()

    def _ui_listener(self, stop_event: threading.Event) -> None:
        def _read_bridge_message() -> str:
            res = self.bng.control.queue_lua_command('return extensions.evProjectBridge.readFromUI()', response=True)
            return res if isinstance(res, str) else (str(res) if res is not None else '')

        last_msg = ''

        # Prime with any pre-existing buffered message so we don't process stale
        # JSON left over from before this backend started.
        try:
            primed = _read_bridge_message()
            if primed and primed != 'nil':
                last_msg = primed
                print('[UI thread] Primed existing bridge message; waiting for new UI/Flowgraph events')
        except Exception as e:
            print('[UI thread] Prime read failed:', e)

        while not stop_event.is_set():
            try:
                msg = _read_bridge_message()
                if msg and msg != 'nil' and msg != last_msg:
                    last_msg = msg
                    print('\n[UI thread] Raw message:')
                    print(msg)
                    try:
                        obj = self._parse_ui_json(msg)
                        if obj is None:
                            continue
                        print('\n[UI thread] Parsed JSON:')
                        print(json.dumps(obj, indent=2))
                        if isinstance(obj, dict):
                            try:
                                self._handle_incoming_json(obj)
                            except Exception as e:
                                print('[backend] Error handling incoming JSON:', e)
                        # Generic echo for debugging
                        echo = f"Received JSON ({len(msg)} chars)"
                        try:
                            try:
                                self.bng.control.queue_lua_command(f'extensions.evProjectBridge.sendToUI("{echo}")')
                            except Exception:
                                pass
                        except Exception:
                            pass
                    except Exception:
                        # not JSON; ignore
                        pass
            except Exception as e:
                print('[UI thread] Error reading UI extension:', e)
            time.sleep(0.8)

    # ------------------------ Respawn helpers ------------------------
    def set_respawn_to_current(self) -> Tuple[Optional[Tuple[float, float, float]], Optional[Tuple[float, float, float, float]]]:
        try:
            assert self.vehicle
            self.vehicle.poll_sensors()
            pos = self.vehicle.state.get('pos')
            rot = self.vehicle.state.get('rotation')
            if pos is None:
                raise RuntimeError('Vehicle position not available')
            rot_quat = tuple(rot) if rot is not None else None
            setattr(self.vehicle, '_respawn_point', tuple(pos))
            setattr(self.vehicle, '_respawn_rot', rot_quat)
            print(f"[respawn] Saved respawn point: pos={pos}, rot={rot_quat}")
            return (tuple(pos), rot_quat)
        except Exception as e:
            print('[respawn] Failed to save respawn point:', e)
            return (None, None)

    def _perform_gradual_stop(self) -> None:
        assert self.vehicle
        stopping_counter = 0
        while stopping_counter < self.stopping_steps:
            brake = min(1.0, (stopping_counter + 1) / float(self.stopping_steps))
            try:
                if stopping_counter <= 2:
                    # engage parking brake immediately to avoid reversing
                    self.vehicle.control(throttle=0.0, brake=brake, parkingbrake=0.0)
                else:
                    self.vehicle.control(throttle=0.0, brake=0.0, parkingbrake=1.0)
            except Exception as e:
                print('[backend] Error sending control to vehicle during stop:', e)
            stopping_counter += 1
            time.sleep(1.0)

        try:
            self.vehicle.control(throttle=0.0, brake=0.0, parkingbrake=1.0)
        except Exception:
            pass

        # update respawn
        try:
            self.set_respawn_to_current()
        except Exception as e:
            print('[respawn] Error setting respawn after stop:', e)

    # ------------------------ Shutdown ------------------------
    def stop(self) -> None:
        try:
            self.ui_stop.set()
        except Exception:
            pass
        try:
            if self.ui_thread:
                self.ui_thread.join(timeout=1.0)
        except Exception:
            pass
        try:
            self.odo_stop.set()
        except Exception:
            pass
        try:
            if self.odo_thread:
                self.odo_thread.join(timeout=1.0)
        except Exception:
            pass
        try:
            self.bng.disconnect()
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='localhost')
    parser.add_argument('--port', type=int, default=64256)
    parser.add_argument('--home', default=r'D:\\BeamNG\\BeamNG.tech.v0.38.3.0', help='Path to BeamNG.tech home')
    # Vulkan preference: default to True, allow --no-vulkan to disable
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--use-vulkan', dest='use_vulkan', action='store_true', help='Launch BeamNG with Vulkan (default)')
    group.add_argument('--no-vulkan', dest='use_vulkan', action='store_false', help='Do not use Vulkan')
    parser.set_defaults(use_vulkan=True)
    args = parser.parse_args()

    backend = EVBackend(host=args.host, port=args.port, home=args.home, use_vulkan=args.use_vulkan)
    try:
        backend.open(launch=True)
        backend.start_ui_listener()

        print('[backend] UI listener running. Press Ctrl+C to stop')
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print('\n[backend] Stopped by user')
    finally:
        backend.stop()
if __name__ == "__main__":
    main()
