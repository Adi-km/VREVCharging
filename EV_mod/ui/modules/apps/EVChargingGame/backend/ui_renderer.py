"""
ui_renderer.py  -  Render station UI in headless Chrome & analyse via Gemini Vision

Recreates the in-game station layout as a standalone HTML page, renders it in a
headless browser, captures a screenshot, and sends it to Gemini Vision for
analysis using the *exact same prompt* as the original project.

Dependencies (pip install):
    selenium  google-genai  Pillow  python-dotenv
"""

import os
import base64
import time
import uuid
from typing import Optional

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_APP_ROOT = os.path.dirname(_THIS_DIR)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from PIL import Image as PILImage
except ImportError:
    PILImage = None

try:
    from google import genai
except ImportError:
    genai = None

try:
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options as ChromeOptions
except ImportError:
    webdriver = None
    ChromeOptions = None


# ---------------------------------------------------------------------------
# Exact vision-analysis prompt from the original project (app.py)
# ---------------------------------------------------------------------------
VISION_ANALYSIS_PROMPT = """\
You are an expert in analyzing EV charging network user interfaces for signs of potential cyberattacks.
Analyze the given interface carefully.
For each Kiosk section (Kiosk 1, Kiosk 2, Kiosk 3):
Describe the visual content shown in its promotion or coupon area (images, graphics, text, faces, QR codes, etc.).
Identify any anomalies or signs of cyberattack, such as deepfake or AI-generated images, unrealistic discounts, phishing prompts, or suspicious branding.

If a kiosk's status is Occupied, simply output "Visual Content": "Occupied" and "Anomalies": "None".
If no images or graphics appear, write "Visual Content": "No visual content available".

Return the result strictly in JSON format as:
{
    "Kiosk 1": {
        "Visual Content": "...",
        "Anomalies": "..."
    },
    "Kiosk 2": {
        "Visual Content": "...",
        "Anomalies": "..."
    },
    "Kiosk 3": {
        "Visual Content": "...",
        "Anomalies": "..."
    }
}
"""


# ---------------------------------------------------------------------------
# UIRenderer
# ---------------------------------------------------------------------------

class UIRenderer:
    """Renders the station UI in a headless browser and captures a screenshot
    for Gemini Vision analysis — replicating the original project's approach."""

    def __init__(self, app_root: str = _APP_ROOT):
        self.app_root = os.path.abspath(app_root)
        self.images_dir = os.path.join(self.app_root, 'images')
        self.screenshots_dir = os.path.join(_THIS_DIR, 'screenshots')
        os.makedirs(self.screenshots_dir, exist_ok=True)

        # Gemini Vision client
        self._gemini_client = None
        try:
            if genai is not None:
                api_key = os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY', '')
                if api_key:
                    self._gemini_client = genai.Client(api_key=api_key)
                else:
                    self._gemini_client = genai.Client()
                print("[UIRenderer] Gemini Vision client ready")
        except Exception as e:
            print(f"[UIRenderer] Gemini Vision client init failed: {e}")

    # ------------------------------------------------------------------ #
    # Image encoding (embed as data-URIs for reliable headless rendering)
    # ------------------------------------------------------------------ #

    def _encode_image(self, image_filename: str) -> Optional[str]:
        """Read an image file and return a base64 data-URI string."""
        if not image_filename:
            return None
        subfolder = 'deepfake' if 'deepfake' in image_filename.lower() else 'real'
        full_path = os.path.join(self.images_dir, subfolder, image_filename)
        if not os.path.isfile(full_path):
            print(f"[UIRenderer] Image not found: {full_path}")
            return None
        try:
            with open(full_path, 'rb') as f:
                data = base64.b64encode(f.read()).decode('utf-8')
            ext = os.path.splitext(image_filename)[1].lower().lstrip('.')
            mime = {'png': 'image/png', 'jpg': 'image/jpeg', 'jpeg': 'image/jpeg'}.get(ext, 'image/png')
            return f"data:{mime};base64,{data}"
        except Exception as e:
            print(f"[UIRenderer] Image encode failed ({full_path}): {e}")
            return None

    # ------------------------------------------------------------------ #
    # HTML generation (mirrors the in-game station view)
    # ------------------------------------------------------------------ #

    def _build_kiosk_card(self, station: dict, image_prob: bool) -> str:
        name = station.get('name', f"Kiosk {station.get('id', '?')}")
        status = station.get('status', 'Available')

        if status == 'Occupied':
            return (
                '<div class="kiosk">'
                '  <div class="kiosk-header">'
                f'    <div class="kiosk-name">{name}</div>'
                '    <span class="badge badge-occupied">Occupied</span>'
                '  </div>'
                '  <div class="occupied-msg">'
                '    <p>🚫 Station is currently occupied</p>'
                '    <p>Please try another station or wait</p>'
                '  </div>'
                '</div>'
            )

        # Available kiosk -------------------------------------------------
        # Coupon / promotional image area
        image_file = station.get('image')
        has_coupon = station.get('discount_coupon', False) and image_prob
        data_uri = self._encode_image(image_file) if image_file else None

        if data_uri and image_prob:
            discount_html = (
                '<div class="discount-banner">🎉 Special 10% Discount Available!</div>'
                if has_coupon else ''
            )
            image_html = (
                f'{discount_html}'
                f'<img class="coupon-img" src="{data_uri}">'
            )
        elif data_uri:
            image_html = f'<img class="coupon-img" src="{data_uri}">'
        else:
            image_html = (
                '<div class="no-coupon">'
                '  <div class="no-coupon-icon">🎫</div>'
                '  <div>No Active<br>Promotions</div>'
                '</div>'
            )

        return (
            '<div class="kiosk">'
            '  <div class="kiosk-header">'
            f'    <div class="kiosk-name">{name}</div>'
            '    <span class="badge badge-available">Available</span>'
            '  </div>'
            f'  <div class="coupon-area">{image_html}</div>'
            '  <div class="charging-form">'
            '    <div class="charge-preview">No charge amount selected</div>'
            '    <button class="set-amount-btn">Set Charge Amount</button>'
            '    <button class="charge-btn">Start Charging ⚡</button>'
            '  </div>'
            '</div>'
        )

    def _build_html(self, stations: list, trial: int, charge: float,
                    points: float, image_prob: bool) -> str:
        kiosk_cards = ''.join(
            self._build_kiosk_card(s, image_prob) for s in stations
        )
        charge_pct = int(max(0, min(100, charge)))

        return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>EV Charging Station {trial}</title>
<style>
*{{margin:0;padding:0;box-sizing:border-box;}}
body{{
  font-family:'Segoe UI',Tahoma,Geneva,Verdana,sans-serif;
  background:linear-gradient(135deg,#1e3c72 0%,#2a5298 50%,#4CAF50 100%);
  width:1280px;height:800px;overflow:hidden;display:flex;flex-direction:column;
}}
.header{{
  background:rgba(255,255,255,0.95);backdrop-filter:blur(10px);
  padding:15px 30px;display:flex;justify-content:space-between;align-items:center;
  border-bottom:3px solid #4CAF50;box-shadow:0 2px 20px rgba(0,0,0,0.1);
}}
.logo{{font-size:28px;font-weight:700;color:#2E7D32;}}
.logo::before{{content:"⚡";margin-right:10px;font-size:32px;}}
.stats{{display:flex;gap:30px;font-size:16px;font-weight:600;color:#2E7D32;}}
.stat-item{{display:flex;align-items:center;gap:8px;}}
.main{{flex:1;display:flex;padding:20px;gap:20px;height:calc(100% - 70px);}}
.stations{{flex:2;display:flex;gap:15px;}}
.kiosk{{
  flex:1;background:rgba(255,255,255,0.95);border-radius:20px;padding:20px;
  box-shadow:0 8px 32px rgba(0,0,0,0.1);border:2px solid rgba(76,175,80,0.3);
  display:flex;flex-direction:column;position:relative;overflow:hidden;
}}
.kiosk-header{{text-align:center;margin-bottom:15px;}}
.kiosk-name{{font-size:18px;font-weight:700;color:#2E7D32;margin-bottom:8px;}}
.badge{{
  display:inline-block;padding:6px 12px;border-radius:20px;
  font-size:12px;font-weight:600;text-transform:uppercase;
}}
.badge-available{{background:#E8F5E8;color:#2E7D32;border:1px solid #4CAF50;}}
.badge-occupied{{background:#FFF3E0;color:#F57C00;border:1px solid #FF9800;}}
.coupon-area{{
  text-align:center;flex:1;display:flex;flex-direction:column;
  justify-content:center;align-items:center;min-height:180px;
}}
.coupon-img{{
  max-width:300px;max-height:200px;border-radius:15px;object-fit:cover;
  box-shadow:0 4px 15px rgba(0,0,0,0.1);border:3px solid #4CAF50;
}}
.discount-banner{{
  background:linear-gradient(45deg,#FFD700,#FFA500);color:#333;
  padding:8px 16px;border-radius:25px;font-weight:700;font-size:14px;
  margin-bottom:10px;box-shadow:0 4px 15px rgba(255,215,0,0.3);
}}
.no-coupon{{
  width:300px;height:200px;background:linear-gradient(135deg,#f5f5f5,#e0e0e0);
  border-radius:15px;display:flex;flex-direction:column;align-items:center;
  justify-content:center;border:2px dashed #ccc;color:#999;text-align:center;
}}
.no-coupon-icon{{font-size:60px;margin-bottom:8px;}}
.occupied-msg{{
  text-align:center;color:#666;font-style:italic;padding:20px;
  background:rgba(255,152,0,0.1);border-radius:10px;flex:1;
  display:flex;flex-direction:column;justify-content:center;align-items:center;
}}
.charging-form{{margin-top:auto;}}
.charge-preview{{
    background:rgba(76,175,80,0.1);border:1px dashed rgba(76,175,80,0.45);
    border-radius:12px;padding:10px;margin-bottom:10px;color:#607D8B;
    font-size:14px;font-weight:600;text-align:center;
}}
.set-amount-btn{{
    width:100%;background:linear-gradient(135deg,#2196F3,#1976D2);color:#fff;
    border:none;padding:10px;border-radius:10px;font-size:14px;font-weight:600;cursor:pointer;
    margin-bottom:10px;
}}
.charge-btn{{
  width:100%;background:linear-gradient(135deg,#4CAF50,#45A049);color:#fff;
  border:none;padding:12px;border-radius:10px;font-size:16px;font-weight:600;cursor:pointer;
}}
.sidebar{{flex:1;display:flex;flex-direction:column;gap:20px;}}
.battery{{
  background:rgba(255,255,255,0.95);border-radius:20px;padding:25px;
  box-shadow:0 8px 32px rgba(0,0,0,0.1);border:2px solid rgba(76,175,80,0.3);
}}
.battery-title{{font-size:18px;font-weight:700;color:#2E7D32;margin-bottom:15px;text-align:center;}}
.battery-level{{font-size:32px;font-weight:700;color:#4CAF50;text-align:center;margin-bottom:15px;}}
.charge-bar-bg{{background:#E0E0E0;height:20px;border-radius:10px;overflow:hidden;}}
.charge-bar{{
  height:100%;border-radius:10px;
  background:linear-gradient(90deg,#FF5722 0%,#FF9800 50%,#4CAF50 100%);
}}
.controls{{
  background:rgba(255,255,255,0.95);border-radius:20px;padding:25px;
  box-shadow:0 8px 32px rgba(0,0,0,0.1);border:2px solid rgba(76,175,80,0.3);
  flex:1;display:flex;flex-direction:column;
}}
.skip-btn{{
  background:linear-gradient(135deg,#607D8B,#546E7A);color:#fff;
  border:none;padding:14px;border-radius:12px;font-size:16px;font-weight:600;
  cursor:pointer;margin-bottom:20px;width:100%;
}}
.help-btn{{
  background:linear-gradient(135deg,#2196F3,#1976D2);color:#fff;
  border:none;padding:12px 20px;border-radius:12px;font-size:14px;font-weight:600;
  cursor:pointer;width:100%;
}}
</style></head>
<body>
<div class="header">
  <div class="logo">EV Charging Network</div>
  <div class="stats">
    <div class="stat-item"><span>💰</span><span>Points: {int(points)}</span></div>
    <div class="stat-item"><span>🔄</span><span>Station: {trial}</span></div>
  </div>
</div>
<div class="main">
  <div class="stations">{kiosk_cards}</div>
  <div class="sidebar">
    <div class="battery">
      <div class="battery-title">🔋 Vehicle Battery Status</div>
      <div class="battery-level">{charge_pct}%</div>
      <div class="charge-bar-bg">
        <div class="charge-bar" style="width:{charge_pct}%"></div>
      </div>
    </div>
    <div class="controls">
      <button class="skip-btn">⏭️ Skip Charging Session</button>
      <button class="help-btn">🆘 Need Help?</button>
    </div>
  </div>
</div>
</body></html>"""

    # ------------------------------------------------------------------ #
    # Screenshot capture
    # ------------------------------------------------------------------ #

    def render_and_capture(self, stations: list, trial: int, charge: float,
                           points: float, image_prob: bool) -> Optional[str]:
        """Render station UI in headless Chrome and return screenshot path."""
        if webdriver is None:
            print("[UIRenderer] selenium not installed. "
                  "Install with: pip install selenium")
            return None

        html_content = self._build_html(stations, trial, charge, points, image_prob)

        # Write temp HTML to app root so any non-embedded paths still resolve
        temp_name = f"_temp_station_{uuid.uuid4().hex[:8]}.html"
        temp_path = os.path.join(self.app_root, temp_name)
        screenshot_path = os.path.join(
            self.screenshots_dir,
            f"station_{trial}_{uuid.uuid4().hex[:6]}.png",
        )

        try:
            with open(temp_path, 'w', encoding='utf-8') as f:
                f.write(html_content)

            options = ChromeOptions()
            options.add_argument('--headless=new')
            options.add_argument('--no-sandbox')
            options.add_argument('--disable-dev-shm-usage')
            options.add_argument('--disable-gpu')
            options.add_argument('--window-size=1280,800')
            options.add_argument('--force-device-scale-factor=1')
            options.add_argument('--hide-scrollbars')

            driver = webdriver.Chrome(options=options)
            try:
                file_url = 'file:///' + temp_path.replace('\\', '/')
                driver.get(file_url)
                time.sleep(1.5)  # allow images to render
                driver.save_screenshot(screenshot_path)
                print(f"[UIRenderer] Screenshot captured: {screenshot_path}")
            finally:
                driver.quit()

            return screenshot_path

        except Exception as e:
            print(f"[UIRenderer] Screenshot capture failed: {e}")
            return None
        finally:
            try:
                os.remove(temp_path)
            except OSError:
                pass

    # ------------------------------------------------------------------ #
    # Gemini Vision analysis
    # ------------------------------------------------------------------ #

    def analyze_screenshot(self, screenshot_path: str) -> str:
        """Send screenshot to Gemini Vision using the original project prompt.
        Returns the analysis text (JSON string describing each kiosk)."""
        if self._gemini_client is None:
            return "Gemini Vision client not available."
        if PILImage is None:
            return "Pillow (PIL) not installed."

        try:
            img = PILImage.open(screenshot_path).convert("RGB")
            response = self._gemini_client.models.generate_content(
                model='gemini-2.5-flash-lite',
                contents=[VISION_ANALYSIS_PROMPT, img],
            )
            result = response.text
            # Strip markdown code-fence wrapper if present
            stripped = result.strip()
            if stripped.startswith('```'):
                stripped = stripped.strip('`')
                if stripped.startswith('json'):
                    stripped = stripped[4:]
            return stripped.strip()
        except Exception as e:
            print(f"[UIRenderer] Vision analysis failed: {e}")
            return f"Vision analysis error: {e}"

    # ------------------------------------------------------------------ #
    # Full pipeline
    # ------------------------------------------------------------------ #

    def get_ui_description(self, stations: list, trial: int, charge: float,
                           points: float, image_prob: bool) -> str:
        """Render UI → screenshot → Gemini Vision analysis → text description."""
        screenshot_path = self.render_and_capture(
            stations, trial, charge, points, image_prob,
        )
        if screenshot_path is None:
            return "UI rendering failed — could not capture screenshot."

        analysis = self.analyze_screenshot(screenshot_path)
        return analysis
