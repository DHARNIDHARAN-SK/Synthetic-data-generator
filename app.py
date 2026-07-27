import sys
from pathlib import Path

# Add project directory to python path
sys.path.append(str(Path(__file__).parent))

from ui.interface import build_app
from utils.helpers import setup_logger

logger = setup_logger("AppMain")

if __name__ == "__main__":
    logger.info("Initializing Synthetic Data Studio Engine...")
    app = build_app()
    print("\n" + "="*60)
    print("🚀 SYNTHETIC DATA STUDIO IS ONLINE!")
    print("👉 Open http://127.0.0.1:7860 in your web browser")
    print("="*60 + "\n")
    app.launch(server_name="127.0.0.1", server_port=7860, share=False)