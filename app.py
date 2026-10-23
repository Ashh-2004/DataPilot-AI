"""Streamlit entrypoint proxy for DataPilot AI.

Enables running `streamlit run app.py` from the project root.
"""

from pathlib import Path
import runpy

_frontend_entrypoint = Path(__file__).resolve().parent / "app" / "frontend" / "streamlit_app.py"

if __name__ == "__main__":
    runpy.run_path(str(_frontend_entrypoint), run_name="__main__")
