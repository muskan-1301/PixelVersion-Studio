"""Streamlit Community Cloud entry point for PixelVersion Studio."""
from pathlib import Path
import runpy
import shutil
import tempfile

import streamlit as st

root = Path(__file__).resolve().parent
if "_pixel_data_root" not in st.session_state:
    workspace = tempfile.TemporaryDirectory(prefix="pixelversion-")
    target = Path(workspace.name) / "data"
    shutil.copytree(root / "data", target)
    st.session_state["_pixel_workspace"] = workspace
    st.session_state["_pixel_data_root"] = target

runpy.run_path(str(root / "app" / "main.py"), run_name="__main__")
