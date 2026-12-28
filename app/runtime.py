"""Storage and credentials for local and hosted sessions."""
import os
from pathlib import Path

from streamlit.runtime.scriptrunner import get_script_run_ctx

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "data"


def _session():
    if get_script_run_ctx(suppress_warning=True) is None:
        return {}
    import streamlit as st
    return st.session_state


def data_root():
    return _session().get("_pixel_data_root", DEFAULT_DATA)


def gemini_key():
    session = _session()
    fallback = "" if "_pixel_data_root" in session else os.getenv("GEMINI_API_KEY", "")
    return (session.get("_pixel_gemini_key") or fallback).strip()
