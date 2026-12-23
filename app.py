"""NEPSE portfolio lab - Streamlit entry point.

Run locally:  streamlit run app.py
Educational tool only - not investment advice.
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

import ui  # noqa: E402

st.set_page_config(page_title="NEPSE portfolio lab", page_icon=":material/candlestick_chart:",
                   layout="wide")
ui.render()
