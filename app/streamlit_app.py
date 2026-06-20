"""Streamlit demo placeholder for PS2 cloud removal."""

from __future__ import annotations

import streamlit as st


def run_app() -> None:
    """Render a lightweight placeholder UI."""
    st.set_page_config(
        page_title="PS2 Cloud Removal",
        page_icon="🛰️",
        layout="wide",
    )
    st.title("Generative AI Based Cloud Removal and Reconstruction")
    st.info("Model inference is not implemented yet. Scaffold is ready.")


if __name__ == "__main__":
    run_app()
