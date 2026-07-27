import gradio as gr

CUSTOM_CSS = """
.container { max-width: 1200px; margin: 0 auto; }
"""

def render_header():
    """Renders clean top header Markdown for the studio UI."""
    return gr.Markdown("""
    # 🤖 Synthetic Data Studio
    ### Production-Grade Local Synthetic Data Generation, Quality Assurance & Analytics Engine
    ---
    """)