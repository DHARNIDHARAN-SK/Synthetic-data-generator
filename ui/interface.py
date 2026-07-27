import os
import gradio as gr
import pandas as pd
from ui.components import CUSTOM_CSS, render_header
from chains.prompt_enhancer import PromptEnhancerChain
from chains.dataset_generator import DatasetGeneratorChain
from chains.quality_checker import QualityCheckerChain
from chains.balancing_chain import DatasetBalancingEngine
from chains.statistics_chain import DatasetReportChain
from chains.export_chain import DatasetExportManager
from processing.validator import DataValidator
from processing.duplicate_detector import SemanticDuplicateDetector
from processing.statistics import DatasetStatistics
from utils.helpers import setup_logger
from config import settings

logger = setup_logger("WebInterface")

DATASET_TYPES = [
    "classification", "conversation", "instruction", "qa", 
    "translation", "summarization", "reasoning", "code", "sql", "ner"
]

def build_app() -> gr.Blocks:
    """Assembles the complete multi-tab Gradio Web UI application."""

    with gr.Blocks(css=CUSTOM_CSS, theme=gr.themes.Soft(), title="Synthetic Data Studio") as app:
        render_header()

        with gr.Row():
            with gr.Accordion("⚙️ API Keys & Model Provider Configuration", open=False):
                with gr.Row():
                    provider_choice = gr.Radio(
                        choices=["gemini", "ollama"], 
                        value="gemini", 
                        label="Model Provider"
                    )
                    api_key_input = gr.Textbox(
                        type="password", 
                        placeholder="Paste Gemini API Key here...", 
                        label="Google Gemini API Key (Optional for Cloud Mode)"
                    )
                    save_keys_btn = gr.Button("💾 Save Provider Config")
                    key_status = gr.Textbox(value="Using Ollama Local", label="Provider Status", interactive=False)

        def update_config(provider, key):
            if provider == "gemini":
                if key and key.strip():
                    os.environ["GEMINI_API_KEY"] = key.strip()
                    settings.keys.GEMINI_API_KEY = key.strip()
                    settings.models.DEFAULT_PROVIDER = "gemini"
                    return "Active Provider: Google Gemini API (Cloud)"
                else:
                    return "Error: Gemini API key required for cloud mode."
            else:
                settings.models.DEFAULT_PROVIDER = "ollama"
                return "Active Provider: Ollama Local (llama3.2:3b)"

        save_keys_btn.click(fn=update_config, inputs=[provider_choice, api_key_input], outputs=[key_status])

        with gr.Tabs():
            # ================= TAB 1: DATASET GENERATOR =================
            with gr.TabItem("📊 Dataset Studio"):
                with gr.Row():
                    with gr.Column(scale=1):
                        dataset_type_dropdown = gr.Dropdown(
                            choices=DATASET_TYPES, value="classification", label="Target Domain / Task Type"
                        )
                        num_samples_slider = gr.Slider(
                            minimum=1, maximum=50, value=5, step=1, label="Number of Samples"
                        )
                        user_prompt_input = gr.Textbox(
                            lines=3, 
                            placeholder="e.g. Customer churn dataset with age, tenure, monthly charges, and churn status...",
                            label="Dataset Description / Requirements"
                        )
                        
                        with gr.Accordion("Advanced Quality & Balancing Options", open=False):
                            enable_quality_check = gr.Checkbox(value=True, label="Enable LLM Quality Filtering")
                            enable_dedup = gr.Checkbox(value=True, label="Enable Semantic Deduplication")
                            target_col_input = gr.Textbox(placeholder="e.g. churned", label="Target Column to Balance (Optional)")

                        generate_btn = gr.Button("🚀 Generate Dataset", variant="primary")

                    with gr.Column(scale=2):
                        status_output = gr.Textbox(label="Execution Status", interactive=False)
                        dataset_preview = gr.DataFrame(label="Generated Dataset Preview", interactive=False)

            # ================= TAB 2: PROMPT ENHANCER =================
            with gr.TabItem("🪄 Prompt Enhancer"):
                gr.Markdown("### Transform rough ideas into precise dataset specifications")
                enhancer_domain = gr.Dropdown(choices=DATASET_TYPES, value="classification", label="Domain")
                raw_prompt = gr.Textbox(lines=2, placeholder="Type short idea...", label="Raw Prompt")
                enhance_btn = gr.Button("✨ Enhance Prompt")
                enhanced_output = gr.Code(label="Enhanced Prompt Specification", language="markdown")

            # ================= TAB 3: ANALYTICS & QUALITY =================
            with gr.TabItem("📈 Analytics & Quality"):
                gr.Markdown("### Dataset Quality Metrics & Visual Distribution")
                analyze_btn = gr.Button("📊 Run Analytics & Report")
                report_output = gr.Markdown(label="AI Executive Quality Report")
                plot_output = gr.Plot(label="Target Feature Distribution")

            # ================= TAB 4: EXPORT & DOWNLOAD =================
            with gr.TabItem("💾 Export Studio"):
                gr.Markdown("### Export Datasets to Production Formats")
                filename_input = gr.Textbox(value="synthetic_dataset", label="Export Base Filename")
                format_checkboxes = gr.CheckboxGroup(
                    choices=["csv", "json", "jsonl", "parquet"], 
                    value=["csv", "json"], 
                    label="Export Formats"
                )
                export_btn = gr.Button("📦 Package & Export Bundle", variant="primary")
                zip_download = gr.File(label="Download Zipped Dataset Bundle")

        # ================= INTERACTIVE EVENT HANDLERS =================
        
        def handle_generation(ds_type, num_samples, prompt_text, do_quality, do_dedup, target_col):
            logger.info("Starting generation pipeline from Web UI...")
            if not prompt_text or not str(prompt_text).strip():
                return pd.DataFrame(), "Error: Please provide a dataset prompt."

            generator = DatasetGeneratorChain(dataset_type=ds_type)
            raw_samples = generator.generate(enhanced_prompt=str(prompt_text), num_samples=int(num_samples))
            
            if not raw_samples:
                return pd.DataFrame(), "Failed to generate samples. Check logs or Ollama status."

            current_samples = raw_samples
            quality_msg = ""
            if bool(do_quality):
                checker = QualityCheckerChain(score_threshold=65)
                accepted, rejected = checker.evaluate_samples(current_samples, dataset_type=ds_type)
                current_samples = accepted if accepted else raw_samples
                quality_msg = f" (Accepted {len(accepted)}/{len(raw_samples)} samples)"

            if bool(do_dedup):
                dedup = SemanticDuplicateDetector(similarity_threshold=0.85)
                current_samples, removed = dedup.filter_duplicates(current_samples)

            if target_col and str(target_col).strip():
                balancer = DatasetBalancingEngine()
                current_samples = balancer.balance_dataset(
                    samples=current_samples, target_column=str(target_col).strip(),
                    dataset_type=ds_type, original_prompt=str(prompt_text)
                )

            df = DataValidator.clean_and_structure(current_samples)
            status_text = f"Successfully generated {len(df)} records!{quality_msg}"
            
            return df, status_text

        generate_btn.click(
            fn=handle_generation,
            inputs=[dataset_type_dropdown, num_samples_slider, user_prompt_input, enable_quality_check, enable_dedup, target_col_input],
            outputs=[dataset_preview, status_output]
        )

        def handle_enhance(domain, raw_p):
            enhancer = PromptEnhancerChain()
            return enhancer.enhance(raw_user_prompt=str(raw_p), dataset_type=domain)

        enhance_btn.click(
            fn=handle_enhance, 
            inputs=[enhancer_domain, raw_prompt], 
            outputs=[enhanced_output]
        )

        def handle_analytics(df):
            if df is None or df.empty:
                return "No data available. Generate a dataset first.", None
            
            report_chain = DatasetReportChain()
            report = report_chain.generate_report(df)
            fig = DatasetStatistics.generate_distribution_plot(df)
            return report, fig

        analyze_btn.click(
            fn=handle_analytics, 
            inputs=[dataset_preview], 
            outputs=[report_output, plot_output]
        )

        def handle_export(df, filename, formats):
            if df is None or df.empty:
                return None
            _, zip_path = DatasetExportManager.process_and_package(df, str(filename), formats)
            return zip_path

        export_btn.click(
            fn=handle_export, 
            inputs=[dataset_preview, filename_input, format_checkboxes], 
            outputs=[zip_download]
        )

    return app


if __name__ == "__main__":
    app = build_app()
    print("\n--- LAUNCHING SYNTHETIC DATA STUDIO WEB UI ---")
    app.launch(server_name="127.0.0.1", server_port=7860, share=False)