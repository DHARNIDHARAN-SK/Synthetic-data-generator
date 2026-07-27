# 🤖 Synthetic Data Studio

A production-grade, full-stack engine designed for generating, filtering, balancing, analyzing, and exporting synthetic datasets for AI/ML development. Powered by LangChain, Google Gemini API, local Ollama LLMs, and Gradio.

---

## ✨ Features

- **Multi-Domain Dataset Studio**: Generate structured synthetic datasets across 10+ task domains including classification, conversation, instruction tuning, QA, translation, SQL, and NER.
- **Dual LLM Provider Support**: Dynamically switch between **Google Gemini Cloud AI** (fast, cloud-based) and **Local Ollama** (offline, unlimited local execution).
- **Quality Control & Filtering**: Automated LLM-based quality scoring and evaluation chains to discard low-quality synthetic samples.
- **Semantic Deduplication**: Intelligent duplicate sample detection and removal.
- **Dataset Balancing Engine**: Automatically balance target feature distributions across generated rows.
- **Analytics & Reporting**: Automated data quality reporting with distribution plots.
- **Export Studio**: Package and download datasets in `CSV`, `JSON`, `JSONL`, and `Parquet` formats wrapped in a downloadable `.zip` bundle.

---

## 🛠️ Architecture & Tech Stack

- **UI Framework**: Gradio Web UI
- **LLM Orchestration**: LangChain (`langchain-google-genai`, `langchain-ollama`)
- **Data Engineering**: Pandas, Pydantic, Matplotlib
- **Primary Cloud Model**: Google Gemini API (`gemini-2.5-flash-lite` / `gemini-2.0-flash`)
- **Local Model Engine**: Ollama (`llama3.2:3b`)

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.10+
- (Optional) [Ollama](https://ollama.com/) installed locally for offline execution.

### 2. Installation & Setup

1. **Clone the Repository**
   ```bash
   git clone [https://github.com/DHARNIDHARAN-SK/Synthetic-data-generator.git](https://github.com/DHARNIDHARAN-SK/Synthetic-data-generator.git)
   cd Synthetic-data-generator