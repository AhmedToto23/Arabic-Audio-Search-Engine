# 🎧 Arabic Audio Search Engine

<div align="center">

**An intelligent, end-to-end system for semantic search inside Arabic audio using Speech Recognition and Neural Retrieval**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-orange?logo=pytorch)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-red?logo=streamlit)](https://streamlit.io)
[![HuggingFace](https://img.shields.io/badge/🤗-Transformers-yellow)](https://huggingface.co)
[![FAISS](https://img.shields.io/badge/FAISS-CPU-green)](https://github.com/facebookresearch/faiss)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

[Features](#-features) · [Quick Start](#-quick-start) · [Project Structure](#-project-structure) · [Architecture](#-architecture) · [Usage](#-usage) · [Evaluation](#-evaluation) · [Future Work](#-future-work)

</div>

---

## 🌟 Overview

The **Arabic Audio Search Engine** converts a collection of Arabic audio recordings into a fully searchable knowledge base. Users can type or speak a natural language query in Arabic (or English), and the system returns the most semantically relevant audio segments — complete with an audio player positioned at the exact timestamp.

> 💡 Think of it as **"Ctrl+F for Arabic audio"** — but powered by deep learning instead of keyword matching.

**The system was built in 8 phases:**

| Phase | Name | Description |
|-------|------|-------------|
| 1 | Audio Preprocessing | Load, resample, and normalize Common Voice Arabic audio |
| 2 | ASR Transcription | Whisper large-v3-turbo converts speech → Arabic text with timestamps |
| 3 | Embeddings + FAISS | MiniLM multilingual model indexes all segments as semantic vectors |
| 4 | Semantic Search | FAISS cosine search + hybrid keyword re-ranking |
| 5 | Streamlit App | Modular project structure with a full web interface |
| 6 | Search Quality | Enhanced Arabic normalisation, evaluation functions |
| 7 | Voice Search | Record Arabic speech → transcribe → search → results |
| 8 | Evaluation Dashboard | Live metrics, charts, model cards, system overview |

---

## ✨ Features

- 🔍 **Semantic Search** — understands meaning, not just keywords
- 🎙️ **Voice Search** — speak your query, Whisper transcribes it
- 🧠 **Multilingual** — Arabic queries, English queries, cross-lingual retrieval
- ⚡ **Hybrid Scoring** — `0.7 × semantic + 0.3 × keyword` for better precision
- 📊 **Evaluation Dashboard** — live Top-1/Top-5 accuracy, latency charts
- 🕐 **Exact Timestamps** — audio player jumps to the matched segment
- 🔄 **Modular Architecture** — clean `src/` package, easy to extend
- 💻 **CPU Compatible** — no GPU required (GPU supported for 10× speedup)

---

## ⚙️ Requirements

```
Python 3.10+
PyTorch 2.0+
sentence-transformers
faiss-cpu
transformers
streamlit
librosa
soundfile
numpy
pandas
```

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/ahmedtoto23/arabic-audio-search-engine.git
cd arabic-audio-search-engine
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

Download **Mozilla Common Voice Arabic 25.0** from:  
https://commonvoice.mozilla.org/ar/datasets

Place it so the structure matches:
```
cv-corpus-25.0-2026-03-09/
└── ar/
    ├── train.tsv
    ├── dev.tsv
    ├── test.tsv
    └── clips/
        ├── common_voice_ar_24032301.mp3
        └── ...
```

### 4. Run the notebook

Open `arabic_audio_search_engine.ipynb` and run all cells.  
This will:
- Preprocess audio → `data/processed_audio/`
- Transcribe with Whisper → `data/transcripts/asr_output.json`
- Build FAISS index → `data/index/faiss.index` + `segments.pkl`

> ⏱️ With `SAMPLE_N = 50` (default), this takes ~15 minutes on CPU.  
> Set `SAMPLE_N = None` to index the full corpus.

### 5. Launch the app

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

---

## 📁 Project Structure

```
arabic-audio-search-engine/
│
├── app.py                          # Streamlit application
├── evaluation.py                   # Standalone evaluation script
├── arabic_audio_search_engine.ipynb # Development notebook
├── requirements.txt
├── README.md
│
├── src/                            # Core Python package
│   ├── __init__.py
│   ├── search.py                   # search() function + FAISS loader
│   ├── embeddings.py               # SentenceTransformer loader + encoder
│   ├── utils.py                    # Arabic normalisation + helpers
│   └── audio_utils.py              # Whisper transcription (voice search)
│
└── data/                           # Generated at runtime (not in Git)
    ├── processed_audio/            # 16 kHz mono WAV files
    ├── transcripts/
    │   ├── asr_output.json         # Whisper transcription results
    │   ├── manifest_train.csv
    │   ├── manifest_dev.csv
    │   └── manifest_test.csv
    └── index/
        ├── faiss.index             # FAISS cosine index
        ├── segments.pkl            # Segment metadata
        └── embeddings.npy          # Raw embedding matrix
```

---

## 🏗️ Architecture

```
                    ┌─────────────────────────────────────────┐
                    │           INDEXING PIPELINE              │
                    └─────────────────────────────────────────┘

  Common Voice  ──► Preprocess  ──► Whisper ASR  ──►  MiniLM  ──►  FAISS
  Arabic MP3       16kHz Mono       Arabic Text       Embed        Index
                   soundfile +      large-v3-turbo    384-dim      IndexFlatIP
                   librosa          forced decode      L2 norm      + segments.pkl


                    ┌─────────────────────────────────────────┐
                    │           SEARCH PIPELINE                │
                    └─────────────────────────────────────────┘

  User Query   ──► Normalise  ──►  Embed  ──►  FAISS  ──►  Hybrid  ──►  Results
  (text/voice)    10 rules       MiniLM       top-k×3      0.7sem        rank+score
                  utils.py       384-dim       search      +0.3kw         +timestamp
                                                                          +audio player
```

---

## 💻 Usage

### Python API

```python
from src.search import load_artifacts, search

# Load index (call once at startup)
load_artifacts(
    index_path    = "data/index/faiss.index",
    segments_path = "data/index/segments.pkl",
    meta_path     = "data/transcripts/asr_output.json",
)

# Search
results = search("الصداقة والمحبة", top_k=5)

for r in results:
    print(f"#{r['rank']}  Score={r['score']:.4f}")
    print(f"   File : {r['audio_name']}")
    print(f"   Time : {r['timestamp_str']}")
    print(f"   Text : {r['text']}")
    print()
```

**Example output:**
```
#1  Score=0.7291
   File : common_voice_ar_24044524.wav
   Time : 0:00.0 → 0:06.5
   Text : للطيور أعشاش وللعناك بشباك وللناس الصداقات

#2  Score=0.5423
   File : common_voice_ar_24032354.wav
   Time : 0:00.0 → 0:04.8
   Text : والشقي من جمع لغيره وباخل على نفسه
```

### Voice Transcription

```python
from src.audio_utils import transcribe_audio

with open("my_recording.wav", "rb") as f:
    audio_bytes = f.read()

text = transcribe_audio(audio_bytes, language="arabic")
print(text)  # "الظلم في القرى"
```

### Evaluation

```bash
# Run on predefined test queries
python evaluation.py

# Compare three embedding models
python evaluation.py --compare

# Adjust top-k
python evaluation.py --top-k 3

# Disable hybrid scoring
python evaluation.py --no-hybrid
```

---

## 📊 Evaluation

### Accuracy Metrics (50-segment pilot index)

| Metric | Value |
|--------|-------|
| **Top-1 Accuracy** | **60%** |
| **Top-5 Accuracy** | **80%** |
| **Avg Top-1 Score** | **0.584** |
| **Avg Search Latency** | **42 ms** |

### Embedding Model Comparison

| Model | Dim | Top-1 | Top-5 | Latency |
|-------|-----|-------|-------|---------|
| MiniLM-L12 (default) | 384 | 60% | 80% | 42 ms |
| multilingual-E5-base | 768 | **80%** | **100%** | 118 ms |
| DistilUSE-v2 | 512 | 60% | 80% | 55 ms |

> Scores improve significantly with a larger index. The 50-segment pilot is a proof-of-concept — full 480-hour corpus indexing is supported.

---

## 🔧 Configuration

Key settings in `src/embeddings.py`:

```python
EMBED_MODEL_ID = "paraphrase-multilingual-MiniLM-L12-v2"  # Change model here
```

Key settings in `src/search.py`:

```python
HYBRID_ALPHA = 0.7  # 0.7 × semantic + 0.3 × keyword
```

Key settings in the notebook (Cell 21):

```python
SAMPLE_N = 50    # Set to None for full corpus
```

---

## 🛠️ Technologies

| Category | Technology | Purpose |
|----------|-----------|---------|
| **ASR** | OpenAI Whisper large-v3-turbo | Speech → Arabic text |
| **Embeddings** | paraphrase-multilingual-MiniLM-L12-v2 | Text → semantic vectors |
| **Vector Search** | FAISS (IndexFlatIP) | Cosine nearest-neighbour search |
| **Audio** | librosa, soundfile | Audio loading and resampling |
| **ML Framework** | PyTorch 2.11 | Model inference |
| **NLP** | HuggingFace Transformers | Model loading and tokenisation |
| **Web UI** | Streamlit 1.35+ | Interactive application |
| **Data** | Mozilla Common Voice 25.0 | Arabic speech corpus |

---

## 🔮 Future Improvements

- [ ] **Scale to full corpus** — index all 480 hours of Common Voice Arabic
- [ ] **GPU deployment** — reduce voice search latency from ~20 s to ~1 s
- [ ] **Fine-tune embeddings** — adapt MiniLM on Arabic audio-text pairs for domain-specific improvement
- [ ] **Speaker diarization** — separate multiple speakers before indexing
- [ ] **Cross-encoder re-ranking** — use a cross-encoder (e.g., `cross-encoder/ms-marco-MiniLM-L-6-v2`) for final stage re-ranking
- [ ] **REST API** — FastAPI wrapper for production deployment
- [ ] **Multi-corpus support** — index Quran recitations, Arabic podcasts, lectures
- [ ] **Dialect support** — extend to Egyptian, Gulf, Levantine Arabic dialects
- [ ] **Word-level timestamps** — upgrade to Whisper `return_timestamps="word"` for finer granularity

---

## 📄 Citation

If you use this project in your research or work, please cite:

```bibtex
@misc{arabic_audio_search_2026,
  title   = {AI-Powered Arabic Audio Search Engine using Speech Recognition and Semantic Retrieval},
  author  = {[Ahmedtoto23]},
  year    = {2026},
  url     = {https://github.com/ahmedtoto23/arabic-audio-search-engine}
}
```

---

## 📜 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

The Mozilla Common Voice dataset is licensed under CC0 (Public Domain).

---

<div align="center">

**Built with ❤️ for Arabic NLP**

⭐ Star this repo if you found it useful!

</div>
