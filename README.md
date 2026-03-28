# 🎯 IntentForge — Conversational Intent Classification System

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![License](https://img.shields.io/badge/License-MIT-green)
![NLP](https://img.shields.io/badge/NLP-Conversational--AI-red)

> **Fusion: NLP + Conversational AI + Few-Shot Learning**

Advanced hierarchical intent classification with slot filling, multi-turn context tracking, few-shot learning for new intents, and out-of-domain detection. Designed for production chatbot systems.

## ✨ Features

- **Hierarchical Intents** — Domain → Intent → Sub-intent classification
- **Slot Filling** — Extract named slots (dates, amounts, entities, etc.)
- **Context Tracking** — Multi-turn conversation state management
- **Few-Shot Learning** — Add new intents with 5-10 examples
- **Out-of-Domain Detection** — Identify unsupported requests
- **Multi-language** — Intent classification in 20+ languages
- **Active Learning** — Auto-identify low-confidence samples for labeling
- **A/B Testing** — Compare model versions in production

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python -m src.main classify "Book a flight from NYC to London next Friday"
python -m src.main train --data intents.json --model distilbert
python -m src.main serve --port 8003
```

## 📦 Structure

```
IntentForge/
├── src/
│   ├── main.py
│   ├── classification/
│   │   ├── intent_classifier.py    # Hierarchical intent classification
│   │   ├── slot_filler.py         # Named slot extraction
│   │   ├── few_shot.py            # Few-shot intent learning
│   │   └── ood_detector.py        # Out-of-domain detection
│   ├── context/
│   │   ├── dialogue_state.py      # Multi-turn state tracking
│   │   └── context_manager.py     # Conversation context
│   ├── training/
│   │   ├── trainer.py             # Model training pipeline
│   │   └── active_learning.py     # Sample selection for labeling
│   └── api/
│       └── server.py
├── requirements.txt
└── LICENSE
```
