# neural-machine-translation-from-scratch
Implemented an encoder–decoder based neural machine translation system from scratch in PyTorch, including attention mechanisms and BLEU score evaluation.

Overview:

This project implements a Neural Machine Translation (NMT) system using an encoder–decoder architecture built from scratch in PyTorch, without relying on prebuilt sequence-to-sequence libraries.

It includes manual implementation of core components such as embedding layers, attention mechanism, and decoding strategy, along with evaluation using BLEU score.

Problem Statement:

Machine translation requires capturing:

Context across sequences
Long-range dependencies
Alignment between source and target languages

This project addresses these challenges by building a custom encoder–decoder architecture to translate text sequences from one language to another.

Architecture:
Encoder → Attention Mechanism → Decoder → Output Tokens
Key Components:
Custom Encoder
Embedding layer
Sequence modeling
Custom Decoder
Step-by-step token generation
Uses previous outputs as input
Attention Mechanism 
Aligns source and target sequences
Improves translation quality
Training Loop
Teacher forcing
Loss calculation over sequences
Inference
Auto-regressive decoding
Generates output tokens sequentially

Evaluation:
BLEU Score (Bilingual Evaluation Understudy) used to measure translation quality = ~21
Features:
End-to-end NMT system built from scratch
Manual implementation of encoder–decoder architecture
Custom training and inference pipeline
Sequence-to-sequence learning without high-level APIs
Evaluation using BLEU score

Project Structure:
├── src/
│   ├── config.py
│   ├── train.py
│   ├── dataset.py
│   └── model.py
├── data/
├── notebooks/
├── requirements.txt
└── README.md

Tech Stack:
Python
PyTorch
NumPy
NLTK / SacreBLEU (for BLEU score)

▶️ How to Run:
git clone <repo-url>
cd neural-machine-translation-from-scratch

pip install -r requirements.txt

# Train model and inference model
python src/train.py

Note on Data:

Dataset used for training is not included due to size/constraints.
The pipeline is designed to work with any parallel text dataset.
