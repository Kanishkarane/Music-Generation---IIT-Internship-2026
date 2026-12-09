# 🎶 Carnatic Music Generation using Transformers & RLHF

An AI-powered Carnatic music generation system that combines **Transformer-based sequence modelling with Reinforcement Learning from Human Feedback (RLHF)** to generate and refine musical phrases.

The project explores how generative AI can learn musical note sequences, produce audio compositions, and incorporate human preferences to improve the quality of generated music.

##  Project Overview

Traditional generative music models primarily learn patterns from training data. However, generating musically coherent phrases does not necessarily mean generating phrases that listeners prefer.

This project introduces a human-feedback-driven approach:

1. Generate Carnatic musical phrases using a custom GPT-style Transformer.
2. Convert generated note sequences into audio using individual note recordings.
3. Collect human preferences through pairwise audio comparisons.
4. Convert preference data into reward-training samples.
5. Use a reward model and REINFORCE-based optimization with a KL-divergence penalty to refine the generator.
6. Compare the original model against the RLHF-refined model.

##  System Architecture

### 1. Musical Dataset & Tokenization
- Represent Carnatic musical notes and note combinations as discrete tokens.
- Define a transition graph to capture allowed musical progressions.
- Generate an initial corpus of 3,000 synthetic musical phrases using random walks over the transition graph.
- Implement a custom tokenizer with special tokens: `<PAD>`, `<BOS>`, and `<EOS>`.
- Prepare sequences using padding and autoregressive input-target pairs.

### 2. Transformer-Based Music Generation
Build a lightweight GPT-style architecture using PyTorch.

**Architecture:**
- Token embeddings
- Positional embeddings
- Causal self-attention
- Feed-forward neural networks
- Residual connections and layer normalization
- Linear output projection

**Configuration:**
- Embedding dimension: 64
- Transformer layers: 4
- Attention heads: 4 (configured in the model)
- Batch size: 32
- Training epochs: 250
- Optimizer: Adam
- Learning rate: 0.001

The model learns to predict the next musical token based on previously generated tokens.

### 3. Audio Generation
- Use individual Carnatic note recordings in `.m4a` format.
- Extract missing individual notes from existing phrase recordings using Pydub.
- Map generated token sequences to corresponding audio segments.
- Concatenate audio segments to produce complete musical phrases.
- Use temperature-based sampling to control generation diversity.

### 4. Human Feedback Collection
Develop an interactive **Gradio-based Raga Phrase Comparator**.

- Generate two musical phrases.
- Render both phrases as audio.
- Allow listeners to select the preferred composition.
- Include a skip option for similar or ambiguous comparisons.
- Store pairwise preferences and timestamps in `rlhf_feedback.json`.

This creates a dataset of human preference comparisons.

### 5. Reward Modelling & RLHF
Use a Transformer-based reward model to assign scalar scores to musical phrases.

The preference data is converted into positive and negative training samples:
- Preferred phrase → 1.0
- Less preferred phrase → 0.0
- Skipped comparisons → excluded

The generator is subsequently refined using **REINFORCE with a KL-divergence penalty**.

The optimization incorporates:
- Reward-based policy optimization
- Moving-average reward baseline
- Entropy regularization for exploration
- KL-divergence penalty to prevent excessive deviation from the original model
- Gradient clipping for training stability

### 6. Model Evaluation
Compare the base Transformer against the RLHF-refined model.

- Generate phrases using identical starting tokens.
- Convert both outputs into audio.
- Calculate reward-model scores.
- Compare generated musical sequences and audio outputs.
- Monitor reward scores and phrase diversity to identify potential model collapse.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| Architecture | GPT-style Transformer, Self-Attention |
| Reinforcement Learning | REINFORCE, KL Regularization |
| Human Feedback | RLHF, Pairwise Preference Collection |
| Audio Processing | Pydub, FFmpeg |
| Interactive Interface | Gradio |
| Environment | Google Colab |

## 📁 Project Structure

```text
Music-Generation/
│
├── Music_Generation.ipynb
├── base_model.pt
├── rlhf_model.pt
├── rlhf_feedback.json
│
├── audio_files/
│   ├── S.m4a
│   ├── R.m4a
│   ├── G.m4a
│   └── ...
│
└── README.md
```

*The audio files and model checkpoints are generated or supplied separately; they are not embedded in the notebook.*

## Getting Started

The notebook is designed to run in Google Colab.

**1. Open the notebook**

Upload `Music_Generation.ipynb` to Google Colab.

**2. Install dependencies**

```bash
!pip install torch pydub gradio
!apt-get install -y ffmpeg
```

**3. Upload audio assets**

Upload a ZIP containing the required `.m4a` note and phrase recordings when prompted.

**4. Execute the notebook**

Run the notebook cells in sequence to:
- Prepare the musical corpus.
- Train the base Transformer.
- Generate musical phrases.
- Launch the Gradio feedback interface.
- Prepare preference data and refine the model.
- Compare base and RLHF-generated audio.

**5. Save model checkpoints**

The notebook supports saving model checkpoints, feedback data, and generated audio to Google Drive.

##  Future Improvements

- Expand the Carnatic music dataset with more diverse compositions and ragas.
- Incorporate raga-specific constraints into the generation process.
- Improve reward modelling using larger human preference datasets.
- Explore more advanced policy optimization methods.
- Introduce musical structure and rhythm-aware generation.
- Evaluate generated compositions using both listener preferences and music-theoretic metrics.

##  Objective

Explore the intersection of **Generative AI, Deep Learning, Music Generation, and Reinforcement Learning from Human Feedback** to develop musical generation systems that learn not only to produce sequences but also to adapt to human preferences.
