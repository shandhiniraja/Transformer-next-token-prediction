# Development of a Transformer-Based Next-Token Prediction Model Using Basic Self-Attention

A mini **GPT-style language model** written from scratch in PyTorch. It reads a piece of text and predicts the
next word (token), then keeps going autoregressively to generate more text. Self-attention, causal masking,
positional encoding, layer normalisation and the feed-forward network are all implemented with plain tensor
operations. No pretrained models, and no `nn.Transformer` or `nn.MultiheadAttention`.
It trains on a normal CPU (no GPU needed) and comes with a Streamlit web app.

---

## 1. Problem statement
Language models assign a probability to the next token given the previous ones:
`P(w_t | w_1, ..., w_{t-1})`. Early sequence models (RNNs) process text one step at a time and struggle with long
dependencies. The Transformer replaces recurrence with **self-attention**, which lets every token look directly at
all earlier tokens. This project builds the smallest realistic version of that idea to show how it works.

## 2. Objectives
1. Prepare a text corpus: clean, tokenize, build a vocabulary, convert to IDs, create input/target windows, split train/test.
2. Implement a decoder-only Transformer step by step, with self-attention written from scratch.
3. Train with next-token prediction using `CrossEntropyLoss` and the `Adam` optimiser; track loss and accuracy.
4. Generate text autoregressively with temperature sampling.
5. Provide an interactive Streamlit interface and clear documentation.

## 3. Project structure
```
transformer-next-token-prediction/
├── app.py            # Streamlit web application
├── train.py          # training loop, evaluation, plots, checkpointing
├── model.py          # Transformer (embeddings, attention, FFN, blocks, MiniGPT)
├── tokenizer.py      # cleaning, word-level tokenizer, vocabulary
├── dataset.py        # data pipeline: IDs, sliding windows, train/test split
├── generate.py       # next-token prediction and text generation (also a CLI)
├── requirements.txt
├── data/             # tiny_shakespeare.txt (public-domain corpus)
├── models/           # mini_gpt.pt (trained weights), vocab.json
├── outputs/          # loss curves, metrics.json, training_history.csv, dataset_info.json
└── utils/            # helpers (paths, seed), plotting, optional data downloader
```

## 4. Workflow
```
raw text -> clean -> tokenize -> vocabulary -> token IDs -> sliding windows (x, y = x shifted by 1)
         -> train/test split -> Transformer -> logits -> CrossEntropyLoss -> Adam update
```
At inference: prompt -> IDs -> model -> logits of the last position -> temperature -> softmax -> sample -> append -> repeat.

## 5. Architecture
| Step | Component | Where |
|---|---|---|
| 1 | Token embedding: ID -> vector of size `d_model` | `MiniGPT.token_emb` |
| 2 | Sinusoidal positional encoding added to the embeddings | `PositionalEncoding` |
| 3 | Query / Key / Value projections | `CausalSelfAttention.w_q/w_k/w_v` |
| 4 | Scaled dot-product attention (multi-head) | `CausalSelfAttention.forward` |
| 5 | Causal mask (lower-triangular) | `causal_mask` buffer |
| 6 | Feed-forward network: Linear -> GELU -> Linear | `FeedForward` |
| 7 | Residual connections around attention and FFN | `TransformerBlock.forward` |
| 8 | Layer normalisation (pre-LN, GPT-2 style) | `TransformerBlock`, `ln_f` |
| 9 | Linear output layer to vocabulary size (weights tied to the embedding) | `MiniGPT.lm_head` |
| 10 | Softmax -> next-token probabilities | loss / `next_token_probs` |

**Default configuration:** vocabulary 5,000 · d_model 128 · 4 heads · 3 layers · FFN 512 · context 64 tokens ·
dropout 0.1 · **1,233,920 parameters** (about 5 MB on disk).

## 6. Self-attention: the mathematics
Let `X ∈ R^(T×d)` be the matrix of T token vectors. Learnable matrices project them:

```
Q = X·W_Q      K = X·W_K      V = X·W_V
```

Every token's query is compared with every token's key (dot product), scaled, masked and normalised:

```
scores   = Q·Kᵀ / sqrt(d_k)
scores_ij = -inf   if j > i            (causal mask: no peeking at the future)
A        = softmax(scores)             (each row sums to 1)
Output   = A·V
```

- **Why divide by √d_k?** Dot products grow with the dimension. Without scaling, softmax saturates and gradients vanish.
- **Why the mask?** Position *i* is trained to predict token *i+1*. If it could see token *i+1* it would simply copy it.
- **Multi-head:** the vector is split into 4 heads of size 32. Each head learns a different attention pattern, then the heads are concatenated and mixed by an output matrix `W_O`.
- **Positional encoding:** `PE(pos,2i)=sin(pos/10000^(2i/d))`, `PE(pos,2i+1)=cos(pos/10000^(2i/d))`. Attention itself ignores word order, so position information is added explicitly.
- **Loss:** `L = -(1/N) Σ log P(correct next token)` (cross-entropy). Perplexity = `exp(L)`.

## 7. Dataset
* **Tiny Shakespeare** (about 1.1 MB, public domain, included in `data/`).
* Cleaning: lower-casing, line-ending normalisation, line breaks replaced by a `<nl>` token.
* Tokenisation: words and individual punctuation marks (regex). Vocabulary: the 5,000 most frequent tokens plus `<pad>`, `<unk>`, `<nl>`.
* 285,478 tokens in total, 12,544 distinct. 3.3% of tokens are out of vocabulary and become `<unk>`.
* Windows of 64 tokens (stride 32 for training). **Split:** first 90% of the token stream for training (8,028 windows), last 10% for testing (446 windows).
  The split is chronological, so overlapping windows never leak between sets.
* **Use your own text:** put a `.txt` file in `data/` and run `python train.py --data data/yourfile.txt`.

## 8. Installation (Windows, no GPU needed)
Install Python 3.9+ from python.org (tick *Add Python to PATH*), then open **Command Prompt** or **PowerShell** in the project folder:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
(macOS/Linux: `source venv/bin/activate`.)
If PyTorch is slow to install, the CPU-only build is smaller: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## 9. Execution commands
| Task | Command |
|---|---|
| Train (about 5 epochs; 8 min on one CPU core, faster on a laptop) | `python train.py` |
| Train with custom settings | `python train.py --epochs 10 --d_model 192 --n_layers 4` |
| Resume an interrupted run | `python train.py --resume` (use the same settings) |
| Generate from the command line | `python generate.py --prompt "my lord, the king is" --tokens 30 --temperature 0.8` |
| Launch the web app | `streamlit run app.py` |
| Self-tests | `python tokenizer.py`, `python dataset.py`, `python model.py` |

A trained model is already included in `models/`, so you can run the app immediately.
Retraining overwrites it.

## 10. Sample input and output
Command: `python generate.py --prompt "my lord, the king is" --tokens 30 --temperature 0.8 --seed 7`

```
Top-5 next-token predictions:
           'the'    5.3%
           'not'    4.8%
            'my'    4.3%
             'a'    3.0%
            'it'    2.6%

--- Generated text ---
my lord, the king is dead;
let you call thee for my brother:
we will keep it.
leontes:
i cannot see the duke of york
of
```
The model captures Shakespearean vocabulary, character names, line breaks and punctuation, but the sentences are
often not meaningful. That is expected for a 1.2M-parameter model trained for minutes on 1 MB of text.

## 11. Results
Measured on the held-out 10% of the corpus with the best epoch (epoch 4 of 5):

| Metric | Value |
|---|---|
| Test cross-entropy loss | 4.662 |
| Perplexity | 105.9 (random guessing over 5,000 tokens is 5,000) |
| Top-1 next-token accuracy | 24.4% |
| Top-5 next-token accuracy | 42.6% |
| Training time | about 8 minutes (one CPU core) |

Plots are in `outputs/`: `training_curves.png` (loss and accuracy) and `loss_curve.png`.
The training curves show validation loss flattening after about epoch 4 while training loss continues to fall, an early sign of overfitting.

## 12. Limitations
* **Tiny data and model:** 1 MB of text cannot teach grammar or meaning, so output is stylistically plausible but frequently incoherent.
* **Word-level vocabulary:** rare words become `<unk>` (3.3% of tokens), and the model cannot form words it has never seen. Subword tokenisation (BPE) would fix this.
* **Short context:** 64 tokens only. Anything earlier is forgotten.
* **Overfitting:** with a corpus this small, validation loss stops improving after a few epochs.
* **Accuracy is a harsh metric:** many continuations are valid, so a top-1 accuracy of about 24% is normal for open-ended language.
* **Sinusoidal positions with a hard cap:** the model cannot use a longer context than it was trained on.

## 13. Future enhancements
* Byte-pair-encoding tokenizer; larger corpora (WikiText-2, TinyStories) and a bigger model on a GPU.
* Learned or rotary positional embeddings; KV-cache for faster generation.
* Nucleus (top-p) sampling and beam search; repetition penalty.
* Attention visualisation for all heads and layers (the app already shows layer 3, head 1).
* Experiment tracking, hyper-parameter search (scikit-learn utilities), perplexity comparison across model sizes.
* Fine-tuning on a custom domain (song lyrics, code, your own writing).

## 14. Troubleshooting
* *"No trained model found"*: run `python train.py`.
* *`ModuleNotFoundError`*: activate the virtual environment and run `pip install -r requirements.txt`.
* *Training too slow*: use `--d_model 64 --n_layers 2 --epochs 3` or `--max_minutes 5`.
* *Streamlit does not open*: browse to http://localhost:8501.

## References
Vaswani et al., *Attention Is All You Need* (2017) · Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2, 2019) · Karpathy's *Tiny Shakespeare* dataset and *nanoGPT* for inspiration.
