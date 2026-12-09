"""Streamlit web app for the mini GPT next-token predictor.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import html
import json

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import torch

from generate import generate, load_model_and_tokenizer, predict_next_tokens
from utils.helpers import OUTPUTS_DIR, count_parameters
from utils.plotting import make_training_figure

st.set_page_config(page_title="Mini GPT - Next Token Prediction", page_icon="🧠", layout="wide")

EXAMPLES = [
    "First Citizen: Before we proceed",
    "to be or not to be",
    "my lord, the king is",
    "romeo: o, she doth teach the torches",
    "what light through yonder window",
]

st.markdown(
    """
    <style>
    .hero {padding: 1.6rem 2rem; border-radius: 16px; color: white;
           background: linear-gradient(120deg, #6C63FF 0%, #FF6584 100%); margin-bottom: 1rem;}
    .hero h1 {margin: 0; font-size: 2rem;}
    .hero p {margin: .4rem 0 0 0; opacity: .95;}
    .out-box {padding: 1rem 1.2rem; border-radius: 12px; border: 1px solid rgba(128,128,128,.35);
              background: rgba(108,99,255,.08); white-space: pre-wrap; font-size: 1.05rem; line-height: 1.6;}
    .token-pill {display: inline-block; padding: .35rem .9rem; border-radius: 999px; background: #6C63FF;
                 color: white; font-weight: 600; font-size: 1.2rem;}
    </style>
    <div class="hero">
      <h1>🧠 Mini GPT: Transformer Next-Token Prediction</h1>
      <p>A GPT-style language model built from scratch with basic causal self-attention in PyTorch,
         trained on Shakespeare and running on a plain CPU.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading model ...")
def get_model():
    return load_model_and_tokenizer(device=torch.device("cpu"))


def read_json(name: str) -> dict | None:
    path = OUTPUTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


try:
    model, tokenizer, ckpt = get_model()
except FileNotFoundError as err:
    st.error(f"{err}\n\nOpen a terminal in the project folder and run:  `python train.py`")
    st.stop()
except Exception as err:  # noqa: BLE001
    st.error(f"Could not load the model: {err}")
    st.stop()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Generation settings")
    n_tokens = st.slider("Number of tokens to generate", 5, 150, 40, step=5)
    temperature = st.slider("Temperature", 0.1, 1.8, 0.8, step=0.05,
                            help="Low = safe and repetitive, high = surprising and random.")
    top_k = st.slider("Top-k (0 = off)", 0, 100, 40, help="Sample only from the k most likely tokens.")
    seed_text = st.text_input("Random seed (optional)", "", help="Same seed + same settings = same output.")
    st.divider()
    st.caption(f"Parameters: {count_parameters(model):,}  \nVocabulary: {tokenizer.vocab_size:,} tokens  \n"
               f"Context window: {model.cfg.block_size} tokens")

tab_gen, tab_arch, tab_train, tab_vocab = st.tabs(["✨ Generate", "🏗️ Architecture", "📈 Training", "📚 Vocabulary"])

# --------------------------------------------------------------- generate
with tab_gen:
    if "prompt" not in st.session_state:
        st.session_state["prompt"] = EXAMPLES[0]

    def set_prompt(text: str) -> None:
        st.session_state["prompt"] = text

    st.subheader("Example prompts")
    cols = st.columns(len(EXAMPLES))
    for col, example in zip(cols, EXAMPLES):
        col.button(example, key=f"ex_{example}", on_click=set_prompt, args=(example,))

    prompt = st.text_area("Your starting text", key="prompt", height=100)
    go = st.button("🚀 Generate", type="primary")

    if go:
        seed = int(seed_text) if seed_text.strip().lstrip("-").isdigit() else None
        try:
            with st.spinner("Generating ..."):
                preds = predict_next_tokens(model, tokenizer, prompt, top_k=5)
                result = generate(model, tokenizer, prompt, n_tokens, temperature, top_k or None, seed)
        except ValueError as err:
            st.warning(str(err))
        else:
            left, right = st.columns([1, 2])
            with left:
                st.markdown("#### Predicted next token")
                best_token, best_p = preds[0]
                shown = "↵" if best_token == "<nl>" else best_token
                st.markdown(f'<span class="token-pill">{shown}</span> &nbsp; {best_p*100:.1f}%', unsafe_allow_html=True)
                st.markdown("**Top-5 candidates**")
                df = pd.DataFrame(preds, columns=["token", "probability"]).set_index("token")
                st.bar_chart(df)
            with right:
                st.markdown("#### Generated text")
                st.markdown(f'<div class="out-box">{html.escape(result["full_text"])}</div>', unsafe_allow_html=True)
                st.caption(f"{n_tokens} tokens generated · temperature {temperature} · top-k {top_k or 'off'}")

            with st.expander("🔍 Peek inside: attention weights of the last layer (head 1)"):
                ids = torch.tensor([tokenizer.encode(prompt)[-24:]])
                with torch.no_grad():
                    _, _, maps = model(ids, return_attention=True)
                attn = maps[-1][0, 0].numpy()
                labels = [tokenizer.id_to_token[i] for i in ids[0].tolist()]
                fig, ax = plt.subplots(figsize=(6, 5))
                ax.imshow(attn, cmap="magma")
                ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
                ax.set_yticks(range(len(labels)), labels, fontsize=7)
                ax.set_xlabel("attended-to token (key)")
                ax.set_ylabel("current token (query)")
                st.pyplot(fig)
                plt.close(fig)
                st.caption("Each row shows where a token 'looks'. The empty upper triangle is the causal mask.")

# ----------------------------------------------------------- architecture
with tab_arch:
    cfg = model.cfg
    st.subheader("How the model works")
    st.markdown(
        f"""
**Pipeline:** text → tokens → IDs → **token embedding** + **positional encoding** →
{cfg.n_layers} × **Transformer block** → LayerNorm → **linear layer** → **softmax** → next-token probabilities.

Each Transformer block contains:
1. **LayerNorm → causal multi-head self-attention → residual connection**
2. **LayerNorm → feed-forward network (Linear-GELU-Linear) → residual connection**

**Scaled dot-product attention:**  `Attention(Q,K,V) = softmax(Q·Kᵀ / √d_k + mask) · V`

- **Q (query):** what this token is looking for
- **K (key):** what each token offers
- **V (value):** the information that is passed on
- **Causal mask:** hides future tokens, so the model only learns from the past
        """
    )
    st.table(pd.DataFrame({
        "Setting": ["Vocabulary size", "Embedding size (d_model)", "Attention heads", "Head size", "Layers",
                    "Feed-forward size", "Context length", "Dropout", "Trainable parameters"],
        "Value": [cfg.vocab_size, cfg.d_model, cfg.n_heads, cfg.d_model // cfg.n_heads, cfg.n_layers, cfg.d_ff,
                  cfg.block_size, cfg.dropout, f"{count_parameters(model):,}"],
    }).astype(str).set_index("Setting"))

# --------------------------------------------------------------- training
with tab_train:
    st.subheader("Training performance")
    metrics, hist_path = read_json("metrics.json"), OUTPUTS_DIR / "training_history.csv"
    if metrics:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test loss", f"{metrics['test_loss']:.3f}")
        c2.metric("Perplexity", f"{metrics['test_perplexity']:.1f}")
        c3.metric("Top-1 accuracy", f"{metrics['test_accuracy']*100:.1f}%")
        c4.metric("Top-5 accuracy", f"{metrics['test_top5_accuracy']*100:.1f}%")
    if hist_path.exists():
        history = pd.read_csv(hist_path)
        fig = make_training_figure(history)
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(history.round(4))
    else:
        st.info("No training history found. Run `python train.py` to create it.")

# ------------------------------------------------------------- vocabulary
with tab_vocab:
    st.subheader("Dataset and vocabulary statistics")
    info = read_json("dataset_info.json")
    if info:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total tokens", f"{info['total_tokens']:,}")
        c2.metric("Vocabulary size", f"{info['vocab_size']:,}")
        c3.metric("Unique words in corpus", f"{info['unique_tokens_in_corpus']:,}")
        c4.metric("Unknown-token rate", f"{info['unk_rate']*100:.1f}%")
        st.caption(f"Corpus: {info['data_file']} · train windows {info['train_windows']:,} · "
                   f"validation windows {info['val_windows']:,}")
    vocab_df = pd.DataFrame({"id": range(tokenizer.vocab_size),
                             "token": [tokenizer.id_to_token[i] for i in range(tokenizer.vocab_size)]})
    st.markdown("Tokens are ordered by frequency, so low IDs are the most common words.")
    query = st.text_input("Search the vocabulary", "")
    shown = vocab_df[vocab_df["token"].str.contains(query, case=False, regex=False)] if query else vocab_df
    st.dataframe(shown.head(300), hide_index=True)
