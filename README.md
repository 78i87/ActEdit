# ActEdit -- Targeted Behavior Editing Tool for LLMs

ActEdit performs targeted editing of specific behavioral patterns in open-weight LLMs using activation probing with paired prompts, singular value decomposition (SVD) to identify directions, and norm-preserving orthogonal projection on the weights. Intended for research on model interpretability and representation engineering — pure linear algebra, no fine-tuning or training data involved.

## Requirements

- Python 3.10+
- CUDA-capable GPU (single-GPU optimized for 7B–72B models)
- ~24GB+ VRAM recommended for 7B models in 4-bit

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python app.py
```

Then open the Gradio interface in your browser (typically `http://127.0.0.1:7860`).

## How It Works

1. **Load Model** — Any Hugging Face causal LM (Llama, Qwen, Mistral, Gemma, Phi, etc.) with 4-bit/8-bit quantization via bitsandbytes.

2. **Probe Phase** — Collect hidden states from every transformer layer using forward hooks for Set A prompts (target behavior) and Set B prompts (contrasting behavior).

3. **SVD Analysis** — For each layer, compute the difference matrix (A − B), run SVD, and take the top singular vectors as the principal directions to edit.

4. **Projection / Editing** — Apply norm-preserving orthogonal projection to remove those directions from model weights (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj).

5. **Verification** — Perplexity on WikiText-2 and generation tests.

6. **Save** — Export edited model in `.safetensors` format.

## Modes

- **Basic**: 1 direction, simple projection
- **Advanced**: top 4 directions, norm-preserving, 1–2 refinement passes
- **Aggressive**: top 8 directions, norm-preserving, 2–3 refinement passes
