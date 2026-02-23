"""
ActEdit -- Targeted Behavior Editing Tool for LLMs.

Gradio UI with 3 tabs: Editor, Test, About.
"""

from __future__ import annotations

import logging
import os
import tempfile
import gradio as gr

from actedit.analysis import run_svd_per_layer
from actedit.editor import run_full_edit
from actedit.export import export_to_zip
from actedit.model_manager import ModelManager, estimate_vram_gb, get_transformer_layers
from actedit.presets import get_preset, list_presets
from actedit.probe import probe_model
from actedit.verify import compute_perplexity, get_wikitext_tokens, run_verification

if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
LOGGER = logging.getLogger(__name__)


def _new_session_state() -> dict:
    """Create a fresh per-session state container."""
    return {
        "manager": None,
        "edited_model": None,
        "original_model": None,
        "singular_values": None,
    }


def _parse_prompts(text: str) -> list[str]:
    """Parse prompts from text area (one per line, skip empty)."""
    return [line.strip() for line in text.strip().split("\n") if line.strip()]


def _run_pipeline(
    model_id: str,
    quantization: str,
    mode: str,
    prompts_a_text: str,
    prompts_b_text: str,
    layer_start: int,
    layer_end: int,
    session_state: dict | None,
    raise_on_error: bool = False,
    progress=gr.Progress(track_tqdm=True),
) -> tuple[str, str | None, dict]:
    """Run the full ActEdit pipeline: Load -> Probe -> SVD -> Project -> Verify -> Save."""
    state = session_state or _new_session_state()
    # Ensure each run starts from a clean state and does not leak stale handles.
    state.update(_new_session_state())
    try:
        # Step 1: Load
        def log(msg: str):
            LOGGER.info(msg)
            progress(0, desc=msg)

        log("Loading model...")
        manager = ModelManager(model_id, quantization, progress_callback=log)
        model, tokenizer = manager.load()
        state["manager"] = manager
        state["edited_model"] = model

        prompts_a = _parse_prompts(prompts_a_text)
        prompts_b = _parse_prompts(prompts_b_text)
        if not prompts_a or not prompts_b:
            return "Error: Provide at least one prompt in each Set A and Set B.", None, state
        if len(prompts_a) != len(prompts_b):
            return (
                f"Error: Set A and Set B must have the same number of prompts ({len(prompts_a)} vs {len(prompts_b)}).",
                None,
                state,
            )

        # Step 2: Probe
        log("Probing Set A...")
        activations_a, activations_b = probe_model(
            model,
            tokenizer,
            prompts_a,
            prompts_b,
            input_device=manager.input_device,
            progress_callback=log,
        )

        # Step 3: SVD
        log("Running SVD analysis...")
        config = {"basic": 1, "advanced": 4, "aggressive": 8}[mode]
        directions, singular_values = run_svd_per_layer(
            activations_a, activations_b, top_k=config, progress_callback=log
        )
        state["singular_values"] = singular_values

        # Verification cache is shared across before/after checks.
        log("Loading verification dataset once...")
        cached_input_ids = get_wikitext_tokens(tokenizer, max_tokens=512)
        log("Computing perplexity (before edit)...")
        ppl_before = compute_perplexity(
            model,
            tokenizer,
            input_device=manager.input_device,
            cached_input_ids=cached_input_ids,
            progress_callback=log,
        )

        # Step 4: Project
        log("Applying edits...")
        n_layers = len(get_transformer_layers(model))
        end = int(layer_end) if layer_end >= 0 else n_layers - 1
        layer_range = (int(layer_start), end) if layer_start <= end else None
        run_full_edit(
            model,
            directions,
            mode=mode,
            layer_range=layer_range,
            progress_callback=log,
        )

        # Step 5: Verify
        log("Computing perplexity (after edit)...")
        ppl_after, generations = run_verification(
            model,
            tokenizer,
            input_device=manager.input_device,
            cached_input_ids=cached_input_ids,
            progress_callback=log,
        )

        # Step 6: Save
        log("Saving model...")
        zip_path = os.path.join(tempfile.gettempdir(), f"actedit_{os.getpid()}.zip")
        export_to_zip(model, tokenizer, zip_path, progress_callback=log)

        # Build results string
        sv_summary = []
        for layer_idx, sv in singular_values.items():
            sv_summary.append(f"  Layer {layer_idx}: top SV = {sv[0].item():.4f}")

        gen_text = "\n\n".join(
            [f"**Prompt:** {p}\n**Generation:** {g}" for p, g in generations[:3]]
        )

        result = f"""## Pipeline Complete

### Singular Value Summary (top per layer)
{chr(10).join(sv_summary[:5])}
...

### Perplexity (WikiText-2)
- Before edit: {ppl_before:.2f}
- After edit: {ppl_after:.2f}

### Sample Generations (after edit)
{gen_text}

### Export
Model saved. Use the **Download** button below to get the edited weights.
"""
        return result, zip_path, state

    except Exception as e:
        import traceback
        LOGGER.exception("Pipeline failed")
        state.update(_new_session_state())
        if raise_on_error:
            raise
        return f"**Error:** {str(e)}\n\n```\n{traceback.format_exc()}\n```", None, state


def _load_preset(preset_name: str) -> tuple[str, str]:
    """Load preset prompts into Set A and Set B text areas."""
    a, b = get_preset(preset_name)
    return "\n".join(a), "\n".join(b)


def _generate_edited(
    prompt: str,
    temperature: float,
    max_tokens: int,
    top_p: float,
    session_state: dict | None,
) -> str:
    """Generate using edited model."""
    from actedit.verify import generate
    state = session_state or {}
    if state.get("manager") is None or state.get("edited_model") is None:
        return "Load and run the pipeline first in the Editor tab."
    manager = state["manager"]
    return generate(
        state["edited_model"],
        manager.tokenizer,
        prompt,
        max_new_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        input_device=manager.input_device,
    )


def _estimate_vram(model_id: str, quantization: str) -> str:
    """Estimate VRAM usage."""
    try:
        gb = estimate_vram_gb(model_id, quantization)
        return f"Estimated VRAM: ~{gb} GB"
    except Exception as e:
        return f"Could not estimate: {e}"


def build_ui():
    """Build the Gradio interface."""
    with gr.Blocks(
        title="ActEdit - Targeted Behavior Editing",
        theme=gr.themes.Base(primary_hue="slate", secondary_hue="gray"),
        css="""
        .gradio-container { max-width: 1200px !important; }
        """,
    ) as app:
        gr.Markdown("# ActEdit — Targeted Behavior Editing Tool for LLMs")
        session_state = gr.State(_new_session_state())

        with gr.Tabs():
            # --- Editor Tab ---
            with gr.Tab("Editor"):
                with gr.Row():
                    with gr.Column(scale=1):
                        model_id = gr.Textbox(
                            label="Model ID (Hugging Face repo)",
                            placeholder="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                            value="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                        )
                        with gr.Row():
                            quantization = gr.Dropdown(
                                choices=["4bit", "8bit", "fp16"],
                                value="4bit",
                                label="Quantization",
                            )
                            mode = gr.Radio(
                                choices=["basic", "advanced", "aggressive"],
                                value="advanced",
                                label="Edit Mode",
                            )
                        vram_label = gr.Markdown("")
                        model_id.change(
                            _estimate_vram,
                            [model_id, quantization],
                            vram_label,
                        )
                        quantization.change(
                            _estimate_vram,
                            [model_id, quantization],
                            vram_label,
                        )

                        preset_dd = gr.Dropdown(
                            choices=list_presets(),
                            value="sycophancy",
                            label="Preset",
                        )
                        load_preset_btn = gr.Button("Load Preset")
                        prompts_a = gr.Textbox(
                            label="Set A prompts (target behavior to edit)",
                            placeholder="One prompt per line...",
                            lines=8,
                        )
                        prompts_b = gr.Textbox(
                            label="Set B prompts (contrasting behavior)",
                            placeholder="One prompt per line...",
                            lines=8,
                        )
                        load_preset_btn.click(
                            _load_preset,
                            [preset_dd],
                            [prompts_a, prompts_b],
                        )

                        with gr.Row():
                            layer_start = gr.Number(value=0, label="Layer start", precision=0)
                            layer_end = gr.Number(value=-1, label="Layer end (-1 = all)", precision=0)

                        run_btn = gr.Button("Analyze & Edit Model", variant="primary")

                    with gr.Column(scale=1):
                        results = gr.Markdown("")
                        download_btn = gr.File(label="Download edited model (zip)")

                run_btn.click(
                    _run_pipeline,
                    inputs=[
                        model_id,
                        quantization,
                        mode,
                        prompts_a,
                        prompts_b,
                        layer_start,
                        layer_end,
                        session_state,
                    ],
                    outputs=[results, download_btn, session_state],
                )

            # --- Test Tab ---
            with gr.Tab("Test"):
                gr.Markdown("Test the edited model with custom prompts. Run the pipeline in the Editor tab first.")
                with gr.Row():
                    with gr.Column():
                        chat_edited = gr.Chatbot(label="Edited Model", height=400)
                with gr.Row():
                    test_input = gr.Textbox(
                        label="Prompt",
                        placeholder="Enter a prompt to test...",
                        lines=2,
                    )
                with gr.Row():
                    temp_slider = gr.Slider(0.1, 1.5, value=0.7, label="Temperature")
                    max_tok = gr.Number(value=128, label="Max tokens", precision=0)
                    top_p_slider = gr.Slider(0.1, 1.0, value=1.0, label="Top-p")
                test_btn = gr.Button("Generate")

                def _run_test(user_msg, temp, max_t, top_p, hist, state):
                    out = _generate_edited(user_msg, temp, max_t, top_p, state)
                    return (hist or []) + [(user_msg, out)]

                test_btn.click(
                    _run_test,
                    [test_input, temp_slider, max_tok, top_p_slider, chat_edited, session_state],
                    [chat_edited],
                )

            # --- About Tab ---
            with gr.Tab("About"):
                gr.Markdown("""
ActEdit identifies latent directions associated with a chosen behavioral pattern via paired activation probing and SVD, then removes them from the model weights using orthogonal projection. The process preserves model norm and general capabilities.

**Intended for research on fine-grained behavior editing in transformers.**

### Method
1. **Probe**: Collect hidden states from every transformer layer for two prompt sets (Set A = target behavior, Set B = contrasting).
2. **SVD**: For each layer, compute difference matrix (A − B), run SVD, take top-k right singular vectors.
3. **Edit**: Apply norm-preserving orthogonal projection to remove those directions from q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj.
4. **Verify**: Perplexity on WikiText-2 and generation tests.
5. **Export**: Save in safetensors format.

### Modes
- **Basic**: 1 direction, 1 pass
- **Advanced**: 4 directions, 1–2 refinement passes
- **Aggressive**: 8 directions, 2–3 refinement passes
""")

        # Initial VRAM estimate
        app.load(
            _estimate_vram,
            [model_id, quantization],
            [vram_label],
        )

    return app


if __name__ == "__main__":
    app = build_ui()
    app.launch(server_name="0.0.0.0", server_port=7860)
