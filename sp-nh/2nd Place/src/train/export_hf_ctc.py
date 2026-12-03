"""Export fairseq2 omniASR CTC checkpoints to Hugging Face Wav2Vec2ForCTC (logits verified identical), so the runtime needs no fairseq2.

Source: competition code, originally `src/train/export_hf_ctc.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Export a fine-tuned omniASR CTC checkpoint (fairseq2) to Hugging Face `Wav2Vec2ForCTC`.

Why: the competition runtime has torch 2.11 + transformers 4.57.6 but NO fairseq2 (ABI wall,
see the project notes). The omniASR CTC models are plain wav2vec2 "stable layer
norm" encoders (pre-LN transformer, layer-normed conv extractor, weight-normed positional
conv, 16 groups, kernel 128) + a linear CTC head, which is exactly HF's Wav2Vec2 with
`feat_extract_norm="layer"`, `do_stable_layer_norm=True`. Module tree read from the real model
(LOGS/model_desc_1b_v2.txt). Works for any size (1B: 1280x48, 3B: 2048x60 ...), sizes are
read from the state dict.

The export is VERIFIED, not assumed: logits of fairseq2 vs HF on real dev clips must agree
(max |diff| reported), and greedy WER on dev-val is recomputed with the HF model.

    modal run src/train/export_hf_ctc.py --run-id <run>            # export + verify + val WER
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

import pipeline_lib as lib

app = modal.App("nahuatl-export-hf-ctc")
data_vol = modal.Volume.from_name(lib.DATA_VOLUME)
ckpt_vol = modal.Volume.from_name(lib.CKPT_VOLUME)
RUNS_ROOT = f"{lib.CKPT_MOUNT}/omniasr_runs"
EXPORT_ROOT = f"{lib.CKPT_MOUNT}/hf_exports"
FAIRSEQ2_HOME = f"{lib.CKPT_MOUNT}/fairseq2_home"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libsndfile1", "ffmpeg")
    .pip_install("omnilingual-asr==0.2.0", "torch==2.8.0", "torchaudio==2.8.0",
                 "transformers==4.57.6", "safetensors", "soundfile", "librosa", "numpy",
                 "pandas", "jiwer")
    .add_local_python_source("pipeline_lib", "train_omniasr_ctc")
)


def fairseq2_to_hf(state: dict) -> tuple[dict, dict]:
    """(hf_state_dict, config_kwargs) from a fairseq2 Wav2Vec2AsrModel state dict."""
    import re

    n_layers = 1 + max(int(m.group(1)) for k in state
                       if (m := re.match(r"encoder\.layers\.(\d+)\.", k)))
    n_conv = 1 + max(int(m.group(1)) for k in state
                     if (m := re.match(r"encoder_frontend\.feature_extractor\.layers\.(\d+)\.", k)))
    hidden = state["encoder.layer_norm.weight"].shape[0]
    inter = state["encoder.layers.0.ffn.inner_proj.weight"].shape[0]
    vocab = state["final_proj.weight"].shape[0]
    pos_w = state["encoder_frontend.pos_encoder.conv.weight_v"]
    conv_dims, kernels = [], []
    for i in range(n_conv):
        w = state[f"encoder_frontend.feature_extractor.layers.{i}.conv.weight"]
        conv_dims.append(w.shape[0])
        kernels.append(w.shape[2])
    out: dict = {}
    fe = "encoder_frontend.feature_extractor.layers"
    for i in range(n_conv):
        for p in ("weight", "bias"):
            out[f"wav2vec2.feature_extractor.conv_layers.{i}.conv.{p}"] = state[f"{fe}.{i}.conv.{p}"]
            out[f"wav2vec2.feature_extractor.conv_layers.{i}.layer_norm.{p}"] = \
                state[f"{fe}.{i}.layer_norm.{p}"]
    for p in ("weight", "bias"):
        out[f"wav2vec2.feature_projection.layer_norm.{p}"] = \
            state[f"encoder_frontend.post_extract_layer_norm.{p}"]
        out[f"wav2vec2.feature_projection.projection.{p}"] = \
            state[f"encoder_frontend.model_dim_proj.{p}"]
        out[f"wav2vec2.encoder.layer_norm.{p}"] = state[f"encoder.layer_norm.{p}"]
        out[f"lm_head.{p}"] = state[f"final_proj.{p}"]
    out["wav2vec2.encoder.pos_conv_embed.conv.bias"] = state["encoder_frontend.pos_encoder.conv.bias"]
    out["wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight.original0"] = \
        state["encoder_frontend.pos_encoder.conv.weight_g"]
    out["wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight.original1"] = pos_w
    names = {
        "self_attn_layer_norm": "layer_norm", "self_attn.q_proj": "attention.q_proj",
        "self_attn.k_proj": "attention.k_proj", "self_attn.v_proj": "attention.v_proj",
        "self_attn.output_proj": "attention.out_proj", "ffn_layer_norm": "final_layer_norm",
        "ffn.inner_proj": "feed_forward.intermediate_dense",
        "ffn.output_proj": "feed_forward.output_dense",
    }
    for i in range(n_layers):
        for src, dst in names.items():
            for p in ("weight", "bias"):
                out[f"wav2vec2.encoder.layers.{i}.{dst}.{p}"] = state[f"encoder.layers.{i}.{src}.{p}"]
    config = dict(
        vocab_size=vocab, hidden_size=hidden, num_hidden_layers=n_layers,
        num_attention_heads=hidden // 80 if hidden % 80 == 0 else 16,
        intermediate_size=inter, hidden_act="gelu", feat_extract_norm="layer",
        feat_extract_activation="gelu", conv_dim=conv_dims, conv_kernel=kernels,
        conv_stride=[5] + [2] * (n_conv - 1), conv_bias=True,
        num_conv_pos_embeddings=pos_w.shape[2], num_conv_pos_embedding_groups=hidden // pos_w.shape[1],
        do_stable_layer_norm=True, layer_norm_eps=1e-5, hidden_dropout=0.0,
        attention_dropout=0.0, activation_dropout=0.0, feat_proj_dropout=0.0,
        final_dropout=0.0, layerdrop=0.0, mask_time_prob=0.0, mask_feature_prob=0.0,
        pad_token_id=1, bos_token_id=0, eos_token_id=2, ctc_loss_reduction="sum",
        apply_spec_augment=False,
    )
    return out, config


@app.function(image=image, gpu="H100", cpu=8.0, memory=98304, timeout=60 * 60,
              volumes={lib.DATA_MOUNT: data_vol.read_only(), lib.CKPT_MOUNT: ckpt_vol})
def export(run_id: str, checkpoint: str = "best.pt", n_check: int = 4,
           num_heads: int = 0) -> dict:
    import os
    import re

    import numpy as np
    import torch

    Path(FAIRSEQ2_HOME).mkdir(parents=True, exist_ok=True)
    os.environ["HOME"] = FAIRSEQ2_HOME
    from fairseq2.models.hub import load_model
    from fairseq2.nn import BatchLayout
    from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

    import train_omniasr_ctc as T

    run_dir = Path(RUNS_ROOT) / run_id
    config = json.loads((run_dir / "config.json").read_text())
    fs2 = load_model(config["model_card"], dtype=torch.float32, device=torch.device("cuda"))
    state = torch.load(run_dir / checkpoint, map_location="cpu")
    fs2.load_state_dict(state)
    fs2.eval()
    heads = num_heads or fs2.encoder.layers[0].self_attn.num_heads
    hf_state, cfg = fairseq2_to_hf({k: v.float() for k, v in state.items()})
    cfg["num_attention_heads"] = heads
    hf = Wav2Vec2ForCTC(Wav2Vec2Config(**cfg))
    missing, unexpected = hf.load_state_dict(hf_state, strict=False)
    missing = [m for m in missing if "masked_spec_embed" not in m]
    if missing or unexpected:
        raise RuntimeError(f"state dict mismatch: missing={missing[:10]} unexpected={unexpected[:10]}")
    hf = hf.cuda().eval()

    val_rows = lib.read_jsonl(Path(lib.DERIVED_ROOT) / config["recipe_id"] / "val.jsonl")
    tokenizer, _ = T.load_tokenizer_named(config["tokenizer_name"])
    decoder = tokenizer.create_decoder()
    skip = {0, 1, 2, 3}

    def greedy(lp) -> str:
        ids = lp.argmax(-1).tolist()
        out, prev = [], None
        for t in ids:
            if t != prev and t not in skip:
                out.append(t)
            prev = t
        text = decoder(torch.tensor(out, dtype=torch.int64)) if out else ""
        return re.sub(r"\s+", " ", str(text).replace("\u2047", " ")).strip()

    diffs, hyps_fs2, hyps_hf = [], [], []
    with torch.no_grad():
        for i, row in enumerate(val_rows):
            audio = torch.from_numpy(T.normalize_waveform(lib.load_wav16(row["audio"])))[None].cuda()
            hf_logits = hf(audio).logits[0].float()
            hyps_hf.append(greedy(hf_logits))
            if i < n_check:
                layout = BatchLayout.of(audio, seq_lens=[audio.shape[1]])
                fs_logits, _ = fs2(audio, layout)
                fs_logits = fs_logits[0].float()
                n = min(len(fs_logits), len(hf_logits))
                diffs.append(float((fs_logits[:n] - hf_logits[:n]).abs().max()))
                hyps_fs2.append(greedy(fs_logits))
                lib.log(f"[check] clip {i}: frames fs2={len(fs_logits)} hf={len(hf_logits)} "
                        f"max|diff|={diffs[-1]:.2e} same_text={hyps_fs2[-1] == hyps_hf[-1]}")
    breakdown = lib.wer_breakdown(val_rows, hyps_hf)
    rew = lib.reweighted_wer(breakdown)["reweighted_wer"]
    lib.log(f"[hf] val greedy reweighted {rew:.4f} " + lib.format_breakdown(breakdown).strip())

    out = Path(EXPORT_ROOT) / (run_id if checkpoint == "best.pt"
                               else f"{run_id}@{Path(checkpoint).stem}")
    out.mkdir(parents=True, exist_ok=True)
    hf.half().save_pretrained(out, safe_serialization=True)
    labels = []
    for i in range(tokenizer.vocab_info.size):
        try:
            labels.append(str(decoder(torch.tensor([i]))))
        except Exception:  # noqa: BLE001
            labels.append("")
    labels[4] = " "
    (out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    summary = {"run_id": run_id, "max_abs_logit_diff": max(diffs) if diffs else None,
               "hf_val_reweighted": rew, "config": cfg,
               "by_variety": {k: v["wer"] for k, v in breakdown["by_variety"].items()}}
    (out / "export_summary.json").write_text(json.dumps(summary, indent=1))
    ckpt_vol.commit()
    return {k: v for k, v in summary.items() if k != "config"}


@app.local_entrypoint()
def main(run_id: str, checkpoint: str = "best.pt") -> None:
    print(json.dumps(export.remote(run_id=run_id, checkpoint=checkpoint), indent=1))
