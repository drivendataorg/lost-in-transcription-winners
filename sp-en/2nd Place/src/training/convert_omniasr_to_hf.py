#!/usr/bin/env python
"""Convert Meta Omnilingual ASR CTC checkpoints (fairseq2) to Hugging Face
``transformers`` ``Wav2Vec2ForCTC`` (transformers < 5).

The output directory can be loaded with plain ``transformers`` + ``torch``
(no fairseq2 needed):

    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    model = Wav2Vec2ForCTC.from_pretrained(out_dir)

Usage
-----
  # a) via the omnilingual-asr / fairseq2 asset store (needs fairseq2 +
  #    access to dl.fbaipublicfiles.com, or an already-populated fairseq2 cache)
  python convert_omniasr_to_hf.py --model-card omniASR_CTC_1B_v2 --out hf_omniasr_ctc_1b_v2

  # b) from local files (no fairseq2 needed; needs `sentencepiece` for the vocab)
  python convert_omniasr_to_hf.py --checkpoint omniASR-CTC-1B-v2.pt --arch 1b_v2 \
      --tokenizer omniASR_tokenizer_written_v2.model --out hf_omniasr_ctc_1b_v2

The architecture table below was read from omnilingual-asr 0.2.0
(omnilingual_asr/models/wav2vec2_asr/config.py, wav2vec2_ssl/config.py) and
fairseq2 0.6 (fairseq2/models/wav2vec2/config.py, asr/config.py) and
cross-checked by resolving the registered fairseq2 arch configs at runtime.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import torch

# ---------------------------------------------------------------------------
# Architecture table (all are wav2vec2 "large_lv60k"-style: pre-LN transformer,
# LayerNorm'ed conv feature extractor with conv bias, conv positional encoder
# with kernel 128 / 16 groups and weight-norm, final encoder LayerNorm, linear
# CTC head, blank = index 0).
# ---------------------------------------------------------------------------
ARCHS: dict[str, dict[str, int]] = {
    # name: hidden, layers, heads, ffn, vocab
    "300m_v2": dict(hidden=1024, layers=24, heads=16, ffn=4096, vocab=10288),
    "1b_v2": dict(hidden=1280, layers=48, heads=16, ffn=5120, vocab=10288),
    "3b_v2": dict(hidden=2048, layers=60, heads=16, ffn=8192, vocab=10288),
    "7b_v2": dict(hidden=2048, layers=128, heads=16, ffn=8192, vocab=10288),
    # v1 checkpoints (omniASR_CTC_*  without _v2) use a 9812-piece vocabulary
    "300m": dict(hidden=1024, layers=24, heads=16, ffn=4096, vocab=9812),
    "1b": dict(hidden=1280, layers=48, heads=16, ffn=5120, vocab=9812),
    "3b": dict(hidden=2048, layers=60, heads=16, ffn=8192, vocab=9812),
    "7b": dict(hidden=2048, layers=128, heads=16, ffn=8192, vocab=9812),
}
ARCH_ALIASES = {"300m_v2": "300m_v2", "300M": "300m_v2", "1B": "1b_v2", "3B": "3b_v2", "7B": "7b_v2"}

CARD_TO_ARCH = {
    "omniASR_CTC_300M_v2": "300m_v2",
    "omniASR_CTC_1B_v2": "1b_v2",
    "omniASR_CTC_3B_v2": "3b_v2",
    "omniASR_CTC_7B_v2": "7b_v2",
    "omniASR_CTC_300M": "300m",
    "omniASR_CTC_1B": "1b",
    "omniASR_CTC_3B": "3b",
    "omniASR_CTC_7B": "7b",
}


def make_hf_config(arch: str | dict, vocab_size: int | None = None, **overrides: Any):
    """Build a ``Wav2Vec2Config`` equivalent to an Omnilingual CTC arch.

    ``arch`` is a key of :data:`ARCHS` or a dict with the same fields (used by
    the parity test for reduced-size models).
    """
    from transformers import Wav2Vec2Config

    a = ARCHS[arch] if isinstance(arch, str) else arch
    cfg = dict(
        vocab_size=vocab_size if vocab_size is not None else a["vocab"],
        hidden_size=a["hidden"],
        num_hidden_layers=a["layers"],
        num_attention_heads=a["heads"],
        intermediate_size=a["ffn"],
        hidden_act="gelu",
        # fairseq2 LayerNorm eps is 1e-5 everywhere
        layer_norm_eps=1e-5,
        # feature extractor: 7 conv layers, 512 ch, LayerNorm after each conv, bias
        feat_extract_norm="layer",
        feat_extract_activation="gelu",
        conv_dim=a.get("conv_dim", (512,) * 7),
        conv_stride=(5, 2, 2, 2, 2, 2, 2),
        conv_kernel=(10, 3, 3, 3, 3, 2, 2),
        conv_bias=True,
        # positional conv embedding
        num_conv_pos_embeddings=a.get("pos_kernel", 128),
        num_conv_pos_embedding_groups=a.get("pos_groups", 16),
        # pre-LN transformer + final encoder LayerNorm
        do_stable_layer_norm=True,
        # dropout values of the upstream fine-tuning recipe (inactive in eval)
        hidden_dropout=0.0,
        attention_dropout=0.0,
        activation_dropout=0.1,  # ffn_inner_dropout_p
        feat_proj_dropout=0.0,
        final_dropout=0.0,
        layerdrop=0.1,  # layer_drop_p
        # upstream CTC arch has use_masking=False; no masked_spec_embed param
        apply_spec_augment=False,
        mask_time_prob=0.0,
        mask_feature_prob=0.0,
        # CTC
        pad_token_id=0,  # CTC blank == index 0 in fairseq2
        ctc_loss_reduction="sum",  # fairseq2 uses reduction="sum"
        ctc_zero_infinity=True,
        use_weighted_layer_sum=False,
        add_adapter=False,
        architectures=["Wav2Vec2ForCTC"],
    )
    cfg.update(overrides)
    return Wav2Vec2Config(**cfg)


# ---------------------------------------------------------------------------
# State-dict handling
# ---------------------------------------------------------------------------
# fairseq (v1) -> fairseq2 names (copied from fairseq2.models.wav2vec2.asr.interop)
_FS1_TO_FS2 = [
    (r"^w2v_encoder\.w2v_model\.encoder\.layers\.([0-9]+)\.self_attn_layer_norm\.", r"encoder.layers.\1.self_attn_layer_norm."),
    (r"^w2v_encoder\.w2v_model\.encoder\.layers\.([0-9]+)\.self_attn\.q_proj\.", r"encoder.layers.\1.self_attn.q_proj."),
    (r"^w2v_encoder\.w2v_model\.encoder\.layers\.([0-9]+)\.self_attn\.k_proj\.", r"encoder.layers.\1.self_attn.k_proj."),
    (r"^w2v_encoder\.w2v_model\.encoder\.layers\.([0-9]+)\.self_attn\.v_proj\.", r"encoder.layers.\1.self_attn.v_proj."),
    (r"^w2v_encoder\.w2v_model\.encoder\.layers\.([0-9]+)\.self_attn\.out_proj\.", r"encoder.layers.\1.self_attn.output_proj."),
    (r"^w2v_encoder\.w2v_model\.encoder\.layers\.([0-9]+)\.fc1\.", r"encoder.layers.\1.ffn.inner_proj."),
    (r"^w2v_encoder\.w2v_model\.encoder\.layers\.([0-9]+)\.fc2\.", r"encoder.layers.\1.ffn.output_proj."),
    (r"^w2v_encoder\.w2v_model\.encoder\.layers\.([0-9]+)\.final_layer_norm\.", r"encoder.layers.\1.ffn_layer_norm."),
    (r"^w2v_encoder\.w2v_model\.encoder\.layer_norm\.", r"encoder.layer_norm."),
    (r"^w2v_encoder\.w2v_model\.encoder\.pos_conv\.0\.", r"encoder_frontend.pos_encoder.conv."),
    (r"^w2v_encoder\.w2v_model\.feature_extractor\.conv_layers\.([0-9]+)\.0\.", r"encoder_frontend.feature_extractor.layers.\1.conv."),
    (r"^w2v_encoder\.w2v_model\.feature_extractor\.conv_layers\.([0-9]+)\.2\.1\.", r"encoder_frontend.feature_extractor.layers.\1.layer_norm."),
    (r"^w2v_encoder\.w2v_model\.feature_extractor\.conv_layers\.0\.2\.", r"encoder_frontend.feature_extractor.layers.0.group_norm."),
    (r"^w2v_encoder\.w2v_model\.layer_norm\.", r"encoder_frontend.post_extract_layer_norm."),
    (r"^w2v_encoder\.w2v_model\.post_extract_proj\.", r"encoder_frontend.model_dim_proj."),
    (r"^w2v_encoder\.w2v_model\.mask_emb", r"masker.temporal_mask_embed"),
    (r"^w2v_encoder\.proj\.", r"final_proj."),
]

# fairseq2 -> HF Wav2Vec2ForCTC names
_FS2_TO_HF = [
    (r"^encoder_frontend\.feature_extractor\.layers\.([0-9]+)\.conv\.", r"wav2vec2.feature_extractor.conv_layers.\1.conv."),
    (r"^encoder_frontend\.feature_extractor\.layers\.([0-9]+)\.layer_norm\.", r"wav2vec2.feature_extractor.conv_layers.\1.layer_norm."),
    (r"^encoder_frontend\.feature_extractor\.layers\.0\.group_norm\.", r"wav2vec2.feature_extractor.conv_layers.0.layer_norm."),
    (r"^encoder_frontend\.post_extract_layer_norm\.", r"wav2vec2.feature_projection.layer_norm."),
    (r"^encoder_frontend\.model_dim_proj\.", r"wav2vec2.feature_projection.projection."),
    (r"^encoder_frontend\.pos_encoder\.conv\.", r"wav2vec2.encoder.pos_conv_embed.conv."),
    # post-LN variants keep their encoder LayerNorm in the frontend
    (r"^encoder_frontend\.layer_norm\.", r"wav2vec2.encoder.layer_norm."),
    (r"^encoder\.layer_norm\.", r"wav2vec2.encoder.layer_norm."),
    (r"^encoder\.layers\.([0-9]+)\.self_attn\.q_proj\.", r"wav2vec2.encoder.layers.\1.attention.q_proj."),
    (r"^encoder\.layers\.([0-9]+)\.self_attn\.k_proj\.", r"wav2vec2.encoder.layers.\1.attention.k_proj."),
    (r"^encoder\.layers\.([0-9]+)\.self_attn\.v_proj\.", r"wav2vec2.encoder.layers.\1.attention.v_proj."),
    (r"^encoder\.layers\.([0-9]+)\.self_attn\.output_proj\.", r"wav2vec2.encoder.layers.\1.attention.out_proj."),
    (r"^encoder\.layers\.([0-9]+)\.self_attn_layer_norm\.", r"wav2vec2.encoder.layers.\1.layer_norm."),
    (r"^encoder\.layers\.([0-9]+)\.ffn\.inner_proj\.", r"wav2vec2.encoder.layers.\1.feed_forward.intermediate_dense."),
    (r"^encoder\.layers\.([0-9]+)\.ffn\.output_proj\.", r"wav2vec2.encoder.layers.\1.feed_forward.output_dense."),
    (r"^encoder\.layers\.([0-9]+)\.ffn_layer_norm\.", r"wav2vec2.encoder.layers.\1.final_layer_norm."),
    (r"^final_proj\.", r"lm_head."),
    (r"^masker\.temporal_mask_embed$", r"wav2vec2.masked_spec_embed"),
]


def _rename(key: str, table) -> str | None:
    for pat, repl in table:
        new, n = re.subn(pat, repl, key)
        if n:
            return new
    return None


def unwrap_checkpoint(obj: Any) -> dict[str, torch.Tensor]:
    """Return a flat fairseq2-style state dict from a loaded checkpoint object."""
    if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
        obj = obj["model"]
    if not isinstance(obj, dict):
        raise ValueError(f"Unexpected checkpoint object of type {type(obj)}")
    sd = {k: v for k, v in obj.items() if isinstance(v, torch.Tensor)}
    # DDP / FSDP prefixes
    for prefix in ("module.", "_orig_mod.", "model."):
        if sd and all(k.startswith(prefix) for k in sd):
            sd = {k[len(prefix):]: v for k, v in sd.items()}
    # fairseq (v1) checkpoint -> fairseq2 naming
    if "w2v_encoder.proj.weight" in sd:
        out = {}
        for k, v in sd.items():
            nk = _rename(k, _FS1_TO_FS2)
            if nk is not None:
                out[nk] = v
        sd = out
    return sd


def fs2_to_hf_state_dict(sd: dict[str, torch.Tensor], hf_keys: set[str] | None = None) -> dict[str, torch.Tensor]:
    """Map fairseq2 Wav2Vec2AsrModel parameter names to HF Wav2Vec2ForCTC names.

    Handles the weight-normalised positional conv in all three layouts (old
    ``weight_g``/``weight_v``, new ``parametrizations.weight.original0/1``,
    plain ``weight``) and emits whichever layout the HF model uses (``hf_keys``).
    """
    out: dict[str, torch.Tensor] = {}
    unmapped = []
    for k, v in sd.items():
        nk = _rename(k, _FS2_TO_HF)
        if nk is None:
            unmapped.append(k)
            continue
        out[nk] = v

    # --- positional conv weight-norm (dim=2) ---
    p = "wav2vec2.encoder.pos_conv_embed.conv."
    g = out.pop(p + "weight_g", None)
    if g is None:
        g = out.pop(p + "parametrizations.weight.original0", None)
    vv = out.pop(p + "weight_v", None)
    if vv is None:
        vv = out.pop(p + "parametrizations.weight.original1", None)
    w = out.pop(p + "weight", None)
    if g is None or vv is None:
        if w is None:
            raise KeyError("positional conv weight not found in checkpoint")
        # decompose a plain weight: g = ||w|| over dims (0,1) per kernel position
        vv = w
        g = torch.linalg.vector_norm(w, dim=(0, 1), keepdim=True)
    use_param = hf_keys is None or (p + "parametrizations.weight.original0") in hf_keys
    if use_param:
        out[p + "parametrizations.weight.original0"] = g
        out[p + "parametrizations.weight.original1"] = vv
    else:
        out[p + "weight_g"] = g
        out[p + "weight_v"] = vv

    if unmapped:
        raise KeyError(f"Unmapped fairseq2 keys: {unmapped[:20]} (total {len(unmapped)})")
    return out


def infer_arch_from_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, int]:
    hidden = sd["encoder_frontend.model_dim_proj.weight"].shape[0]
    layers = 1 + max(int(m.group(1)) for k in sd if (m := re.match(r"encoder\.layers\.(\d+)\.", k)))
    ffn = sd["encoder.layers.0.ffn.inner_proj.weight"].shape[0]
    vocab = sd["final_proj.weight"].shape[0]
    return dict(hidden=hidden, layers=layers, ffn=ffn, vocab=vocab)


def build_hf_model(sd_fs2: dict[str, torch.Tensor], arch: str | dict, low_mem: bool = True):
    """Create a Wav2Vec2ForCTC and load the converted weights into it."""
    from transformers import Wav2Vec2ForCTC

    a = ARCHS[arch] if isinstance(arch, str) else arch
    got = infer_arch_from_state_dict(sd_fs2)
    for key in ("hidden", "layers", "ffn", "vocab"):
        if got[key] != a[key]:
            raise ValueError(f"Checkpoint {key}={got[key]} does not match arch {arch} ({key}={a[key]})")

    config = make_hf_config(a)
    if low_mem:
        with torch.device("meta"):
            model = Wav2Vec2ForCTC(config)
    else:
        model = Wav2Vec2ForCTC(config)
    hf_keys = set(model.state_dict().keys())
    sd_hf = fs2_to_hf_state_dict(sd_fs2, hf_keys)
    # masked_spec_embed exists only when spec-augment masking is configured
    if "wav2vec2.masked_spec_embed" not in hf_keys:
        sd_hf.pop("wav2vec2.masked_spec_embed", None)
    sd_hf = {k: v.detach().to(torch.float32).contiguous() for k, v in sd_hf.items()}
    missing = hf_keys - set(sd_hf)
    unexpected = set(sd_hf) - hf_keys
    if missing or unexpected:
        raise KeyError(f"missing={sorted(missing)[:20]} unexpected={sorted(unexpected)[:20]}")
    for k, v in model.state_dict().items():
        if tuple(v.shape) != tuple(sd_hf[k].shape):
            raise ValueError(f"shape mismatch for {k}: hf {tuple(v.shape)} vs ckpt {tuple(sd_hf[k].shape)}")
    model.load_state_dict(sd_hf, strict=True, assign=low_mem)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
def read_sentencepiece(path: str | Path) -> dict[str, Any]:
    """Read a SentencePiece model into plain python data (needs `sentencepiece`)."""
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=str(path))
    n = sp.get_piece_size()
    pieces, types = [], []
    for i in range(n):
        pieces.append(sp.id_to_piece(i))
        if sp.is_unknown(i):
            t = "unk"
        elif sp.is_control(i):
            t = "control"
        elif sp.is_byte(i):
            t = "byte"
        elif sp.is_unused(i):
            t = "unused"
        else:
            t = "normal"  # normal or user-defined
        types.append(t)
    add_dummy_prefix = True
    try:
        from sentencepiece import sentencepiece_model_pb2 as pb

        m = pb.ModelProto()
        m.ParseFromString(Path(path).read_bytes())
        add_dummy_prefix = bool(m.normalizer_spec.add_dummy_prefix)
    except Exception:  # pragma: no cover - protobuf missing
        pass
    return dict(
        pieces=pieces,
        types=types,
        unk_id=sp.unk_id(),
        bos_id=sp.bos_id(),
        eos_id=sp.eos_id(),
        pad_id=sp.pad_id(),
        blank_id=0,
        add_dummy_prefix=add_dummy_prefix,
    )


def write_tokenizer(out: Path, meta: dict[str, Any], model_vocab: int, spm_path: str | Path | None) -> None:
    from transformers import Wav2Vec2CTCTokenizer

    pieces = meta["pieces"]
    if len(pieces) != model_vocab:
        print(f"WARNING: tokenizer has {len(pieces)} pieces but the CTC head has {model_vocab} outputs", file=sys.stderr)
    (out / "omniasr_tokenizer.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    if spm_path is not None:
        shutil.copy(spm_path, out / "omniasr_tokenizer.model")

    vocab = {p: i for i, p in enumerate(pieces)}
    (out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")

    def piece(i: int) -> str | None:
        return pieces[i] if 0 <= i < len(pieces) else None

    blank = pieces[meta["blank_id"]]
    tok = Wav2Vec2CTCTokenizer(
        str(out / "vocab.json"),
        pad_token=blank,  # HF uses pad_token as the CTC blank
        unk_token=piece(meta["unk_id"]) or blank,
        bos_token=piece(meta["bos_id"]),
        eos_token=piece(meta["eos_id"]),
        word_delimiter_token="▁" if "▁" in vocab else "|",
        do_lower_case=False,
    )
    if len(tok) != len(pieces):
        raise RuntimeError(f"HF tokenizer size {len(tok)} != {len(pieces)} (special tokens got added)")
    tok.save_pretrained(str(out))
    shutil.copy(Path(__file__).resolve().parent / "lit_nah" / "omniasr_decode.py", out / "omniasr_decode.py")


def write_feature_extractor(out: Path) -> None:
    from transformers import Wav2Vec2FeatureExtractor

    fe = Wav2Vec2FeatureExtractor(
        feature_size=1,
        sampling_rate=16000,
        padding_value=0.0,
        # upstream: torch.nn.functional.layer_norm(wav, wav.shape) (eps=1e-5);
        # HF uses eps=1e-7 -> tiny difference, use omniasr_decode.normalize_waveform
        # for bit-exact preprocessing.
        do_normalize=True,
        return_attention_mask=True,
    )
    fe.save_pretrained(str(out))


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------
def load_checkpoint(path: str | Path) -> dict[str, torch.Tensor]:
    try:
        obj = torch.load(str(path), map_location="cpu", mmap=True, weights_only=True)
    except Exception:
        # fairseq2 / fairseq checkpoints may pickle config objects
        obj = torch.load(str(path), map_location="cpu", mmap=True, weights_only=False)
    return unwrap_checkpoint(obj)


def fetch_from_model_card(card_name: str) -> tuple[Path, Path, str]:
    """Download (or find in the fairseq2 cache) checkpoint + tokenizer of a card."""
    from fairseq2 import init_fairseq2
    from fairseq2.assets import AssetDownloadManager, AssetStore
    from fairseq2.runtime.dependency import get_dependency_resolver

    init_fairseq2()
    r = get_dependency_resolver()
    store = r.resolve(AssetStore)
    dm = r.resolve(AssetDownloadManager)
    card = store.retrieve_card(card_name)
    arch = card.field("model_arch").as_(str)
    ckpt = dm.download_model(card.field("checkpoint").as_uri(), card_name)
    tok_name = card.field("tokenizer_ref").as_(str)
    tcard = store.retrieve_card(tok_name)
    tok = dm.download_tokenizer(tcard.field("tokenizer").as_uri(), tok_name)
    return Path(ckpt), Path(tok), arch


def convert(sd_fs2: dict[str, torch.Tensor], arch: str | dict, out: str | Path, tokenizer_path: str | Path | None = None,
            tokenizer_meta: dict | None = None, low_mem: bool = True):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model = build_hf_model(sd_fs2, arch, low_mem=low_mem)
    model.save_pretrained(str(out), safe_serialization=True)
    write_feature_extractor(out)
    if tokenizer_meta is None and tokenizer_path is not None:
        tokenizer_meta = read_sentencepiece(tokenizer_path)
    if tokenizer_meta is not None:
        write_tokenizer(out, tokenizer_meta, model.config.vocab_size, tokenizer_path)
    else:
        print("WARNING: no tokenizer given; only model + feature extractor were written", file=sys.stderr)
    return model


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--model-card", help="fairseq2 asset card, e.g. omniASR_CTC_1B_v2")
    src.add_argument("--checkpoint", help="local fairseq2 (or fairseq) .pt checkpoint")
    ap.add_argument("--arch", help=f"arch for --checkpoint: {sorted(ARCHS)} (also 300M/1B/3B/7B)")
    ap.add_argument("--tokenizer", help="SentencePiece .model (omniASR_tokenizer_written_v2.model)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--no-low-mem", action="store_true", help="materialise a randomly initialised HF model first")
    args = ap.parse_args(argv)

    if args.model_card:
        ckpt, tok, arch = fetch_from_model_card(args.model_card)
        tok = args.tokenizer or tok
    else:
        if not args.arch:
            ap.error("--arch is required with --checkpoint")
        arch = ARCH_ALIASES.get(args.arch, args.arch)
        ckpt, tok = Path(args.checkpoint), args.tokenizer
    if arch not in ARCHS:
        ap.error(f"unknown arch {arch}")
    sd = load_checkpoint(ckpt)
    convert(sd, arch, args.out, tokenizer_path=tok, low_mem=not args.no_low_mem)
    print(f"Saved HF model to {args.out}")


if __name__ == "__main__":
    main()
