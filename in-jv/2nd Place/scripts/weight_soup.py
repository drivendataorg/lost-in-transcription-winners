# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Average the weights of several Whisper models into one model (a "model soup").

What it is for:
    A soup is the plain mean of the weights of several models, each model counting the same. In this
    pipeline the script averages the three models that the last training stage produces, one per seed (23,
    96 and 1337), and the average becomes model/ in the submission zip. It is one ordinary model: there are
    no mixing weights to tune, and inference costs the same as for a single model. The script accepts any
    saved Whisper models of the same architecture, for example several fine-tunes or several checkpoints of
    one run.

How it works:
    Every model is loaded in FP32 and added to a running sum, tensor by tensor. The sum is divided by the
    number of models, and the average is cast to FP16 once, at the very end. All models must have exactly
    the same tensor names and shapes; otherwise the script stops instead of skipping anything. Nothing else
    about the models is compared.

What it reads:
    --model: a saved model folder. Repeat the option once per model.
    --processor-from (optional): the folder whose config and processor files (tokenizer and feature
    extractor) are kept in the output. Default: the first --model.

What it writes:
    --out: a model folder with the averaged weights in FP16, plus the config and processor files.

How to run it:
    python scripts/weight_soup.py --model stage2_s23/final --model stage2_s96/final \
        --model stage2_s1337/final --out soup_E --processor-from stage2_s23/final
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

# Environment switches read by the transformers library: use PyTorch, not TensorFlow. setdefault keeps any
# value the caller has already set. They are set here, before transformers is imported inside main().
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")


def main() -> None:
    """Average the --model folders and save the result, in FP16, to --out."""
    # The header of this file doubles as the --help text.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True,
                        help="model dir (repeatable); all averaged uniformly")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--processor-from", default=None,
                        help="which model's processor/config to keep "
                             "(default: the first)")
    args = parser.parse_args()

    # Imported here, after the arguments are parsed and the two environment switches above are set.
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    paths = args.model
    print(f"averaging {len(paths)} models uniformly:")
    for p in paths:
        print(f"  {p}")

    # Build a running sum of every tensor, in FP32. The models are loaded one at a time and released again,
    # so only one of them is in memory next to the sum.
    total: dict[str, torch.Tensor] = {}
    reference_keys = None
    for i, path in enumerate(paths):
        model = WhisperForConditionalGeneration.from_pretrained(
            path, dtype=torch.float32)
        state = model.state_dict()

        # The first model sets the expected tensor names. A model with a different set stops the run.
        if reference_keys is None:
            reference_keys = set(state)
        else:
            missing = reference_keys ^ set(state)
            if missing:
                raise SystemExit(
                    f"{path}: parameter set differs by {len(missing)} keys — "
                    "refusing to average mismatched architectures")

        # Add this model to the sum. A tensor whose shape differs also stops the run.
        for k, v in state.items():
            if k in total and total[k].shape != v.shape:
                raise SystemExit(f"{path}: shape mismatch for {k}")
            total[k] = v.float() if k not in total else total[k] + v.float()
        del model, state
        print(f"  accumulated {i + 1}/{len(paths)}")

    # Turn the sum into the mean: every model counts the same.
    for k in total:
        total[k] /= len(paths)

    # Build the output model. The "base" folder (--processor-from, or the first model) provides the config.
    # The averaged weights are loaded into it, cast to FP16 once, and saved to --out together with the
    # base's processor files.
    base = args.processor_from or paths[0]
    model = WhisperForConditionalGeneration.from_pretrained(
        base, dtype=torch.float32)
    model.load_state_dict({k: v for k, v in total.items()})
    model = model.half()
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    WhisperProcessor.from_pretrained(base).save_pretrained(args.out)
    print(f"wrote averaged model (fp16) to {args.out}")


if __name__ == "__main__":
    main()
