# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# native_entry.py - starts the trainer for the curriculum controller and watches it while it runs.
#
# The controller (train_controller.py) launches each training run through this wrapper instead of calling
# training/finetune_whisper.py directly, as
#   python native_entry.py --trainer <trainer.py> --trainer-sha256 <hex> --progress <progress.json> \
#       --evidence <evidence.json> --suppress-intermediate-checkpoints -- <trainer arguments, incl. --model-id>
# Like the controller, it is the record of how the curriculum ran on the team's machines; the README gives the
# portable command, which calls the trainer directly.
#
# The wrapper changes no recipe setting and no number in the training itself. In order, it:
#   1. checks that the trainer file has the expected sha256 and that torch 2.11.0+cu130 and transformers 4.57.6
#      are the versions loaded, then writes a first progress record;
#   2. when the run starts from openai/whisper-large-v3, checks every cached base-model file against the
#      snapshot revision and sha256 values in base_model_pins.json (in this folder);
#   3. replaces the Hugging Face Seq2SeqTrainer with a subclass, GuardedTrainer, that
#        - checks at construction that the model starts in FP32 with its output projection tied to the decoder
#          embeddings,
#        - checks at the start of training that the settings are the expected ones (one epoch, batch 8 x 4,
#          learning rate 1e-5, label smoothing 0.1, 200 warm-up steps, checkpoint interval 250, 8 data workers,
#          seed 23, 96 or 1337, bf16),
#        - stops the run if a training loss (checked before the backward pass) or a logged metric is not finite,
#        - with --suppress-intermediate-checkpoints skips the intermediate checkpoints, so only the final model
#          is saved,
#        - refuses to train at all if the subclass and its callback are not the ones in use;
#   4. runs the trainer script with the remaining arguments, then marks in the --evidence file that the final
#      save returned (an out-of-memory error is recorded in the progress file and re-raised).
#
# The progress file (--progress) is rewritten atomically after every step. It holds the run's status, step and
# epoch counts, loss, gradient norm, learning rate, timings, peak GPU memory and the library versions. The
# evidence file adds that the full epoch completed. The trainer's own console output is not handled here; it
# goes wherever the caller sends it.
#
# The docstring's "champion trainer" is training/finetune_whisper.py, the trainer of the champion focus recipe
# (the team's earlier best single model), used here unchanged.
#
# The text below the marker is byte for byte the file that ran: remove everything down to and including the
# marker line and its sha256 equals the value recorded for "native_entry.py" in controller_config.json (in this
# folder).
# ---- The text below this line is unchanged from the run. ----
"""Observe the unchanged champion trainer; no numerical or recipe changes.

All detailed trainer output belongs in a private log, never assistant output.
Only numeric progress is written to the aggregate progress file.
"""
from pathlib import Path
import argparse
import datetime as dt
import hashlib
import importlib
import json
import math
import os
import runpy
import sys
import time


def publish(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def install_guarded_class(original, guarded, ensure_instrumented):
    """Bind the live LazyModule and direct module, and guard even stale aliases."""
    original_train=original.train
    def guarded_train(self,*positional,**keyword):
        ensure_instrumented(self)
        return original_train(self,*positional,**keyword)
    # Deliberately mutate the original class's entry point: an unpatched import
    # alias must fail before optimization, rather than silently bypass observers.
    original.train=guarded_train
    active=importlib.import_module('transformers')
    direct=importlib.import_module('transformers.trainer_seq2seq')
    active.Seq2SeqTrainer=guarded
    direct.Seq2SeqTrainer=guarded
    check={}
    exec('from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration, WhisperProcessor',check)
    assert check['Seq2SeqTrainer'] is guarded,'trainer_instrumentation_import_not_bound'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trainer', required=True)
    parser.add_argument('--trainer-sha256', required=True)
    parser.add_argument('--progress', required=True)
    parser.add_argument('--evidence', required=True)
    parser.add_argument('--suppress-intermediate-checkpoints', action='store_true')
    parser.add_argument('trainer_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    trainer_source = Path(args.trainer)
    assert hashlib.sha256(trainer_source.read_bytes()).hexdigest() == args.trainer_sha256
    import torch
    import transformers
    from transformers import TrainerCallback
    # Force all lazy imports used by the pinned trainer before choosing the live
    # module. Some imports replace sys.modules['transformers'] itself.
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration, WhisperProcessor
    transformers=importlib.import_module('transformers')
    assert torch.__version__ == '2.11.0+cu130' and transformers.__version__ == '4.57.6'
    torch.set_num_threads(4)
    began = time.monotonic()
    values = {'status': 'loading', 'step': 0, 'updated_epoch': time.time(),
              'finite_loss_checks': 0, 'torch_version': torch.__version__,
              'transformers_version': transformers.__version__}
    publish(args.progress, values)
    remainder = args.trainer_args
    if remainder and remainder[0] == '--':
        remainder = remainder[1:]
    model_id=remainder[remainder.index('--model-id')+1]
    if model_id=='openai/whisper-large-v3':
        from huggingface_hub import try_to_load_from_cache
        pins=json.loads((Path(__file__).parent/'base_model_pins.json').read_text())
        for name,expected in pins['files_sha256'].items():
            cached=try_to_load_from_cache(model_id,name,revision=pins['snapshot_revision'])
            default=try_to_load_from_cache(model_id,name)
            assert isinstance(cached,str) and cached==default and Path(cached).parent.name==pins['snapshot_revision']
            digest=hashlib.sha256()
            with open(cached,'rb') as stream:
                for block in iter(lambda:stream.read(4*1024**2),b''):digest.update(block)
            assert digest.hexdigest()==expected,'base_model_identity_changed'
        values['base_model_snapshot_revision']=pins['snapshot_revision']
        values['base_model_files_sha256']=pins['files_sha256']

    def update(state=None, **extra):
        if state is not None:
            values.update(step=int(state.global_step), max_steps=int(state.max_steps),
                          epoch=float(state.epoch or 0))
        values.update(extra, updated_epoch=time.time(), elapsed_seconds=time.monotonic()-began)
        if values['step']:
            seconds_per_step = values['elapsed_seconds'] / values['step']
            values.update(seconds_per_step=seconds_per_step,
                          projected_remaining_seconds=max(0, values['max_steps']-values['step'])*seconds_per_step)
        if torch.cuda.is_available():
            values.update(peak_cuda_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                          peak_cuda_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        publish(args.progress, values)

    class Progress(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            assert args.num_train_epochs == 1 and args.max_steps == -1
            assert args.per_device_train_batch_size == 8 and args.gradient_accumulation_steps == 4
            assert args.learning_rate == 1e-5 and args.label_smoothing_factor == .1
            assert args.warmup_steps == 200 and args.save_steps == 250
            assert args.dataloader_num_workers == 8 and args.save_total_limit == 1
            assert args.seed in (23, 96, 1337) and args.bf16 is True and args.fp16 is False
            update(state, status='training')

        def on_step_end(self, args, state, control, **kwargs):
            update(state, status='training')

        def on_save(self, args, state, control, **kwargs):
            update(state, status='training', last_checkpoint_step=int(state.global_step))

        def on_log(self, args, state, control, logs=None, **kwargs):
            safe = {}
            for name in ('loss', 'grad_norm', 'learning_rate', 'train_loss'):
                value = (logs or {}).get(name)
                if value is not None:
                    value = float(value)
                    if not math.isfinite(value):
                        update(state, status='nonfinite')
                        raise RuntimeError('nonfinite_training_metric')
                    safe[name] = value
            update(state, **safe)

        def on_train_end(self, args, state, control, **kwargs):
            assert state.global_step == state.max_steps and state.max_steps > 0
            update(state, status='saving_final')
            publish(args_evidence, dict(values, epoch_budget_complete=True))

    args_evidence = args.evidence
    original = importlib.import_module('transformers.trainer_seq2seq').Seq2SeqTrainer
    guard_token=object()

    class GuardedTrainer(original):
        def __init__(self, *positional, **keyword):
            super().__init__(*positional, **keyword)
            self.add_callback(Progress())
            self._curriculum_guard_token=guard_token
            parameter_dtypes=sorted({str(value.dtype) for value in self.model.parameters()})
            assert parameter_dtypes==['torch.float32'],'unexpected_initial_parameter_dtype'
            assert self.model.proj_out.weight.data_ptr()==self.model.model.decoder.embed_tokens.weight.data_ptr()
            update(training_rows=len(self.train_dataset),initial_parameter_dtypes=parameter_dtypes,
                   initial_parameters=sum(value.numel() for value in self.model.parameters()),
                   initial_model_id=model_id,initial_tied_proj_out=True)

        def _save_checkpoint(self, *positional, **keyword):
            if args.suppress_intermediate_checkpoints:
                update(self.state, intermediate_checkpoint_policy='final_only',
                       last_suppressed_checkpoint_step=int(self.state.global_step))
                return None
            return super()._save_checkpoint(*positional, **keyword)

        def compute_loss(self, *positional, **keyword):
            result = super().compute_loss(*positional, **keyword)
            loss = result[0] if isinstance(result, tuple) else result
            # Trainer's default logging_nan_inf_filter can conceal nonfinite losses;
            # inspect the actual loss before backward, without altering it.
            if not bool(torch.isfinite(loss.detach()).all().item()):
                update(self.state, status='nonfinite')
                raise RuntimeError('nonfinite_training_loss')
            values['finite_loss_checks'] += 1
            return result

    def ensure_instrumented(trainer):
        valid=(isinstance(trainer,GuardedTrainer)
            and getattr(trainer,'_curriculum_guard_token',None) is guard_token
            and any(isinstance(callback,Progress) for callback in trainer.callback_handler.callbacks)
            and getattr(trainer._save_checkpoint,'__func__',None) is GuardedTrainer._save_checkpoint)
        if not valid:
            update(status='instrumentation_failure')
            raise RuntimeError('required_trainer_instrumentation_missing_before_optimization')
    install_guarded_class(original,GuardedTrainer,ensure_instrumented)
    update(instrumentation_import_verified=True)
    sys.path.insert(0, str(trainer_source.parent))
    sys.argv = [str(trainer_source), *remainder]
    try:
        runpy.run_path(str(trainer_source), run_name='__main__')
    except torch.OutOfMemoryError:
        update(status='resource_budget_unavailable')
        raise
    update(status='final_saved')
    evidence = json.loads(Path(args.evidence).read_text())
    publish(args.evidence, dict(evidence, final_save_returned=True, final_saved_epoch=time.time()))


if __name__ == '__main__':
    main()
