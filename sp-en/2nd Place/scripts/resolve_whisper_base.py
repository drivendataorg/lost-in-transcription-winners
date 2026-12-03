"""Resolve a local base or the recorded immutable Whisper base revision."""
import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument("base");a=p.parse_args()
if Path(a.base).is_dir():print(Path(a.base).resolve())
else:
 from huggingface_hub import snapshot_download
 revisions=json.loads((ROOT/"configs/whisper_base_revisions.json").read_text())
 if a.base not in revisions:p.error("unrecorded base; provide an explicit local snapshot")
 print(snapshot_download(a.base,revision=revisions[a.base],allow_patterns=["*.json","*.txt","*.safetensors"]))
