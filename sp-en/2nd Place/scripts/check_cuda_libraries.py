"""Verify the selected cuDNN wheel payload, not just its installed version label."""
import base64
import hashlib
import importlib.metadata
import json
from pathlib import Path

def verify():
    reference = json.loads(Path(__file__).with_name("cudnn_reference_libraries.json").read_text())
    dist = importlib.metadata.distribution(reference["distribution"])
    if dist.version != reference["version"]:
        raise ValueError("unexpected reference cuDNN version")
    checked = {}
    for rel in dist.files or []:
        if str(rel).startswith("nvidia/cudnn/lib/") and rel.hash:
            path = dist.locate_file(rel)
            digest = hashlib.sha256(path.read_bytes()).digest()
            encoded = base64.urlsafe_b64encode(digest).decode().rstrip("=")
            if rel.hash.mode != "sha256" or encoded != rel.hash.value:
                raise ValueError("mixed CUDA12/CUDA13 cuDNN payload: " + str(rel) + "; rerun the ordered install in README")
            checked[path.name] = digest.hex()
    if checked != reference["libraries"]:
        raise ValueError("cuDNN payload differs from the exact reference runtime")
    return {"distribution": dist.metadata["Name"], "version": dist.version, "all_wheel_library_hashes_match": True, "reference_payload_identical": True, "libraries": checked}

if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
