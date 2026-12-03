"""Full-hash integrity for explicitly labelled rebuilt model sets."""
import hashlib,json
from pathlib import Path,PurePosixPath
ROOT=Path(__file__).resolve().parents[1]
MEMBERS=('fw-large-v3-spen-v2b','fw-large-v3-spen-s1','fw-large-v3-spen-dev10','fw-large-v3-turbo-spen-ft','omni-ctc-1b-spen-oall','parakeet-tdt-0.6b-v3-onnx','qwen3-asr-1.7b')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def paths(root):
 for member in MEMBERS:
  for p in sorted((Path(root)/member).rglob('*')):
   if p.is_file() and not any(x.startswith('.') or x=='__pycache__' for x in p.relative_to(root).parts):yield p.relative_to(root).as_posix(),p

def required_paths():return {r['path'] for r in json.loads((ROOT/'configs/model_hashes_3378.json').read_text())}
def create(root,replacements):
 files={name:sha(p) for name,p in paths(root)}
 missing=required_paths()-set(files)
 if missing:raise ValueError('missing model files: '+str(sorted(missing)))
 return {'schema':1,'kind':'rebuilt','source':'new training run; original weight identity requires full SHA-256 verification','files':files,'replacements':replacements,'inference_config_sha256':sha(ROOT/'src/inference/sub_config.json')}
def verify(root,manifest):
 data=json.loads(Path(manifest).read_text())
 if data.get('schema')!=1 or data.get('kind')!='rebuilt':raise ValueError('invalid rebuilt manifest schema')
 files=data.get('files',{})
 if not isinstance(files,dict) or required_paths()-set(files):raise ValueError('manifest omits required model files')
 if data.get('inference_config_sha256')!=sha(ROOT/'src/inference/sub_config.json'):raise ValueError('fusion configuration changed since manifest creation')
 for name,digest in files.items():
  p=PurePosixPath(name)
  if len(p.parts)<2 or p.parts[0] not in MEMBERS or '..' in p.parts or '\\' in name:raise ValueError('invalid model manifest path')
  if not isinstance(digest,str) or len(digest)!=64 or sha(Path(root)/name)!=digest:raise ValueError('model hash mismatch: '+name)
 if set(n for n,_ in paths(root))!=set(files):raise ValueError('model file inventory differs from manifest')
 return {'mode':'rebuilt','manifest_sha256':sha(manifest),'files':len(files)}
