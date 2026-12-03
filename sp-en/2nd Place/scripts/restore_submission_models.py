"""Restore all 41 original model payloads from a verified self-contained submission ZIP."""
from __future__ import annotations
import argparse,hashlib,io,json,zipfile
from pathlib import Path,PurePosixPath
ROOT=Path(__file__).resolve().parents[1]
MEMBERS={"fw-large-v3-spen-v2b","fw-large-v3-spen-s1","fw-large-v3-spen-dev10","fw-large-v3-turbo-spen-ft","omni-ctc-1b-spen-oall","parakeet-tdt-0.6b-v3-onnx","qwen3-asr-1.7b"}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def restore(archive,models_dir,expected_sha=None):
 out=models_dir.resolve();stage=out.with_name(out.name+'.restoring')
 if stage.exists():raise ValueError('restoration staging directory already exists')
 keep={}
 if out.exists():
  if out.is_symlink() or not out.is_dir():raise ValueError('output must be a directory')
  for p in out.iterdir():
   if p.name not in ('README.md','.gitkeep') or not p.is_file() or p.is_symlink():raise ValueError('output already contains models or other files; choose a fresh directory')
   keep[p.name]=p.read_bytes()
 digest=sha(archive)
 if expected_sha and digest.lower()!=expected_sha.lower():raise ValueError('archive SHA-256 mismatch')
 expected=json.loads((ROOT/'configs/model_hashes_3378.json').read_text())
 hashes={};total=0
 stage.mkdir(parents=True)
 def extract(z):
  nonlocal total
  for info in z.infolist():
   name=PurePosixPath(info.filename)
   if info.is_dir() or not name.parts or name.parts[0]!='models':continue
   if len(name.parts)<3 or name.parts[1] not in MEMBERS or '..' in name.parts or '\\' in info.filename:raise ValueError('invalid model archive path')
   rel=PurePosixPath(*name.parts[1:]).as_posix()
   if rel in hashes:raise ValueError('duplicate model file')
   total+=info.file_size
   if total>30_000_000_000:raise ValueError('unexpected uncompressed model size')
   dst=stage/rel
   if not dst.resolve().is_relative_to(stage.resolve()):raise ValueError('archive path escapes output')
   dst.parent.mkdir(parents=True,exist_ok=True);h=hashlib.sha256()
   with z.open(info) as src,dst.open('xb') as f:
    for b in iter(lambda:src.read(4*1024*1024),b''):h.update(b);f.write(b)
   hashes[rel]=h.hexdigest()
 with zipfile.ZipFile(archive) as z:
  extract(z)
  b=z.getinfo('bundle.zip')
  if b.file_size>256*1024*1024:raise ValueError('unexpected bundle size')
  with zipfile.ZipFile(io.BytesIO(z.read(b))) as inner:extract(inner)
 for rec in expected:
  if not hashes.get(rec['path'],'').startswith(rec['sha256_prefix']):raise ValueError('missing or mismatched model: '+rec['path'])
 from source_profiles import manifest
 original=manifest()['models']
 if set(hashes)!=set(original) or any(hashes[n]!=rec['sha256'] for n,rec in original.items()):raise ValueError('original full SHA-256 inventory mismatch')
 (stage/'SHA256SUMS').write_text(''.join(f'{h}  {n}\n' for n,h in sorted(hashes.items())),encoding='utf8')
 result={'archive_sha256':digest,'files':len(hashes),'bytes':total,'logged_prefixes_match':len(expected),'full_original_hashes_match':len(original),'status':'original model payloads; repacked container is not the historical ZIP bytes'}
 (stage/'RESTORE.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
 for name,data in keep.items():(stage/name).write_bytes(data)
 # Only an empty/documentation-only original directory is replaced; protect changes made during extraction.
 if out.exists():
  if {p.name for p in out.iterdir()}!=set(keep) or any((out/n).read_bytes()!=b for n,b in keep.items()):raise ValueError('output changed during restore')
  for n in keep:(out/n).unlink()
  out.rmdir()
 assert stage.resolve().parent==out.parent.resolve()
 stage.rename(out)
 return result

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True);p.add_argument('--models-dir',type=Path,required=True);p.add_argument('--expected-sha256');a=p.parse_args()
 try:print(json.dumps(restore(a.archive,a.models_dir,a.expected_sha256),indent=2));return 0
 except (OSError,ValueError,KeyError,zipfile.BadZipFile) as e:p.exit(2,str(e)+'\n')
if __name__=='__main__':raise SystemExit(main())
