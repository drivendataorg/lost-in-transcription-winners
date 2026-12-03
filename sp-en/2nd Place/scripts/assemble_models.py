"""Assemble a separate, full-hash-labelled model set for new training experiments."""
import argparse,json,os
from pathlib import Path
from model_integrity import MEMBERS,create
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--baseline',type=Path,default=ROOT/'models');p.add_argument('--replace',action='append',default=[],metavar='MEMBER=DIR');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
if os.name=='nt':p.error('run in WSL/Linux to create directory symlinks')
if a.out.exists():p.error('output exists')
replacements={}
for value in a.replace:
 name,path=value.split('=',1)
 if name not in MEMBERS or name in replacements:p.error('unknown or duplicated member')
 replacements[name]=str(Path(path).resolve())
sources={n:Path(replacements.get(n,str(a.baseline/n))).resolve() for n in MEMBERS}
if any(not p.is_dir() for p in sources.values()):p.error('model source missing')
a.out.mkdir(parents=True)
for name,path in sources.items():(a.out/name).symlink_to(path,target_is_directory=True)
manifest=create(a.out,replacements)
(a.out/'model-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(a.out/'model-manifest.json')
