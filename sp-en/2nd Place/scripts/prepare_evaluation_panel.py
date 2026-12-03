"""Create a separate evaluation view of the Miami selection panel, without recutting audio."""
import argparse,csv,hashlib,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--manifests',type=Path,default=ROOT/'data/processed/manifests')
 p.add_argument('--audio-root',type=Path,default=ROOT/'data/interim')
 p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 if os.name=='nt':p.error('run in WSL/Linux for audio symlinks')
 if a.out.exists():p.error('output already exists')
 def rows(name):
  with (a.manifests/name).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
 train,holdout=rows('miami_train.csv'),rows('holdout.csv')
 excluded=set((ROOT/'configs/miami_holdout_convos.txt').read_text().split())
 ids=[r['utt_id'] for r in holdout]
 if len(ids)!=564 or len(set(ids))!=564:raise ValueError('expected 564 unique holdout IDs')
 if set(r['convo_id'] for r in holdout)!=excluded:raise ValueError('holdout conversations differ')
 if excluded & {r['convo_id'] for r in train} or set(ids)&{r['utt_id'] for r in train}:raise ValueError('train/holdout overlap')
 items=[]
 for r in holdout:
  if not r['path'].startswith('AUDIO/'):raise ValueError('unknown audio path convention')
  relative=Path(r['path'][6:]);source=(a.audio_root/relative).resolve()
  if len(relative.parts)!=2 or relative.parts[0]!='miami16k' or '..' in relative.parts or '\\' in str(relative):raise ValueError('invalid Miami path')
  if not source.is_relative_to((a.audio_root/'miami16k').resolve()) or not source.is_file():raise ValueError('audio missing or outside Miami root')
  filename=r['utt_id']+source.suffix
  if Path(filename).name!=filename:raise ValueError('unsafe ID')
  items.append((filename,source,r))
 clips=a.out/'clips';clips.mkdir(parents=True)
 for name,source,_ in items:(clips/name).symlink_to(source)
 for name,fields,data in (
  ('test_metadata.csv',['audio_filename'],[{'audio_filename':n} for n,_,_ in items]),
  ('references.csv',['audio_filename','transcript'],[{'audio_filename':n,'transcript':r['text_raw']} for n,_,r in items]),
  ('groups.csv',['audio_filename','convo_id'],[{'audio_filename':n,'convo_id':r['convo_id']} for n,_,r in items])):
  with (a.out/name).open('w',encoding='utf8',newline='') as f:
   w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
 report={'clips':564,'conversations':sorted(excluded),'reference_field':'text_raw',
  'role':'miami-selection','overlap_training_ids':0,'overlap_training_conversations':0,
  'caveat':'held out from weight training, used for model/fusion selection; not independent or private test',
  'manifest_sha256':{n:hashlib.sha256((a.manifests/n).read_bytes()).hexdigest() for n in ('miami_train.csv','holdout.csv')}}
 (a.out/'provenance.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
