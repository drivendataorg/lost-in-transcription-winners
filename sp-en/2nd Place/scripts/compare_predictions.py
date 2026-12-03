"""Paired WER comparison with a fixed-seed bootstrap over whole conversations."""
import argparse,csv,hashlib,importlib.util,json
from pathlib import Path
import numpy as np
import jiwer

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ('references','baseline','candidate','groups','official-score','report'):p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--replicates',type=int,default=2000);a=p.parse_args()
 if a.replicates<100:p.error('at least 100 bootstrap replicates required')
 def table(path,column):
  with path.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
  result={r['audio_filename']:r[column] for r in rows}
  if len(result)!=len(rows) or not result:raise ValueError('duplicate IDs or empty file')
  return result
 ref,base,cand,groups=[table(getattr(a,n),c) for n,c in (('references','transcript'),('baseline','transcript'),('candidate','transcript'),('groups','convo_id'))]
 if not (ref.keys()==base.keys()==cand.keys()==groups.keys()):raise ValueError('IDs differ')
 spec=importlib.util.spec_from_file_location('score',a.official_score);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 totals={g:np.zeros(3,dtype=np.int64) for g in sorted(set(groups.values()))};different=[]
 for key in sorted(ref):
  r=mod.normalize_text(ref[key]);b=mod.normalize_text(base[key]);c=mod.normalize_text(cand[key])
  rb=jiwer.process_words(r,b);rc=jiwer.process_words(r,c)
  words=rb.hits+rb.substitutions+rb.deletions
  totals[groups[key]] += (words,rb.substitutions+rb.deletions+rb.insertions,rc.substitutions+rc.deletions+rc.insertions)
  if b!=c:different.append(key)
 t=np.stack(list(totals.values()));words,eb,ec=t.sum(0)
 if words<=0:raise ValueError('no reference words')
 rng=np.random.default_rng(0);sample=t[rng.integers(0,len(t),size=(a.replicates,len(t)))].sum(1)
 if (sample[:,0]==0).any():raise ValueError('bootstrap sample with zero reference words')
 delta=(sample[:,2]-sample[:,1])/sample[:,0]
 result={'clips':len(ref),'groups':len(t),'baseline_wer':float(eb/words),'candidate_wer':float(ec/words),
  'delta_candidate_minus_baseline':float((ec-eb)/words),'reference_words':int(words),
  'bootstrap':{'seed':0,'replicates':a.replicates,'unit':'conversation','percentile_95_delta':np.quantile(delta,[.025,.975]).tolist()},
  'different_normalized_clips':different,'group_counts':{g:v.tolist() for g,v in totals.items()},
  'hashes':{n:hashlib.sha256(getattr(a,n).read_bytes()).hexdigest() for n in ('references','baseline','candidate','groups','official_score')},
  'caveat':'selection-panel comparison, not a blind test; with only four conversations bootstrap precision is limited; does not reproduce private WER'}
 a.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
