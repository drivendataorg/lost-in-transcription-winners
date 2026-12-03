"""Strict row validation and WER using the supplied official scorer's normalizer."""
import argparse,csv,hashlib,importlib.util,json
from pathlib import Path

def table(p):
 with p.open(encoding="utf-8-sig",newline="") as f:
  r=csv.DictReader(f)
  if not {"audio_filename","transcript"} <= set(r.fieldnames or []):raise ValueError("invalid columns")
  rows=list(r)
 d={x["audio_filename"]:x["transcript"] for x in rows}
 if len(d)!=len(rows):raise ValueError("duplicate IDs")
 return d

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for x in ("references","predictions","official-score","report"):p.add_argument("--"+x,type=Path,required=True)
 p.add_argument('--dataset-role', choices=('dev-seen','miami-selection','independent'), default='dev-seen')
 a=p.parse_args();ref,pred=table(a.references),table(a.predictions)
 if set(ref)!=set(pred):raise ValueError("prediction IDs do not match references exactly")
 if any(not x.strip() for x in pred.values()):raise ValueError("blank transcript")
 spec=importlib.util.spec_from_file_location("official_score",a.official_score);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 import jiwer,numpy as np
 ids=sorted(ref);r=[ref[i] for i in ids];q=[pred[i] for i in ids]
 score=mod._word_error_rate(np.array(q).reshape(-1,1),np.array(r).reshape(-1,1),mod.normalize_text)
 aligned=jiwer.process_words([mod.normalize_text(x) for x in r],[mod.normalize_text(x) for x in q])
 assert score==aligned.wer
 def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
 caveats={'dev-seen':'complete dev includes training data for final models; diagnostic only, not private WER',
          'miami-selection':'Miami conversations excluded from weight training but used for model/fusion selection; not a blind test or private WER',
          'independent':'independence is a caller-supplied assertion; inspect split provenance; not the original private test'}
 result={"clips":len(ids),"wer":score,"errors":aligned.substitutions+aligned.deletions+aligned.insertions,"reference_words":aligned.hits+aligned.substitutions+aligned.deletions,"hashes":{n:sha(getattr(a,n)) for n in ("references","predictions","official_score")},"dataset_role":a.dataset_role,"caveat":caveats[a.dataset_role]}
 a.report.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8");print(json.dumps(result,indent=2))
if __name__=="__main__":main()
