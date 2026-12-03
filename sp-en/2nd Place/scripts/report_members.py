"""Score all captured ensemble members and verify CPU fusion replay against the recorded final hypotheses."""
import argparse,csv,hashlib,importlib.util,json,sys
from pathlib import Path
import jiwer
ROOT=Path(__file__).resolve().parents[1]

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for n in ('dump','references','official-score','report'):p.add_argument('--'+n,type=Path,required=True)
 p.add_argument('--markdown',type=Path);p.add_argument('--dataset-role',choices=('dev-seen','miami-selection'),required=True)
 a=p.parse_args()
 with a.references.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 ref={r['audio_filename']:r['transcript'] for r in rows}
 if len(ref)!=len(rows) or not ref:raise ValueError('reference IDs must be unique and nonempty')
 d=json.loads(a.dump.read_text());cfg=json.loads((ROOT/'src/inference/sub_config.json').read_text())
 sys.path.insert(0,str(ROOT/'src/inference'));from postproc import apply
 from cn_fuse import fuse_clip
 raw={**d['core'],**d['members']};mapping=cfg['optional']['fusion']['members'];fz=cfg['optional']['fusion']
 if len(raw)!=7 or set(raw)!={s for _,s in mapping}:raise ValueError('seven distinct members required')
 allmaps=[*raw.values(),d['pivot_raw'],d['rover'],d['fused']]
 if any(x.keys()!=ref.keys() for x in allmaps):raise ValueError('member/reference coverage differs')
 cn={key:fuse_clip(d['pivot_raw'][key],{name:raw[src][key] for name,src in mapping},fz['params'],fz.get('pivot','rover3')) for key in ref}
 replay={key:apply(value,cfg['post']) for key,value in cn.items()}
 if replay!=d['fused']:raise ValueError('CPU fusion replay differs from captured final hypotheses')
 if {key:apply(value,cfg['post']) for key,value in d['pivot_raw'].items()}!=d['rover']:raise ValueError('ROVER postprocessing replay differs')
 spec=importlib.util.spec_from_file_location('official_score',a.official_score);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 refs=[mod.normalize_text(ref[k]) for k in sorted(ref)];result={}
 for name,hyps,already_post in [*[(n,h,False) for n,h in raw.items()],('ROVER3',d['pivot_raw'],False),('CN',cn,False)]:
  measures={}
  for variant in ('raw','post'):
   texts=[mod.normalize_text(apply(hyps[k],cfg['post']) if variant=='post' else hyps[k]) for k in sorted(ref)]
   aligned=jiwer.process_words(refs,texts)
   measures[variant]={'wer':aligned.wer,'errors':aligned.substitutions+aligned.deletions+aligned.insertions,
    'reference_words':aligned.hits+aligned.substitutions+aligned.deletions,'empty_hypotheses':sum(not t.strip() for t in texts)}
  result[name]=measures
 caveat='Dev includes training examples; diagnostic only, not private WER.' if a.dataset_role=='dev-seen' else 'Miami was used for model/fusion selection; not a blind test or private WER.'
 report={'clips':len(ref),'dataset_role':a.dataset_role,'caveat':caveat,'cpu_fusion_replay_identical_clips':len(replay),
  'members':result,'sha256':{n:hashlib.sha256(getattr(a,n).read_bytes()).hexdigest() for n in ('dump','references','official_score')}}
 a.report.write_text(json.dumps(report,indent=2)+'\n')
 if a.markdown:
  lines=['# Captured ensemble metrics','',caveat,'',f"{len(ref)} clips. CPU replay reproduces all recorded final CN hypotheses. No new GPU decoding was performed.",'',
   '| System | WER raw | WER after I/iprotect/apos | Errors after post |','|---|---:|---:|---:|']
  for name,v in result.items():lines.append(f"| {name} | {v['raw']['wer']:.8f} | {v['post']['wer']:.8f} | {v['post']['errors']} / {v['post']['reference_words']} |")
  lines+=['','Raw means the captured member text before the three final rules; CN already includes its historical token normalization. Member scores do not establish ensemble improvements.','',f"Input dump SHA-256: `{report['sha256']['dump']}`."]
  a.markdown.write_text('\n'.join(lines)+'\n')
 print(json.dumps({'clips':len(ref),'cpu_fusion_replay_identical_clips':len(replay),'CN_WER':result['CN']['post']['wer']},indent=2))
if __name__=='__main__':main()
