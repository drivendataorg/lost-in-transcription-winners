"""Reject degraded fusion, empty output or incomplete row coverage after inference."""
import argparse,ast,csv,hashlib,json,re
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
for n in ("log","data","predictions","report"):p.add_argument("--"+n,type=Path,required=True)
a=p.parse_args();result={"complete_fusion":False}
try:
 text=a.log.read_text(encoding="utf8",errors="replace")
 required=["fusion: applied (members v2b, s1, dev10, turbo_ft, parakeet_zs, qwen3asr_zs, omni_en;", "clips kept ROVER for member failures: 0 {}"]
 if not all(x in text for x in required) or "fused_empty_kept_rover" in text:raise ValueError("full healthy seven-member fusion not confirmed")
 summaries=re.findall(r'health: (\{[^\r\n]*\}); decode_errors: (\{[^\r\n]*\})',text)
 if len(summaries)!=1:raise ValueError('missing or ambiguous final health summary')
 health,errors=(ast.literal_eval(value) for value in summaries[0])
 recoverable={'vad_empty_redecodes','turbo_ft:vad_empty_redecodes'}
 if not isinstance(health,dict) or not isinstance(errors,dict) or errors:raise ValueError('decode errors or invalid health summary')
 if any(k not in recoverable or type(v) is not int or v<0 for k,v in health.items()):raise ValueError('unresolved empty output or fallback health event')
 result['successful_vad_redecodes']=health
 metadata=a.data/"test_metadata.csv"
 if not metadata.exists():metadata=a.data/"submission_format.csv"
 with metadata.open(encoding="utf-8-sig",newline="") as f:expected=[r["audio_filename"] for r in csv.DictReader(f)]
 with a.predictions.open(encoding="utf-8-sig",newline="") as f:
  reader=csv.DictReader(f)
  if reader.fieldnames!=["audio_filename","transcript"]:raise ValueError("invalid prediction columns")
  rows=list(reader)
 ids=[r["audio_filename"] for r in rows]
 if len(ids)!=len(set(ids)) or len(expected)!=len(set(expected)) or set(ids)!=set(expected):raise ValueError("IDs differ or contain duplicates")
 if any(not r["transcript"].strip() for r in rows):raise ValueError("empty transcript")
 result.update(complete_fusion=True,clips=len(rows),log_sha256=hashlib.sha256(a.log.read_bytes()).hexdigest(),predictions_sha256=hashlib.sha256(a.predictions.read_bytes()).hexdigest())
except (OSError,ValueError,SyntaxError,KeyError,csv.Error) as e:result["error"]=str(e)
a.report.parent.mkdir(parents=True,exist_ok=True)
a.report.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8");print(json.dumps(result,indent=2))
raise SystemExit(0 if result["complete_fusion"] else 1)
