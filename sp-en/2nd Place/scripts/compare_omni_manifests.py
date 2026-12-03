"""Compare generated manifests with original manifests, including every field and row order."""
import argparse, csv, hashlib, json
from pathlib import Path

def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        reader=csv.DictReader(f)
        rows=list(reader)
        if len({r["utt_id"] for r in rows}) != len(rows): raise ValueError(f"duplicate IDs: {p}")
        return reader.fieldnames,rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generated",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    a=p.parse_args();result={};ok=True
    for name in ("miami_train.csv","holdout.csv","comp_dev_spen.csv"):
        g,r=a.generated/name,a.reference/name
        gf,gr=read(g);rf,rr=read(r)
        gb={x["utt_id"]:x for x in gr};rb={x["utt_id"]:x for x in rr}
        diffs={k:sum(gb[i].get(k)!=rb[i].get(k) for i in gb.keys()&rb.keys()) for k in set(gf)|set(rf)}
        same=set(gb)==set(rb) and gf==rf and not any(diffs.values()) and [x["utt_id"] for x in gr]==[x["utt_id"] for x in rr]
        result[name]={"generated_rows":len(gr),"reference_rows":len(rr),"all_fields_and_order_match":same,"field_differences":diffs,"generated_sha256":hashlib.sha256(g.read_bytes()).hexdigest(),"reference_sha256":hashlib.sha256(r.read_bytes()).hexdigest()}
        ok &= same
    a.report.parent.mkdir(parents=True,exist_ok=True)
    a.report.write_text(json.dumps({"all_match":ok,"manifests":result},indent=2)+"\n",encoding="utf8")
    print(json.dumps(result,indent=2));return 0 if ok else 1
if __name__=="__main__":raise SystemExit(main())
