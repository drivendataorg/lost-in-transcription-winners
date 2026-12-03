"""Select deterministic short real-audio rows for a training execution smoke test."""
import argparse,csv
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--source",type=Path,default=Path("data/processed/manifests"))
p.add_argument("--out",type=Path,required=True)
a=p.parse_args()
if a.out.exists():p.error("output exists")
selected={}
for name,n in (("miami_train",4),("comp_dev_spen",4),("holdout",2)):
 with (a.source/(name+".csv")).open(encoding="utf8",newline="") as f:
  r=csv.DictReader(f);fields=r.fieldnames;rows=[x for x in r if 2<=float(x["duration"])<=5][:n]
 if len(rows)!=n:p.error("not enough eligible audio rows")
 selected[name]=(fields,rows)
a.out.mkdir(parents=True)
for name,(fields,rows) in selected.items():
 with (a.out/(name+".csv")).open("w",encoding="utf8",newline="") as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 print(name,len(rows))
