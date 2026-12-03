"""Merge a PEFT LoRA adapter into Whisper and convert it to CTranslate2 FP16."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--adapter',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--dtype',choices=['float16','bfloat16'],required=True);a=p.parse_args()
if a.out.exists():p.error('output exists')
a.out.mkdir(parents=True)
import torch
from transformers import WhisperForConditionalGeneration,WhisperProcessor
from peft import PeftModel
dtype=getattr(torch,a.dtype)
base=WhisperForConditionalGeneration.from_pretrained(a.base,torch_dtype=dtype,local_files_only=True)
model=PeftModel.from_pretrained(base,str(a.adapter),is_trainable=False)
merged=model.merge_and_unload().to(torch.float16)
hf=a.out/'hf';ct2=a.out/'ct2'
merged.save_pretrained(hf,safe_serialization=True)
WhisperProcessor.from_pretrained(a.base,local_files_only=True).save_pretrained(hf)
del base,model,merged
converter='ct2-transformers-converter.exe' if os.name=='nt' else 'ct2-transformers-converter'
command=[str(Path(sys.executable).parent/converter),'--model',str(hf),'--output_dir',str(ct2),'--quantization','float16','--copy_files','tokenizer.json','preprocessor_config.json']
r=subprocess.run(command,check=False)
if r.returncode:sys.exit(r.returncode)
for x in sorted(ct2.iterdir()):
 if x.is_file():
  h=hashlib.sha256()
  with x.open('rb') as f:
   for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
  print(x.name,h.hexdigest(),flush=True)
