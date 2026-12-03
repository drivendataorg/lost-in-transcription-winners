"""Referensi fidelitas utk port omni LLM 7B_v2: (1) dump kunci/bentuk checkpoint + config; (2) transkrip 6 klip dev (2/varian) dgn pipeline asli (CPU fp32);
(3) tangkap tensor antara via hook: keluaran encoder_proj (embedding audio) & logit langkah-1 final_proj per klip; (4) id bahasa & token khusus. Resume: skip-done bila out/REF-DONE ada."""
import os, sys, json, time, glob, torch
from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
OUT='out'; os.makedirs(OUT,exist_ok=True)
def log(*a): print(f'[{time.strftime("%H:%M:%S")}]',*a,flush=True)
torch.set_num_threads(max(8,torch.get_num_threads()))
t0=time.time(); pipe=ASRInferencePipeline('omniASR_LLM_7B_v2',device='cpu',dtype=torch.float32); m=pipe.model; log('pipeline dimuat',round(time.time()-t0),'s')
sd=m.state_dict(); open(f'{OUT}/keys.txt','w').write('\n'.join(f'{k}\t{tuple(v.shape)}\t{v.dtype}' for k,v in sd.items())); log('kunci',len(sd))
info={'encoder_stacking':getattr(m,'encoder_stacking',None),'lang_embeddings_p':getattr(m,'lang_embeddings_p',None),'n_special':getattr(m,'n_special_tokens',None),
      'special_lid_marker':m.special_tokens.lid_marker,'bos':m.target_vocab_info.bos_idx,'eos':m.target_vocab_info.eos_idx,'pad':m.target_vocab_info.pad_idx,'unk':m.target_vocab_info.unk_idx,'vocab':m.target_vocab_info.size,
      'text_frontend':str(m.text_frontend),'encoder_proj':str(m.encoder_proj),'final_proj':str(m.final_proj),'lang_embeddings':str(m.lang_embeddings),'model_type':str(getattr(m,'model_type',None)),
      'beam_cfg':str(pipe.beam_search_generator.config) if pipe.beam_search_generator else None}
try:
    from omnilingual_asr.models.wav2vec2_llama.syntax import lang_id_getter; lm=m.lang_mapping if hasattr(m,'lang_mapping') else None
    info['lang_ids']={l:lang_id_getter(lm,l) for l in ('azz_Latn','nhw_Latn','nhi_Latn')} if lm else 'lang_mapping tak ada'
except Exception as e: info['lang_ids_err']=repr(e)[:200]
try: info['decoder']=str(m.decoder)[:3000]; info['frontend']=str(m.encoder_frontend)[:2000]; info['encoder_layer0']=str(m.encoder.layers[0])[:2000]; info['encoder_n']=len(m.encoder.layers)
except Exception as e: info['struct_err']=repr(e)[:200]
json.dump(info,open(f'{OUT}/info.json','w'),indent=1,default=str); log('info',{k:info[k] for k in ('special_lid_marker','bos','eos','vocab','lang_ids') if k in info})
# hook
cap={}
def h_proj(mod,inp,out): cap.setdefault('audio_emb',[]).append(out.detach().float().cpu())
def h_final(mod,inp,out): cap.setdefault('logits',[]).append(out.detach().float().cpu())
m.encoder_proj.register_forward_hook(h_proj); m.final_proj.register_forward_hook(h_final)
rows=[l.rstrip('\n').split('\t') for l in open('ref_klip.tsv',encoding='utf-8') if l.strip()]; assert rows, 'ref_klip.tsv kosong'; assert all(os.path.exists(f'clips/{r[0]}') for r in rows), 'klip referensi tidak ada'
with open(f'{OUT}/ref_omni.tsv','w',encoding='utf-8') as o:
    for i,(w,lang,ref) in enumerate(rows):
        cap.clear(); t0=time.time(); hyp=pipe.transcribe([f'clips/{w}'],lang=[f'{lang}_Latn'],batch_size=1)[0]
        log(f'DENYUT {i+1}/{len(rows)} {w[:8]} {lang} {round(time.time()-t0)}s | hyp: {hyp[:80]}')
        o.write(f'{w}\t{lang}\t{hyp}\n'); o.flush()
        torch.save({'audio_emb':cap.get('audio_emb'),'logits':cap.get('logits')[:3] if cap.get('logits') else None,'n_logit_calls':len(cap.get('logits',[]))},f'{OUT}/antara_{i}.pt')
open(f'{OUT}/REF-DONE','w').write('ok'); log('REF-DONE')
