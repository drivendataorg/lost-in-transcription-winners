#!/usr/bin/env python3
"""Turn the DS-3 release from Mozilla Data Collective (synthetic TTS voices, before voice conversion) back into the
input manifest that `vc_konversi.py` expects (the format of the original TTS run `synaudio_es 20260924T0515a2`).

The MDC release keeps the original TTS file names, audio and transcripts unchanged, so the rebuilt manifest is
identical to the original one for these 2,233 clips (verified: 0 differences in audio name, text, ref, duration,
conversation, turn role and persona). Running vc_es -> kesulitan_es (K = g1) -> saring_es on it rebuilds the
voice-converted training copy. Persona -> target speaker is a fixed hash of the persona name (vc_konversi.py), and
the acoustic step seeds every random choice with the clip name (sesuaikan_audio.py), so words, target voices,
timing and noise are reproduced. Background voices are drawn from the converted pool; the original pool also held
86 utterances that the child-voice filter removed later, so background mixtures in some clips can differ.

Usage: ds3_dari_mdc.py <extracted ds3_synthetic_es_en_no_vc/> <out_manifest.jsonl>
"""
import json, os, sys

src, out = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(os.path.join(src, 'manifest.jsonl'), encoding='utf-8') if l.strip()]
with open(out, 'w', encoding='utf-8') as f:
    for r in rows:
        wav = os.path.abspath(os.path.join(src, r['audio']))
        assert os.path.isfile(wav), wav
        f.write(json.dumps({'audio': wav, 'text': 'language English<asr_text>' + r['transcript'], 'prompt': '',
                            'ref': r['transcript'], 'tag': 'syn_llm', 'duration': r['duration'],
                            'convo': r['conversation'], 'spk': r['turn_role'], 'persona': r['tts_persona']},
                           ensure_ascii=False) + '\n')
print(f'{len(rows)} clips -> {out}')
