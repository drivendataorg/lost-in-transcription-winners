#!/usr/bin/env python3
"""Bangun berkas PROMPT (jsonl: id, prompt, seed) utk pabrik teks Gemma 4 (llama-server, klien p5_klien.py salinan jv).
Isi prompt = konstanta & `prompt_convo` yang DIPINDAH apa adanya dari jobs/teks_es/buat_teks.py (mesin Qwen3-8B, 23 Sep, kini arsip),
dgn SATU tambahan dari pelajaran jv 4 Sep ("kuota kata memaksa confetti-switching; campur kode asli bergerak per-KLAUSA"):
baris aturan beralih di batas klausa/frasa, bukan sisipan satu kata. HANYA statistik yang dicetak.
Pakai: prompt_teks.py --n 200 --giliran 12 --out prompts.jsonl [--seed 20260923]"""
import argparse
import json
import random

# pita porsi Spanyol + bobot = sebaran devset terukur (20/29/40/34/30 dari 155 klip)
PITA = [((0.00, 0.10), 20), ((0.10, 0.30), 29), ((0.30, 0.50), 40), ((0.50, 0.70), 34), ((0.70, 1.00), 30)]
TOPIK = [
    'weekend plans and what everyone is bringing to a family barbecue',
    'a job interview that went badly and what to do next',
    'kids starting school, teachers and homework',
    'a car that keeps breaking down and the mechanic bill',
    'cooking a family recipe and missing ingredients',
    'a trip back home to visit abuela and flight prices',
    'a neighbour who plays music too loud at night',
    'saving money, rent going up, and moving apartments',
    'a doctor appointment and waiting rooms',
    'a birthday party, decorations and who is invited',
    'a movie or series everyone is watching',
    'the weather, a storm last night and the power going out',
    'a new phone, the contract and whether it was worth it',
    'a friend getting married and what to wear',
    'work schedule changes and asking for a day off',
    'a package that never arrived and calling customer service',
]
SIS = ('You write realistic transcripts of casual WhatsApp voice notes between two bilingual Latino friends in Miami '
       'who code-switch between Spanish and English inside the same sentence, the way real Spanglish speakers do.')
# MEKANISME KEBARUAN (cara jv membuat LLM menulis yang belum pernah ada: `template_cs.json` + DAFTAR TOPIK/ENTITAS).
# Tanpa entitas, LLM mendaur ulang frasa yang sama; dgn nama/tempat/benda yang diundi, tiap percakapan punya isi berbeda
# dan memaksa kosakata baru muncul. Entitas sengaja khas Miami-Latino agar tetap di dalam domain.
NAMA = ('Yamilet Osvaldo Maribel Yandel Dayana Reinaldo Marisol Ariel Yoandry Neyda Ubaldo Idalmis Lisbet Ramoncito '
        'Anabel Yosvani Caridad Eliecer Odalys Yuniel').split()
TEMPAT = ['Hialeah', 'Westchester', 'Kendall', 'Doral', 'Little Havana', 'Coral Way', 'Opa-locka',
          'Sweetwater', 'Miami Lakes', 'Flagler', 'Calle Ocho', 'Homestead', 'Brickell', 'Allapattah']
BENDA = ['el Publix', 'la ventanita', 'el cafecito', 'la guagua', 'el seguro', 'la factura de la luz',
         'el papeleo', 'la cita del dentista', 'el mofongo', 'la croqueta', 'el pastelito', 'el bonche',
         'la pelota', 'el turno en la clínica', 'el troque', 'la yuca frita']


CONTOH = [
    ("A: Oye, ¿tú sabes qué pasó ayer con el carro? I was driving to work and the thing just died on me, "
     "así que tuve que llamar a la grúa y esperar como una hora."),
    ("B: No me digas, that's exactly what happened to my brother last month. Le costó como ochocientos dólares "
     "arreglarlo, and he still says the mechanic ripped him off."),
    ("A: Bueno, por lo menos tú tienes seguro, right? I keep telling my mom que hay que revisar el motor cada seis "
     "meses but she never listens to me."),
]


def prompt_convo(topik, giliran, pita, rng):
    """Satu permintaan = satu percakapan.
    PELAJARAN RUN 1553tk (GAGAL 2/7): instruksi "sekitar X % kata dalam bahasa Spanyol" DIABAIKAN model —
    ia menulis giliran MONOLINGUAL (85,3 % Spanyol rata-rata, hanya 1,7 % giliran campur, 0 titik pindah median,
    run 20/26 kata). LLM menafsirkan persen sebagai "kadang pakai Spanyol", bukan pergantian DI DALAM kalimat.
    Perbaikan: (a) instruksi MEKANIS berbasis STRUKTUR RUN — mulai di bahasa apa, berapa kali berpindah, panjang run —
    bukan persen; (b) CONTOH GAYA few-shot yang memperlihatkan pergantian di tengah kalimat; (c) larangan eksplisit
    menulis giliran satu-bahasa. Sasaran dari otopsi devset: ±2 titik pindah/giliran, run 8–10 kata per bahasa."""
    ent = (f'Use these specific names, places and things naturally (do not explain them): '
           f'{", ".join(rng.sample(NAMA, 3))}; {", ".join(rng.sample(TEMPAT, 2))}; '
           f'{", ".join(rng.sample(BENDA, 2))}.\n')
    baris = []
    for i in range(giliran):
        mulai = rng.choice(['English', 'Spanish'])
        n_pindah = rng.choices([1, 2, 3, 4], weights=[25, 40, 25, 10])[0]
        kata = max(10, min(80, int(round(rng.gauss(28, 13)))))
        baris.append(f'  turn {i+1} (speaker {"A" if i % 2 == 0 else "B"}): about {kata} words, start in {mulai}, '
                     f'switch language {n_pindah} time(s) mid-sentence, each stretch about 8-10 words long')
    contoh = '\n'.join(CONTOH)
    return (
        f'Write a {giliran}-turn voice-note conversation about: {topik}.\n' + ent +
        'STYLE EXAMPLE (this is the mixing pattern you must copy — notice the switches happen INSIDE sentences):\n'
        f'{contoh}\n\n'
        'Rules:\n'
        '- Each turn is ONE voice note by ONE speaker, written as plain spoken text.\n'
        '- Speakers alternate A, B, A, B.\n'
        '- NEVER write a turn entirely in one language. Every turn must contain BOTH English and Spanish.\n'
        '- Switch language in the MIDDLE of sentences, not between sentences.\n'
        '- Switch at natural clause or phrase boundaries (a whole phrase in the other language), not by inserting single words.\n'
        '- Use correct Spanish spelling with accents (á é í ó ú ñ) and occasionally ¿ or ¡.\n'
        "- Use straight apostrophes (don't, I'm), normal sentence punctuation, no emoji, no stage directions.\n"
        '- Natural spoken style: fillers like uh, um, eh are fine. No translations, no explanations.\n'
        'Per-turn plan:\n' + '\n'.join(baris) + '\n\n'
        'Output EXACTLY the turns, one per line, in the form:\n'
        'A: <text>\nB: <text>\n'
    )




# ===================== V2 (24 Sep, perintah user "otopsi sintesis … buat semirip mungkin dengan spesifikasi devset") =====================
# OTOPSI (harness/otopsi_sintesis.py + otopsi_galat.py): teks v1 bergaya TULISAN, devset = bicara spontan tertranskrip. Per 100 kata dev vs v1:
#   pengisi 1,00 (23,9 % giliran) vs 0,05 · penanda wacana 5,0 vs 1,7 · ulang kata 0,92 vs 0,01 · tanya 1,02 vs 0,23 · angka-KATA 1,00 vs 0,20
#   (digit 0,10 vs 0,23) · koma 1,2 vs 7,8 · seru 0,02 vs 0,16 · elipsis 0,52 vs 0 · kapital tengah-kalimat (nama) 1,1 % vs 4,1 %.
#   Galat model di dev: PENGISI = kategori tersulit (laju galat 31 %, 10,7 % seluruh galat; model tak tahu KAPAN transkriptor menulisnya).
#   Kata dev yg hilang di v1: ahorita, tamales, chiles, amor, hija, mensajes = register KELUARGA Latino (bukan hanya Kuba-Miami).
# V2 = aturan spontanitas eksplisit + hubungan & asal diundi + topik keluarga sehari-hari + nama jarang (sapaan keluarga) + contoh gaya baru
#   (ditulis sendiri, BUKAN kalimat devset).
SIS2 = ('You write VERBATIM transcripts of casual, spontaneous WhatsApp voice notes between two bilingual US Latinos who code-switch between '
        'Spanish and English inside the same sentence. It is transcribed speech, not polished writing: people hesitate, restart, use fillers, '
        'ask questions and ramble.')
RELASI = ['a mother and her adult daughter', 'two sisters', 'a husband and wife', 'two cousins', 'two best friends', 'a father and his son',
          'two coworkers who are close friends', 'a grandmother and her grandson', 'a brother and sister', 'two neighbours who are friends',
          'a couple who are dating', 'two comadres (close family friends)']
ASAL = ['Mexican-American in Texas', 'Mexican-American in California', 'Mexican-American in Chicago', 'Cuban-American in Miami',
        'Puerto Rican in New York', 'Puerto Rican in Orlando', 'Dominican in New York', 'Colombian in Miami', 'Venezuelan in Houston',
        'Salvadoran in Los Angeles', 'Honduran in New Orleans', 'Guatemalan in Atlanta']
TOPIK2 = TOPIK + [
    'what to cook for dinner tonight and who is picking up the tortillas', 'making tamales for the holidays with the whole family',
    'a sick kid who has to stay home from school', 'grandma calling from back home and the news from the family there',
    'sending money back home and the fees', 'church on Sunday and who is going', 'a quinceañera coming up and the dress',
    'the kids fighting over the tablet', 'a long day at work and being tired', 'grocery shopping, prices going up',
    'a telenovela or a show everyone in the family is watching', 'a baby shower and what gift to buy', 'a pet that got sick',
    'picking someone up from the airport', 'a fight with a partner and asking for advice', 'a funny thing that happened at a party',
    'planning a road trip and where to stop', 'fixing something in the house and calling a handyman', 'a new job and the boss',
    'soccer practice and the kids games', 'a recipe from mom that did not come out right', 'a doctor telling someone to eat healthier',
    'lost keys and being late', 'missing someone who moved away']
# V2.2 (24 Sep 11:40, dialek devset = MEKSIKO: ahorita 18, tamales, chiles en nogada, pozole, chamba, órale, híjole; Karibia 0) ⇒ bobot asal & petunjuk kosakata daerah
ASAL_MEX = ['Mexican-American in Texas', 'Mexican-American in California', 'Mexican-American in Chicago', 'Mexican-American in Arizona']
KOSA = {'Mexican': 'Mexican Spanish expressions (ahorita, órale, híjole, nomás, qué onda, chamba, platicar, mande, güey only between close friends)',
        'Cuban': 'Cuban Spanish expressions (chévere, asere, ahora mismo, qué bolá)', 'Puerto Rican': 'Puerto Rican Spanish expressions (wepa, chévere, janguear, bregar)',
        'Dominican': 'Dominican Spanish expressions (vaina, chévere, tiguere, ahora mismo)', 'Colombian': 'Colombian Spanish expressions (parce, bacano, chévere, plata)',
        'Venezuelan': 'Venezuelan Spanish expressions (chamo, pana, chévere, vaina)', 'Salvadoran': 'Salvadoran Spanish expressions (cipote, chivo, bicho)',
        'Honduran': 'Honduran Spanish expressions (maje, cipote, pisto)', 'Guatemalan': 'Guatemalan Spanish expressions (chilero, patojo, pisto)'}


def grup_aksen(asal):
    for k, g in (('Mexican', 'meksiko'), ('Cuban', 'karibia'), ('Puerto Rican', 'karibia'), ('Dominican', 'karibia'), ('Salvadoran', 'tengah'),
                 ('Honduran', 'tengah'), ('Guatemalan', 'tengah'), ('Colombian', 'selatan'), ('Venezuelan', 'selatan')):
        if asal.startswith(k): return g
    return 'umum'


BOBOT_MEX = 0.0   # diisi dari --bobot_meksiko (0 = asal diundi rata seperti v2/v2.1)
SAPAAN = ['mija', 'mijo', 'amor', 'mami', 'papi', 'gorda', 'flaco', 'abuela', 'tía', 'compadre', 'comadre', 'mi vida', 'nena', 'bro', 'girl', 'babe']
CONTOH2 = [
    # v2.1 (adu 0250t2: koma 17,5/100 krn contoh v2 mengapit pengisi dgn koma; porsi Spanyol 32,6 %) ⇒ contoh TANPA koma di sekitar pengisi & lebih Spanyol
    "A: Oye mija um ya hablaste con tu tía about Sunday? Porque yo le dije que we would bring la comida pero eh no sé si le alcanza el tiempo you know",
    "B: Yeah I I called her ahorita y me dijo que no hay problema que she's gonna make el arroz y todo eso... o sea nomás tenemos que llevar "
    "the drinks and like las tortillas.",
    "A: Ay okay perfecto. Entonces uh a qué hora paso por ti? 'Cause la última vez llegamos super tarde y tu papá was not happy.",
]


def prompt_convo2(topik, giliran, pita, rng):
    """V2: plan per giliran SAMA dgn v1 (struktur run yg lolos 7/7) + aturan spontanitas bertarget devset + relasi/asal diundi."""
    rel = rng.choice(RELASI)
    asal = rng.choice(ASAL_MEX) if (BOBOT_MEX > 0 and rng.random() < BOBOT_MEX) else rng.choice(ASAL)
    kosa = next((v for k, v in KOSA.items() if asal.startswith(k)), '')
    sap = ', '.join(rng.sample(SAPAAN, 3))
    baris = []
    for i in range(giliran):
        mulai = rng.choices(['English', 'Spanish'], weights=[45, 55])[0]   # v2.1: Spanyol 32,6 % di adu v2 → condongkan awal ke Spanyol
        n_pindah = rng.choices([1, 2, 3, 4], weights=[25, 40, 25, 10])[0]
        kata = max(10, min(80, int(round(rng.gauss(30, 14)))))
        ekstra = []
        if rng.random() < 0.22: ekstra.append('include a hesitation filler (uh, um, eh, oh, mm or ay)')   # v2.1: 0,30 → 41 % giliran (> gerbang 40)
        if rng.random() < 0.20: ekstra.append('repeat or restart a word (like "I I" or "que que")')
        if rng.random() < (0.25 if BOBOT_MEX > 0 else 0.35): ekstra.append('ask a question')   # v2.2: adu 0450m2 tanya 2,08/100 (> gerbang 1,8; dev 1,02)
        baris.append(f'  turn {i+1} (speaker {"A" if i % 2 == 0 else "B"}): about {kata} words, start in {mulai}, switch language {n_pindah} '
                     f'time(s) mid-sentence, stretches of about 8-10 words' + (('; ' + '; '.join(ekstra)) if ekstra else ''))
    return (
        f'Write a {giliran}-turn voice-note conversation between {rel} ({asal}) about: {topik}.\n' +
        (f'Use {kosa} naturally, where they fit.\n' if kosa else '') +
        f'They may call each other things like: {sap}. Mention at most ONE other person by first name; prefer family words (mom, abuela, tía, mi hermano).\n'
        'STYLE EXAMPLE (copy this spoken style and mixing pattern — switches happen INSIDE sentences):\n' + '\n'.join(CONTOH2) + '\n\n'
        'Rules:\n'
        '- Each turn is ONE voice note by ONE speaker, a verbatim transcript of casual speech. Speakers alternate A, B, A, B.\n'
        '- NEVER write a turn entirely in one language; switch language in the MIDDLE of sentences at clause or phrase boundaries.\n'
        '- About HALF of all the words must be Spanish. Do not let English dominate; many turns should be mostly Spanish with English phrases.\n'
        '- Spoken style: use discourse markers often (like, you know, so, I mean, okay, o sea, bueno, pues, entonces, mira, oye, ¿sabes?).\n'
        '- Write fillers exactly as uh, um, eh, oh, mm, ay — only where the plan asks for them.\n'
        '- Write ALL numbers as words (twenty, veinte, three thirty), never digits.\n'
        "- Use colloquial forms: gonna, wanna, gotta, 'cause, ahorita, pa'.\n"
        '- Long run-on sentences joined with and, y, so, pero. Punctuation: mostly periods and question marks, you may trail off with "...".\n'
        '- Do NOT put commas around fillers or discourse markers (write "pero eh no sé" not "pero, eh, no sé"). Use almost no commas and no exclamation marks.\n'
        '- Correct Spanish accents (á é í ó ú ñ); straight apostrophes; no emoji, no stage directions, no translations.\n'
        'Per-turn plan:\n' + '\n'.join(baris) + '\n\nOutput EXACTLY the turns, one per line, in the form:\nA: <text>\nB: <text>\n')

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, required=True)
ap.add_argument('--giliran', type=int, default=12)
ap.add_argument('--out', required=True)
ap.add_argument('--seed', type=int, default=20260923)
ap.add_argument('--versi', type=int, default=1, help='1 = prompt 23 Sep (lolos 7/7); 2 = spontan bertarget devset (24 Sep)')
ap.add_argument('--bobot_meksiko', type=float, default=0.0, help='v2.2: peluang asal Meksiko-Amerika (dialek devset); 0 = rata')
a = ap.parse_args()
BOBOT_MEX = a.bobot_meksiko
with open(a.out, 'w', encoding='utf-8') as fo:
    for cid in range(a.n):
        r2 = random.Random(a.seed + cid)
        p = (SIS + '\n\n' + prompt_convo(TOPIK[cid % len(TOPIK)], a.giliran, PITA, r2)) if a.versi == 1 else \
            (SIS2 + '\n\n' + prompt_convo2(TOPIK2[cid % len(TOPIK2)], a.giliran, PITA, r2))
        import re as _re
        m = _re.search(r'\(([^()]+)\) about:', p); asal_p = m.group(1) if m else ''
        fo.write(json.dumps({'id': f'c{cid:04d}', 'prompt': p, 'seed': a.seed + cid, 'asal': asal_p, 'aksen': grup_aksen(asal_p) if asal_p else 'umum'}, ensure_ascii=False) + '\n')
print(f'prompt {a.n} · giliran/prompt {a.giliran} · topik {len(TOPIK)} → {a.out}')
