# STUB (paket lomba es-en v5/v6): dpm_solver asli = penjadwal difusi TTS yang butuh `diffusers` (tidak ada di runtime lomba).
# Jalur ASR (VibeVoiceASRForConditionalGeneration) hanya mengimpor modul ini lewat modeling_vibevoice, tidak pernah membuat objeknya.
# Bila ada yang membuatnya, gagal NYARING (bukan fallback senyap).
class DPMSolverMultistepScheduler:
    def __init__(self, *a, **k):
        raise RuntimeError('DPMSolverMultistepScheduler (TTS) tidak tersedia di paket ASR ini')
