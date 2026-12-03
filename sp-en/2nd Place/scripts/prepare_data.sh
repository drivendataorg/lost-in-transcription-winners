#!/usr/bin/env bash
# Prepare all training data from the raw downloads (see README, "Data").
#   data/raw/enspa_dev/{metadata.tsv,clips/}           competition development set (MDC data download page)
#   data/raw/bangor_miami/miami/{chat/,audios/}        Bangor Miami Spanish-English Corpus (MDC)
set -euo pipefail
cd "$(dirname "$0")/.."
for output in data/processed/miami_segments.csv data/interim/miami16k data/interim/dev16k data/processed/manifests; do
  if [ -e "$output" ] || [ -L "$output" ]; then
    echo "prepared input exists: $output; preserve it and use a clean workspace for regeneration" >&2; exit 2
  fi
done

python src/data/convert_miami.py --chat-dir data/raw/bangor_miami/miami/chat --out data/processed/miami_segments.csv \
  --max-seg 25 --max-gap 1.5 --min-seg 1.0          # expected: 7,688 segments
python src/data/prep_miami_audio.py --segments data/processed/miami_segments.csv \
  --audio-dir data/raw/bangor_miami/miami/audios --out data/interim/miami16k --workers 8
python src/data/build_omni_manifests.py --segments data/processed/miami_segments.csv --miami16k data/interim/miami16k \
  --dev-dir data/raw/enspa_dev --dev16k data/interim/dev16k --out data/processed/manifests
echo "data ready: $(ls data/interim/miami16k | wc -l) Miami cuts (7,124 train + 564 hold-out)"
