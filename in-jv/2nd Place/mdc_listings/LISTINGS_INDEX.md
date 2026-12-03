# Datasets for the Mozilla Data Collective · submission id-3228

The competition asks that external training data be available on the Mozilla Data Collective (MDC) when it closes. Six of our training sources were not on MDC, and this folder shows where each of them stands.

Status as of 13 November 2026, 19:45 UTC.

## Full copies of the five openly licensed sources

Each package holds the audio of the subset we trained on, a manifest (file, duration, transcript), a datasheet, the licence and a checksum list (for tier80c the list covers every file except `videos.tsv`). The data are re-published under their original open licence, with attribution to their creators. The datasheets are in `full_copies/`, and `full_copies/full_copies.json` has the same figures in machine-readable form. The datasheets of the five open sources and of the catalogue entry further down were written between 4 and 10 November 2026 and name id-3284, our submission under review at the time (in their context line and, for the Errington catalogue entry, in its "Use in submission" paragraph); id-3228 was trained on the same sources, in the same amounts.

| Dataset | Licence | Clips / hours | Package size | sha256 of the package | On MDC |
|---|---|---|---:|---|---|
| FLEURS, Javanese and Indonesian read speech (`fleurs_jv_id`) | CC-BY-4.0 | 5,366 / 19.30 h | 1,153,023,467 B | `554c0ceea38e746623a2d5b9c7d9239e90ebb45fb21d631e2e472cfd06a5fb62` | published: https://mozilladatacollective.com/datasets/cmw9u45nj00ca07mj117ksdfx (submission `cmw9ljjc1006p07mjxyv0actb`) |
| LibriVox-Indonesia read audiobooks (`librivox_indonesia`) | CC0-1.0 | 7,061 / 8.68 h | 291,319,139 B | `0ce3954f4ae098660c01aba65de3fc4290a273ee84376293b828954319a450b2` | published: https://mozilladatacollective.com/datasets/cmwcnachv003007o1frm0lclz (submission `cmw9li4nh006k07mj0h2x6w9b`) |
| OpenSLR 41, Javanese TTS corpus (`openslr41_javanese`) | CC-BY-SA-4.0 | 5,822 / 6.99 h | 903,669,988 B | `65c8669e763e160bd0312b5691514f288e2311cf1f932f54926c998c0fad9927` | published: https://mozilladatacollective.com/datasets/cmwcnal1l003e07mhthshq1if (submission `cmw9lithp006o07mjemf4ijcy`) |
| Suroboyoan (Surabaya Javanese) speech (`suroboyoan_jaal047`) | CC-BY-SA-4.0 | 300 / 0.72 h | 33,885,785 B | `a3fdd66cc5d89ab72a2f565eb87b152c3226e69fcf4c96dada66939610586dcd` | published: https://mozilladatacollective.com/datasets/cmwc5skdt002f07npcxd81y63 (submission `cmw9lhzwm006n07mqmic6y8k7`) |
| CC-BY YouTube segments with our pseudo-labels (tier80c) (`youtube_ccby_harvest_tier80c`) | CC-BY-3.0 (audio); our labels CC BY 4.0 | 981 / 6.60 h | 523,812,342 B | `f2574e4363c1269ab2cc5ec6bf7454c0d778d54efb4f354a1f3f5ee8a3127777` | published: https://mozilladatacollective.com/datasets/cmwb89oct004907o4vw03i654 (submission `cmw9lif6w006m07mj05sejj4u`) |

Three notes on these packages. For FLEURS, 19.30 h counts all 5,366 clips; the 19.18 h (10.16 + 9.02) in the README and the disclosure counts the clips within the trainer's 30 s limit. For LibriVox, 8.68 h is the duration `ffprobe` reports for the MP3 files in the package; the 8.61 h in the table further down, in the README and in the disclosure is the length `libsndfile` reads from the same files, which is the measure our training records use. In the tier80c package, the text column of the manifest holds the pseudo-labels of our seed-42 model, as the opening of its datasheet says; they are our model's output, not text distributed by the source.

MDC assigns a dataset's public page when it approves an upload; all five are approved, and the last column carries their links. On 10 November 2026 the organizers confirmed that full copies are the right approach for these five sources.

## The Errington recordings

Prof. Errington's recordings are deposited with PARADISEC and are not openly redistributed. On 10 November 2026 the organizers confirmed how this source should be published: the subset we trained on is uploaded to MDC behind a request-access gate (or as a compensated dataset), either by Prof. Errington himself or by us with his written permission. On 11 November 2026 he agreed that the material be made available on MDC, that we make the upload, and that he had no conditions to add to ours.

On 12 November 2026 we submitted the time-aligned transcripts of the segments we trained on. MDC's reviewers asked for the audio as well, and on 13 November the organizers confirmed that Prof. Errington's sign-off is what the audio upload needs. The same day we replaced the upload with the audio segments and their transcripts. Access is by request on the MDC listing, under the terms in its licence (research and education, credit and citation), and requests are granted automatically.

- Package: `errington_jje1_segments.tar.gz`, 566,554,222 bytes, sha256 `b1aa9717cc6bfc6e758613eb2b3eddc6a9accca038a34cdb3050557aae4557de`; under MDC review (submission `cmwe2kevh007907mk2w8uoapu`). Its datasheet and licence are in `errington_jje1_segments/`.
- It holds the 2,167 training clips as 16 kHz mono FLAC (7.88 h, covering 7.16 h of the recordings) and one table, `transcripts.tsv`, with a row per clip: the audio file, the PARADISEC file it comes from, its start and end in that file, its agreement tier, where its text comes from, and the text. The 213 stage-1 segments are its `breadth` set and the 1,954 segments of the breadth insert its `breadth_insert` set.
- Each FLAC file decodes to the samples of the clip we trained on, and each clip equals, sample for sample, the span of our 16 kHz copy of the recording at the start and end times in the table.
- The complete recordings are held by PARADISEC (Joseph Errington (collector), 1986. *Javanese conversations 1*. Collection JJE1 at catalog.paradisec.org.au [Open Access]. https://dx.doi.org/10.26278/K67K-2995), where registered users can download them under PARADISEC's Conditions of Access.

This folder also holds the catalogue entry we prepared for this source. It describes the material without re-hosting it: a datasheet, the list of segments (file name, recording group, duration, agreement tier, label source and alignment score; no transcript text), checksums and the permission wording. We submitted it to MDC on 9 November 2026 (submission `cmw9gejk1003d07mqcwjxkznj`); MDC does not accept metadata-only listings, so it was not approved.

- Package: `errington_jje1_javanese.tar.gz` (86,293 bytes, sha256 `efc90fedebeaf187f104fbd8658366ed57fa4ebf2d564035e2f73a6e2f39230c`), with its `DATASHEET.md` and `LICENSE` also in `errington_jje1_javanese/`. This is our revision of 10 November 2026: the segment list is unchanged, and the datasheet and the permission wording were updated. The package as submitted on 9 November had 86,329 bytes and sha256 `fd29532ed6d80e8f125fe844bc4ad5ab52b69e0e6a7a5fa0755adad9f7926b9f`.
- It lists the 1,594 segments (5.64 h) of the first alignment run. The training set is a refresh of the same tiers: 1,954 segments (6.90 h) in the breadth insert, and 213 segments (0.97 h) from an earlier pass in stage 1, as the datasheet describes.

## Earlier metadata listings of the five open sources

Before uploading the full copies we prepared a metadata listing for each source, the form indicated to us on 17 September 2026: a small package with a datasheet, the list of items we used, checksums and the licence, without audio. They were submitted on 9 November 2026; MDC's reviewers replied the same day that MDC does not support metadata-only listings, and the full copies above took their place. The five packages are kept here exactly as submitted, as a record.

| Package | Items / hours | Size | sha256 | MDC submission |
|---|---|---:|---|---|
| `fleurs_jv_id.tar.gz` (datasheet and licence also in `fleurs_jv_id/`) | 5,366 / 19.30 h | 634,167 B | `1438e979ab157893c90f20b8d990c0621271c9b6932680fc32e9065df2ceb4f9` | `cmw9gc5nk003607mqo4yxl9q6` |
| `librivox_indonesia.tar.gz` (datasheet and licence also in `librivox_indonesia/`) | 7,061 / 8.61 h | 497,249 B | `4c4db4991a4680d68f33621689a92b3d0476c50e7daaf05191eb45fd4a16db86` | `cmw9ge1yj003707mqe30t34wh` |
| `openslr41_javanese.tar.gz` (datasheet and licence also in `openslr41_javanese/`) | 5,822 / 6.99 h | 474,719 B | `8a7f2e95759577ea5c094421326b53c9ad08f88c634574e98af6cf8714e4b41e` | `cmw9ge73l003807mqako1pmhr` |
| `suroboyoan_jaal047.tar.gz` (datasheet and licence also in `suroboyoan_jaal047/`) | 300 / 0.72 h | 20,290 B | `13e9a98158b2c2028b8b8ed91989da0ecfe877c83c240c173ebd4f78e0bac845` | `cmw9gebe3003907mqrgk7wrse` |
| `youtube_ccby_harvest_tier80c.tar.gz` (datasheet and licence also in `youtube_ccby_harvest_tier80c/`) | 981 / 6.60 h | 131,657 B | `100c9d2e6b6c38e4a0ff83cfeae1b4da0c87cee4519172c5040f652cb0b000f3` | `cmw9gefzk003b07mq44j2jaub` |

`listings.json` has these figures in machine-readable form.
