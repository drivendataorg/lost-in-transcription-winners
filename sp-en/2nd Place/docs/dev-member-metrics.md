# Captured ensemble metrics

Dev includes training examples; diagnostic only, not private WER.

155 clips. CPU replay reproduces all recorded final CN hypotheses. No new GPU decoding was performed.

| System | WER raw | WER after I/iprotect/apos | Errors after post |
|---|---:|---:|---:|
| v2b_s0 | 0.07348819 | 0.07208650 | 360 / 4994 |
| v2b_s1 | 0.07168602 | 0.07048458 | 352 / 4994 |
| v2b_dev10 | 0.06387665 | 0.06387665 | 319 / 4994 |
| turbo_ft | 0.07709251 | 0.07368843 | 368 / 4994 |
| omni | 0.04845815 | 0.04845815 | 242 / 4994 |
| qwen | 0.24309171 | 0.23788546 | 1188 / 4994 |
| parakeet | 0.25931117 | 0.25810973 | 1289 / 4994 |
| ROVER3 | 0.07108530 | 0.06988386 | 349 / 4994 |
| CN | 0.07288746 | 0.07068482 | 353 / 4994 |

Raw means the captured member text before the three final rules; CN already includes its historical token normalization. Member scores do not establish ensemble improvements.

Input dump SHA-256: `c8cb6de15a94756816102d09d14d3c68b1215058bfc922cba6ad08ec99dc858b`.
