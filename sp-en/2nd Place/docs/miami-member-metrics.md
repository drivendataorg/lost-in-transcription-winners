# Captured ensemble metrics

Miami was used for model/fusion selection; not a blind test or private WER.

564 clips. CPU replay reproduces all recorded final CN hypotheses. No new GPU decoding was performed.

| System | WER raw | WER after I/iprotect/apos | Errors after post |
|---|---:|---:|---:|
| v2b_s0 | 0.17681493 | 0.18276474 | 3809 / 20841 |
| v2b_s1 | 0.17791853 | 0.18372439 | 3829 / 20841 |
| v2b_dev10 | 0.17489564 | 0.18108536 | 3774 / 20841 |
| turbo_ft | 0.18866657 | 0.19442445 | 4052 / 20841 |
| omni | 0.32656782 | 0.32656782 | 6806 / 20841 |
| qwen | 0.26980471 | 0.27301953 | 5690 / 20841 |
| parakeet | 0.31836284 | 0.32263327 | 6724 / 20841 |
| ROVER3 | 0.17460774 | 0.18065352 | 3765 / 20841 |
| CN | 0.16956960 | 0.17561537 | 3660 / 20841 |

Raw means the captured member text before the three final rules; CN already includes its historical token normalization. Member scores do not establish ensemble improvements.

Input dump SHA-256: `9e5f918aa383d4b73c4e511072d5db2bc45c557d0c2b6a12fa624fc82236d383`.
