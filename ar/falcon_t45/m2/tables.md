### Probe (60 steps, seed 1337)
| Arm | OK | Step ms | tok/s | Active MFU % | Peak used MiB | Max logit norm | NaN/Inf | 45-min steps |
|---|---|---|---|---|---|---|---|---|
| fastcore | yes | 2380 | 440k | 39.9 | 98592 | 3.18 | 0 | 1134 |
| delta_unshifted | yes | 3035 | 345k | 31.3 | 92804 | 2.76 | 0 | 890 |
| falcon1 | yes | 3050 | 344k | 31.2 | 92824 | 2.78 | 0 | 885 |
| inner_unshifted | yes | 3748 | 280k | 25.4 | 92314 | 3.37 | 0 | 720 |
| falcon1a | yes | 3798 | 276k | 25.0 | 92332 | 3.43 | 0 | 711 |

### 45-minute runs, seed 1337 (primary values)
| Arm | OK | Steps | Pure train min | Atlantic-CC BPB | FineWeb BPB | Mean BPB | Step ms | tok/s | Active MFU % | Peak alloc MiB | Peak used MiB | Max logit norm | NaN/Inf | OOM | Device batch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fastcore | yes | 1134 | 44.44 | 1.1121 | 1.1066 | 1.10935 | 2351 | 446k | 40.4 | 90127 | 95720 | 14.10 | 0 | no | 8 |
| delta_unshifted | yes | 890 | 44.62 | 1.1807 | 1.1644 | 1.17255 | 3008 | 349k | 31.6 | 83720 | 89488 | 9.82 | 0 | no | 8 |
| falcon1 | yes | 885 | 44.66 | 1.1798 | 1.1637 | 1.17175 | 3028 | 346k | 31.4 | 83719 | 89382 | 10.05 | 0 | no | 8 |
| inner_unshifted | yes | 720 | 44.91 | 1.2651 | 1.2071 | 1.23610 | 3742 | 280k | 25.4 | 83720 | 92328 | 6.69 | 0 | no | 8 |
| falcon1a | yes | 711 | 44.94 | 1.2591 | 1.2092 | 1.23415 | 3793 | 276k | 25.1 | 83720 | 92348 | 6.73 | 0 | no | 8 |

### Shift pairs (gain = control minus shifted; positive is good for the shift)
| Pair | Gain seed 1337 | Gain seed 2027 | Verdict |
|---|---|---|---|
| falcon1 vs delta_unshifted | +0.00080 | - | no signal |
| falcon1a vs inner_unshifted | +0.00195 | - | no signal |

### Against fastcore (gain = fastcore minus arm)
| Arm | Gain seed 1337 | Gain seed 2027 | Verdict |
|---|---|---|---|
| delta_unshifted | -0.06320 | - | do not adopt |
| falcon1 | -0.06240 | - | do not adopt |
| inner_unshifted | -0.12675 | - | do not adopt |
| falcon1a | -0.12480 | - | do not adopt |

### Secondary views, seed 1337
| Arm | Mean BPB at 44.44 min (interpolated) | Mean BPB at step 625 (same tokens) |
|---|---|---|
| fastcore | 1.10935 | 1.18195 |
| delta_unshifted | 1.17301 | 1.23140 |
| falcon1 | 1.17223 | 1.23250 |
| inner_unshifted | 1.23782 | 1.25805 |
| falcon1a | 1.23605 | 1.25455 |

### Validation curve, mean BPB, seed 1337
| Step | fastcore | delta_unshifted | falcon1 | inner_unshifted | falcon1a |
|---|---|---|---|---|---|
| 0 | 14.5183 | 14.5504 | 14.5504 | 14.5504 | 14.5504 |
| 125 | 1.7688 | 1.7087 | 1.7133 | 1.9984 | 2.0067 |
| 250 | 1.3497 | 1.4096 | 1.4093 | 1.5306 | 1.5415 |
| 375 | 1.2571 | 1.3190 | 1.3186 | 1.3649 | 1.3627 |
| 500 | 1.2111 | 1.2660 | 1.2638 | 1.2972 | 1.2968 |
| 625 | 1.1820 | 1.2314 | 1.2325 | 1.2580 | 1.2546 |
| 711 | - | - | - | - | 1.2342 |
| 720 | - | - | - | 1.2361 | - |
| 750 | 1.1619 | 1.2106 | 1.2109 | - | - |
| 875 | 1.1315 | 1.1745 | 1.1728 | - | - |
| 885 | - | - | 1.1717 | - | - |
| 890 | - | 1.1726 | - | - | - |
| 1000 | 1.1180 | - | - | - | - |
| 1125 | 1.1090 | - | - | - | - |
| 1134 | 1.1094 | - | - | - | - |
