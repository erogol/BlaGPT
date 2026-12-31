### Probe (60 steps, seed 1337)
| Arm | OK | Step ms | tok/s | Active MFU % | Peak used MiB | Max logit norm | NaN/Inf | 45-min steps |
|---|---|---|---|---|---|---|---|---|
| fastcore | yes | 2843 | 369k | 33.4 | 98590 | 3.18 | 0 | 950 |
| hybrid3 | yes | 2463 | 426k | 38.6 | 94752 | 3.15 | 0 | 1096 |
| hybrid6 | yes | 2574 | 407k | 36.9 | 93632 | 3.02 | 0 | 1049 |

### 45-minute runs, seed 1337 (primary values)
| Arm | OK | Steps | Pure train min | Atlantic-CC BPB | FineWeb BPB | Mean BPB | Step ms | tok/s | Active MFU % | Peak alloc MiB | Peak used MiB | Max logit norm | NaN/Inf | OOM | Device batch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fastcore | yes | 950 | 37.14 | 1.1238 | 1.1247 | 1.12425 | 2346 | 447k | 40.5 | 90127 | 95718 | 12.08 | 0 | no | 8 |
| hybrid3 | yes | 1096 | 44.61 | 1.1139 | 1.1086 | 1.11125 | 2442 | 429k | 38.9 | 89065 | 94736 | 13.76 | 0 | no | 8 |
| hybrid6 | yes | 1049 | 44.62 | 1.1154 | 1.1135 | 1.11445 | 2552 | 411k | 37.3 | 88002 | 93554 | 13.96 | 0 | no | 8 |

### 45-minute confirmation runs, seed 2027
| Arm | OK | Steps | Pure train min | Atlantic-CC BPB | FineWeb BPB | Mean BPB | Step ms | tok/s | Active MFU % | Peak alloc MiB | Peak used MiB | Max logit norm | NaN/Inf | OOM | Device batch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fastcore | yes | 950 | 37.05 | 1.1255 | 1.1247 | 1.12510 | 2340 | 448k | 40.6 | 90127 | 95718 | 12.05 | 0 | no | 8 |
| hybrid3 | yes | 1096 | 44.59 | 1.1123 | 1.1076 | 1.10995 | 2441 | 430k | 38.9 | 89065 | 94736 | 13.84 | 0 | no | 8 |

### Against fastcore (gain = fastcore minus arm)
| Arm | Gain seed 1337 | Gain seed 2027 | Verdict |
|---|---|---|---|
| hybrid3 | +0.01300 | +0.01515 | candidate worth adopting |
| hybrid6 | +0.00980 | - | candidate; not selected for confirmation |

### Secondary views, seed 1337
| Arm | Mean BPB at 37.14 min (interpolated) | Mean BPB at step 875 (same tokens) |
|---|---|---|
| fastcore | 1.12425 | 1.13085 |
| hybrid3 | 1.12901 | 1.13315 |
| hybrid6 | 1.13331 | 1.13255 |

### Secondary views, seed 2027
| Arm | Mean BPB at 37.05 min (interpolated) | Mean BPB at step 875 (same tokens) |
|---|---|---|
| fastcore | 1.12510 | 1.13280 |
| hybrid3 | 1.12666 | 1.13035 |

### Validation curve, mean BPB, seed 1337
| Step | fastcore | hybrid3 | hybrid6 |
|---|---|---|---|
| 0 | 14.5183 | 14.5394 | 14.5392 |
| 125 | 1.7689 | 1.6200 | 1.6178 |
| 250 | 1.3492 | 1.3371 | 1.3298 |
| 375 | 1.2577 | 1.2556 | 1.2490 |
| 500 | 1.2114 | 1.2095 | 1.2077 |
| 625 | 1.1823 | 1.1833 | 1.1812 |
| 750 | 1.1629 | 1.1637 | 1.1639 |
| 875 | 1.1309 | 1.1332 | 1.1325 |
| 950 | 1.1242 | - | - |
| 1000 | - | 1.1191 | 1.1191 |
| 1049 | - | - | 1.1144 |
| 1096 | - | 1.1113 | - |

### Validation curve, mean BPB, seed 2027
| Step | fastcore | hybrid3 |
|---|---|---|
| 0 | 14.5305 | 14.5070 |
| 125 | 1.7748 | 1.6212 |
| 250 | 1.3502 | 1.3344 |
| 375 | 1.2616 | 1.2527 |
| 500 | 1.2131 | 1.2083 |
| 625 | 1.1849 | 1.1808 |
| 750 | 1.1646 | 1.1616 |
| 875 | 1.1328 | 1.1303 |
| 950 | 1.1251 | - |
| 1000 | - | 1.1170 |
| 1096 | - | 1.1099 |
