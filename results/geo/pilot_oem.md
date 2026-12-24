# Direction G pilot — region effect, class-mix adjusted

`/home/priyanshu/outputs/oem_tau0.1/cache` · τ 0.1 · 384 tiles · 75 regions (75 scored, ≥ 2 classes with ≥ 5000 px) · all-tile mIoU 44.16

| | value |
|---|---|
| spread of region effects S (IoU points) | **6.37** |
| permutation null median / p95 (2000 draws) | 6.06 / 6.81 |
| p | **0.2689** |
| mean effect of the worst quarter of regions | -9.50 |
| ρ(effect, catch-all share) *(descriptive)* | -0.269 |
| ρ(effect, discard rate) *(descriptive)* | +0.067 |

**Verdict (fixed in advance):** ⛔ no region effect detectable at pilot scale (p >= 0.05) -> direction G closes per the prereg

| region | tiles | classes | effect | catch-all share | discard |
|---|---|---|---|---|---|
| ngaoundere | 7 | 8 | -14.83 | 0.006 | 0.005 |
| dowa | 2 | 6 | -14.70 | 0.014 | 0.036 |
| al_qurnah | 7 | 7 | -14.11 | 0.003 | 0.059 |
| viru | 5 | 7 | -12.28 | 0.014 | 0.047 |
| podlaskie | 1 | 7 | -10.87 | 0.000 | 0.001 |
| coxsbazar | 8 | 8 | -10.82 | 0.057 | 0.004 |
| monrovia | 8 | 7 | -10.58 | 0.008 | 0.050 |
| warminsko-mazurskie | 1 | 4 | -9.42 | 0.000 | 0.003 |
| daressalaam | 13 | 8 | -9.19 | 0.008 | 0.044 |
| western | 3 | 7 | -8.63 | 0.033 | 0.166 |
| zanzibar | 14 | 8 | -8.23 | 0.000 | 0.006 |
| tonga | 7 | 7 | -8.16 | 0.000 | 0.053 |
| lima | 5 | 8 | -7.16 | 0.000 | 0.027 |
| tokyo | 7 | 7 | -6.88 | 0.000 | 0.032 |
| kagera | 7 | 7 | -6.77 | 0.000 | 0.001 |
| dhaka | 7 | 7 | -6.52 | 0.030 | 0.026 |
| svaneti | 7 | 8 | -6.32 | 0.055 | 0.006 |
| abancay | 5 | 6 | -5.55 | 0.000 | 0.118 |
| lambayeque | 5 | 8 | -5.43 | 0.000 | 0.018 |
| kyoto | 7 | 7 | -5.28 | 0.000 | 0.031 |
| chincha | 5 | 7 | -5.17 | 0.002 | 0.030 |
| kitsap | 5 | 5 | -4.92 | 0.000 | 0.001 |
| ica | 5 | 7 | -4.65 | 0.005 | 0.060 |
| ulaanbaatar | 5 | 7 | -4.61 | 0.003 | 0.130 |
| rotterdam | 5 | 6 | -4.27 | 0.189 | 0.052 |
| rosario | 1 | 5 | -4.07 | 0.000 | 0.154 |
| piura | 5 | 7 | -3.74 | 0.000 | 0.034 |
| zachodniopomorskie | 1 | 4 | -2.92 | 0.000 | 0.000 |
| chiclayo | 5 | 8 | -2.90 | 0.019 | 0.018 |
| pointenoire | 1 | 5 | -2.38 | 0.000 | 0.091 |
| lubuskie | 2 | 6 | -1.16 | 0.000 | 0.027 |
| slaskie | 4 | 7 | -0.86 | 0.000 | 0.106 |
| podkarpackie | 2 | 6 | -0.72 | 0.000 | 0.000 |
| rio | 7 | 5 | -0.70 | 0.025 | 0.053 |
| bielefeld | 7 | 7 | -0.24 | 0.000 | 0.052 |
| santiago | 7 | 7 | -0.01 | 0.000 | 0.070 |
| pisco | 5 | 8 | +0.05 | 0.016 | 0.031 |
| shanghai | 7 | 7 | +0.34 | 0.000 | 0.061 |
| chiangmai | 2 | 5 | +0.74 | 0.000 | 0.009 |
| wielkopolskie | 4 | 6 | +0.86 | 0.000 | 0.106 |
| lohur | 4 | 7 | +0.92 | 0.000 | 0.026 |
| sechura | 5 | 6 | +0.93 | 0.005 | 0.030 |
| dortmund | 7 | 6 | +1.20 | 0.000 | 0.056 |
| aachen | 7 | 6 | +1.50 | 0.000 | 0.038 |
| malopolskie | 4 | 6 | +1.62 | 0.000 | 0.003 |
| paris | 7 | 6 | +1.77 | 0.000 | 0.047 |
| baybay | 7 | 8 | +2.02 | 0.000 | 0.006 |
| duesseldorf | 7 | 7 | +2.25 | 0.000 | 0.030 |
| buenos_aires | 7 | 7 | +2.35 | 0.000 | 0.061 |
| san_tome | 5 | 8 | +2.94 | 0.017 | 0.053 |
| vienna | 7 | 5 | +3.20 | 0.000 | 0.024 |
| accra | 7 | 6 | +3.25 | 0.000 | 0.088 |
| khartoum | 7 | 6 | +3.44 | 0.000 | 0.017 |
| vegas | 5 | 5 | +3.79 | 0.000 | 0.037 |
| mahe | 7 | 7 | +3.90 | 0.001 | 0.025 |
| mazowieckie | 4 | 7 | +4.35 | 0.000 | 0.003 |
| christchurch | 7 | 7 | +4.47 | 0.000 | 0.034 |
| lodzkie | 2 | 6 | +4.65 | 0.000 | 0.000 |
| chisinau | 7 | 6 | +4.95 | 0.000 | 0.033 |
| austin | 5 | 6 | +5.47 | 0.000 | 0.029 |
| dolnoslaskie | 4 | 7 | +5.48 | 0.000 | 0.003 |
| muenster | 7 | 6 | +5.94 | 0.000 | 0.040 |
| chicago | 5 | 5 | +6.02 | 0.000 | 0.033 |
| bogota | 1 | 5 | +6.08 | 0.300 | 0.014 |
| pomorskie | 4 | 7 | +6.58 | 0.000 | 0.009 |
| koeln | 7 | 6 | +7.13 | 0.000 | 0.031 |
| kujawsko-pomorskie | 2 | 6 | +7.29 | 0.000 | 0.030 |
| swietokrzyskie | 4 | 6 | +7.35 | 0.000 | 0.002 |
| kinshasa | 1 | 5 | +7.43 | 0.010 | 0.081 |
| tyrolw | 7 | 8 | +7.47 | 0.000 | 0.009 |
| niamey | 1 | 5 | +7.55 | 0.000 | 0.126 |
| soriano | 2 | 5 | +8.26 | 0.000 | 0.100 |
| maputo | 2 | 6 | +8.62 | 0.059 | 0.080 |
| melbourne | 7 | 6 | +9.33 | 0.000 | 0.038 |
| kampala | 1 | 5 | +9.79 | 0.000 | 0.065 |
