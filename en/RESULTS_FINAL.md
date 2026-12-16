# Kết quả FINAL — nhánh tiếng Anh

Chạy lúc 2026-12-01T12:06:55. Cấu hình khóa từ TUNE: `{"w_logp": 0.8, "w_pll": 0.2, "w_edit": 0.0, "tau": 0.026559999999999917, "use_multiset": true, "keep_beam0_only": false, "eps": 1e-06}`

## Mức câu (W&I+LOCNESS dev, phần FINAL: 2163 câu)

| Cấu hình | TP | FP | FN | P | R | F0.5 |
|---|---|---|---|---|---|---|
| B  top-1 (beam 0) | 883 | 885 | 2760 | 0.4994 | 0.2424 | 0.4120 |
| C  chỉ margin (beam 0 / câu gốc) | 839 | 772 | 2804 | 0.5208 | 0.2303 | 0.4159 |
| C  đầy đủ (logp+PLL+edit, multiset) | 994 | 983 | 2649 | 0.5028 | 0.2729 | 0.4303 |
| ablation: bỏ PLL | 830 | 780 | 2813 | 0.5155 | 0.2278 | 0.4116 |
| ablation: bỏ số token sửa (= C v1) | 994 | 983 | 2649 | 0.5028 | 0.2729 | 0.4303 |
| ablation: bỏ lọc multiset | 994 | 988 | 2649 | 0.5015 | 0.2729 | 0.4295 |
| chỉ số token sửa | 871 | 1621 | 2772 | 0.3495 | 0.2391 | 0.3200 |
| Oracle (trần) | 1323 | 74 | 2320 | 0.9470 | 0.3632 | 0.7166 |

Chấm chính thức (errant_compare): B F0.5 = 0.4120, C F0.5 = 0.4303  
Phát hiện (span): B dF0.5 = 0.4933, C dF0.5 = 0.5231  
Bootstrap 95% theo bài: C − B = +0.0182 [+0.0085, +0.0281], p(C ≤ B) = 0.001

## Mức đoạn (phần FINAL: 810 đoạn)

| | TP | FP | FN | P | R | F0.5 | dF0.5 | Đoạn bị sửa | Đoạn sạch bị sửa |
|---|---|---|---|---|---|---|---|---|---|
| A | 0 | 0 | 3700 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0/810 | 0/187 |
| B | 922 | 826 | 2778 | 0.5275 | 0.2492 | 0.4312 | 0.5090 | 611/810 | 102/187 |
| C | 1037 | 916 | 2663 | 0.5310 | 0.2803 | 0.4504 | 0.5352 | 619/810 | 100/187 |

Sanity gold vs gold: 1.0000. Bất biến tách–ghép: đạt, run A = văn bản gốc 810/810.  
Bootstrap 95% theo bài: C − B = +0.0192 [+0.0101, +0.0292], p(C ≤ B) = 0.0
