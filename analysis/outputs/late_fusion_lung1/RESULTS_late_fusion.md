# Late vs early fusion: lung1

420 patients, 372 deaths; frozen splits (10 repeats), paired bootstrap (1000).

| Model | C-index (95% CI) | AUC 12 mo | AUC 24 mo | AUC 36 mo |
|---|---|---|---|---|
| late_mean / clinical+volume | 0.583 (0.550 to 0.612) | 0.616 (0.549 to 0.674) | 0.627 (0.573 to 0.678) | 0.631 (0.574 to 0.685) |
| late_stack / clinical+volume | 0.585 (0.554 to 0.616) | 0.632 (0.569 to 0.689) | 0.640 (0.588 to 0.692) | 0.640 (0.583 to 0.698) |
| early / clinical+volume | 0.570 (0.535 to 0.602) | 0.590 (0.526 to 0.647) | 0.605 (0.551 to 0.657) | 0.609 (0.553 to 0.663) |
| late_mean / clinical+fm | 0.571 (0.539 to 0.600) | 0.619 (0.556 to 0.675) | 0.605 (0.549 to 0.656) | 0.597 (0.539 to 0.655) |
| late_stack / clinical+fm | 0.567 (0.536 to 0.599) | 0.633 (0.574 to 0.692) | 0.597 (0.546 to 0.654) | 0.586 (0.530 to 0.648) |
| early / clinical+fm | 0.568 (0.535 to 0.599) | 0.616 (0.553 to 0.676) | 0.601 (0.547 to 0.655) | 0.590 (0.534 to 0.647) |
| late_mean / clinical+volume+fm | 0.587 (0.555 to 0.618) | 0.647 (0.584 to 0.703) | 0.632 (0.576 to 0.683) | 0.627 (0.575 to 0.683) |
| late_stack / clinical+volume+fm | 0.584 (0.552 to 0.615) | 0.645 (0.584 to 0.702) | 0.630 (0.577 to 0.684) | 0.628 (0.574 to 0.683) |
| early / volume | 0.586 (0.553 to 0.618) | 0.631 (0.573 to 0.685) | 0.638 (0.582 to 0.690) | 0.645 (0.586 to 0.700) |

## Paired differences (positive = first better)

| Comparison | Delta C (95% CI) | CI excludes 0 |
|---|---|---|
| late_mean / clinical+volume - early / clinical+volume | +0.013 (+0.001 to +0.024) | yes |
| late_stack / clinical+volume - early / clinical+volume | +0.016 (-0.009 to +0.041) | no |
| late_stack / clinical+volume - late_mean / clinical+volume | +0.003 (-0.014 to +0.021) | no |
| late_mean / clinical+fm - early / clinical+fm | +0.003 (-0.009 to +0.014) | no |
| late_stack / clinical+fm - early / clinical+fm | -0.001 (-0.019 to +0.018) | no |
| late_stack / clinical+fm - late_mean / clinical+fm | -0.003 (-0.016 to +0.012) | no |
| late_stack / clinical+volume+fm - late_mean / clinical+volume+fm | -0.003 (-0.015 to +0.007) | no |
| late_stack / clinical+fm - early / clinical+volume | -0.002 (-0.031 to +0.028) | no |
| late_mean / clinical+fm - early / clinical+volume | +0.001 (-0.020 to +0.022) | no |
| late_stack / clinical+volume+fm - early / clinical+volume | +0.014 (-0.013 to +0.044) | no |
| late_mean / clinical+volume+fm - early / clinical+volume | +0.018 (-0.003 to +0.040) | no |