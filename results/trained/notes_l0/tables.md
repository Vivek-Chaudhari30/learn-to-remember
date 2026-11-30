model: Qwen/Qwen3-1.7B + checkpoints/notes_l0

| run | n | accuracy % | tokens read | lookups/q | median tok/lookup | fallback % (gap+stale) | false alarm % (lookup) | valid calls % | zero-lookup % | turns |
|---|---|---|---|---|---|---|---|---|---|---|
| company_a v3 | 293 | 38.2 [32.8, 43.7] | 677 [646, 710] | 3.34 [3.22, 3.47] | 193 [187, 194] | 60.8 [52.3, 69.4] | 48.3 [35.8, 61.1] | 94.5 [93.4, 95.5] | 0.0 [0.0, 0.0] | 4.62 [4.50, 4.75] |

Accuracy by qtype:

| run | lookup | multihop | aggregate | gap | stale |
|---|---|---|---|---|---|
| company_a v3 | 92 [85, 98] (n=60) | 20 [10, 30] (n=60) | 25 [13, 36] (n=53) | 38 [27, 50] (n=60) | 15 [7, 23] (n=60) |
