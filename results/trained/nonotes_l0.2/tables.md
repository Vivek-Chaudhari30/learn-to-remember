model: Qwen/Qwen3-1.7B + checkpoints/nonotes_l0.2

| run | n | accuracy % | tokens read | lookups/q | median tok/lookup | fallback % (gap+stale) | false alarm % (lookup) | valid calls % | zero-lookup % | turns |
|---|---|---|---|---|---|---|---|---|---|---|
| company_a no_notes | 293 | 41.3 [35.8, 46.8] | 634 [617, 651] | 2.13 [2.07, 2.19] | 301 [286, 309] | 100.0 [100.0, 100.0] | - | 82.2 [80.9, 83.6] | 0.0 [0.0, 0.0] | 3.82 [3.75, 3.90] |

Accuracy by qtype:

| run | lookup | multihop | aggregate | gap | stale |
|---|---|---|---|---|---|
| company_a no_notes | 50 [38, 63] (n=60) | 13 [5, 23] (n=60) | 21 [9, 32] (n=53) | 63 [52, 75] (n=60) | 57 [43, 68] (n=60) |
