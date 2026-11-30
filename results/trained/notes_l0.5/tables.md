model: Qwen/Qwen3-1.7B + checkpoints/notes_l0.5

| run | n | accuracy % | tokens read | lookups/q | median tok/lookup | fallback % (gap+stale) | false alarm % (lookup) | valid calls % | zero-lookup % | turns |
|---|---|---|---|---|---|---|---|---|---|---|
| company_a v3 | 293 | 38.9 [33.4, 44.7] | 659 [628, 690] | 3.29 [3.16, 3.41] | 193 [187, 194] | 54.2 [45.2, 63.4] | 53.3 [40.6, 65.6] | 96.7 [95.8, 97.6] | 0.0 [0.0, 0.0] | 4.48 [4.35, 4.60] |

Accuracy by qtype:

| run | lookup | multihop | aggregate | gap | stale |
|---|---|---|---|---|---|
| company_a v3 | 90 [82, 97] (n=60) | 22 [12, 33] (n=60) | 21 [9, 32] (n=53) | 45 [33, 57] (n=60) | 15 [7, 23] (n=60) |
