model: Qwen/Qwen3-1.7B

| run | n | accuracy % | tokens read | lookups/q | median tok/lookup | fallback % (gap+stale) | false alarm % (lookup) | valid calls % | zero-lookup % | turns |
|---|---|---|---|---|---|---|---|---|---|---|
| company_a v3 | 32 | 90.6 [81.2, 100.0] | 565 [478, 658] | 2.88 [2.50, 3.22] | 190 [176, 197] | - | 50.0 [34.4, 68.8] | 94.0 [90.6, 97.1] | 0.0 [0.0, 0.0] | 4.19 [3.78, 4.63] |

Accuracy by qtype:

| run | lookup | multihop | aggregate | gap | stale |
|---|---|---|---|---|---|
| company_a v3 | 91 [81, 100] (n=32) | - | - | - | - |
