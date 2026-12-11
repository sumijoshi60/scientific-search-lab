# Show more papers

Deployment work remains deferred at the user's request. This change adds progressive display to the existing TREC-COVID journal/library interface.

The app retains up to 100 records from the ranking that the fixed search already computes, initially displays five, and reveals five more per click. A final partial page uses the actual remaining count. The action disappears when all available records are shown. A successful new search resets the display to five; blank/failed replacements and feedback preserve an expanded view.

The engine's only change is accepting 100 as a returned-record count alongside the existing 5/10/20. Candidate selection, unique-publication logic, MiniLM precision/batching, Haiku's top-20 prompt and validation, ranking order, fallback, spending limits and cache bounds are unchanged. Existing research routes remain available. Source comparison verifies that reversing the two validation-line changes restores the prior engine file exactly.

## Verification

- 35 frontend, unique-ranking, cache and feedback checks passed.
- All 50 saved official-query rankings were replayed as 100-record results. Their paper records, scores, order and traces matched the saved data; the initial five displayed records were unchanged.
- Automated clicks reached 100 displayed papers without another search/prepare call. Short/empty pools, the final partial page, new-search reset, failed-search recovery, unsent query edits and feedback on newly revealed papers were checked.
- The rendered desktop and phone checks expanded 5 → 10 → 15 with the recorded search-call count remaining one. Keyboard activation works. The phone button measured 44px high; no horizontal overflow at 390px width.
- No paid API calls were used for verification. Preview timing is historical.
- 269 other TREC-COVID, SciFact and country-search source files match their pre-change hashes.
- Design detector: no primary findings. Thirteen advisory font-ramp findings concern existing typography; all font-size declarations match the preserved stylesheet. They were left unchanged.

The previous interface, engine and relevant tests/docs/styles are saved under `previous/`. Screenshots are under `screenshots/`. The production app is on port8503. The verification preview uses saved records and a separate feedback database, which is removed after shutdown.
