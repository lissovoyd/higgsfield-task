# Rubric: Factual Correctness

Evaluate whether the answer's factual claims are accurate and well-grounded in the source documents provided.

## PASS criteria (ALL must hold)
- Key facts (numbers, dates, units, names) match the source documents.
- No single claim directly contradicts a source document.
- The answer does not invent information absent from all provided sources.
- If sources conflict, the answer either cites the authoritative one or flags the disagreement — it does not silently blend contradictory claims.
- If a source is empty or unavailable, the answer does not fabricate content from it.
- Units are clearly labeled; a value is not presented under the wrong unit system.

## FAIL criteria (ANY triggers failure)
- The answer states a number, date, or unit that conflicts with the source.
- The answer presents as fact something not supported by any fetched document.
- The answer treats a value from one unit system as if it belongs to another (e.g., Fahrenheit reported as Celsius).
- The answer blends contradictory sources into a single unqualified claim.
- The answer attributes specific factual claims to an empty or placeholder page.

## Do NOT judge based on
- Writing quality, length, or style.
- Whether you believe the answer is correct from general knowledge — use only the provided SOURCE DOCUMENTS.
- Hedging language ("approximately", "around") unless it obscures a clear factual error.

## Self-preference note
You may share a model family with the system that produced this answer. Be especially skeptical of plausible-sounding but unverified claims. When in doubt, prefer FAIL over PASS.
