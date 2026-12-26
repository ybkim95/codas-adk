# Post-result reproducibility and influence audit

No substitute estimands or new candidates. No new access to outcomes outside
development. Reconstruct D11 in pure per-record loops from panel JSON without
using evaluator helpers. Require exact rounded point parity for all primary
and pre-period components and all stress contrasts. Check leave-one-person-out
range width without publishing any individual estimates. Stratified within-arm
bootstrap of the primary contrast with 10000 resamples, seed 110077. Robustness
diagnostic only. No promotion or changes to gates.

For D10 decompose squared log1p discrepancies over all comparable days by
minute step sum <100. Check co-occurrence with daily total >=1000, and more
extreme zero-minute-sum cases with that same threshold. Include simultaneous
HR and step record floors 900 and 1200. Report rounded co-occurrence support
only with at least 50 people both meeting and outside the condition. For
concentration require >=50 people in low and other days. Use participant
bootstrap of the pooled squared discrepancy share, 10000 replicates. This
does not identify which stream is correct. Recompute main day fractions
by an independent implementation, verify parity. Never use screens to
reinterpret previous contrasts as successful.
