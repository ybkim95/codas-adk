# D21 correction after D21b

The Fitbit Web API data dictionary, sleep section, lists totalMinutesAsleep
and totalTimeInBed as sums over the day. Clock timestamps are at log level.
D21 presumed comparable aggregation. That gate is invalid as main-log QC.
D21b assesses availability of non-null fields among unique main-tagged
rows only. No inference about presence of a true night or its duration.
Keep all decisions closed. Never rescue the effect study. In development
alone quantify QC consequences with original per-log fields sl and bed,
checking the unique main-date match to extended start and end. Agreement
does not establish same underlying log ID. Compute only differences in
filter indicators in the D21b denominator, no sleep duration effects.
Specifically compare excess length failures, change in valid classification,
and excess joint pattern of extended total exceeding main clock span by
>5 min when original bed agrees within 5 min, on all dates and before
other exclusions. Suppression as d21_diag. No causal interpretation.
