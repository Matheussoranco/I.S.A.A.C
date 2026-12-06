# Evaluation suites are frozen by hash before measurement

Status: accepted (spec #71 constraint 6)

Each **Suite** has a dev split and a test split, locked by a SHA-256 manifest that the loader checks (T03 #76). The test split is never used for development, and once a result exists the suite is not changed. A fix ships as a new suite version, with the old result kept. Null and negative results are published. A measurement that could not be taken is `NOT_RUN`, never left out.

This costs us suites that keep known flaws until the next version. The alternative, fixing tasks as we find them, would let every S5 and S6 number drift toward what the current code happens to pass.
