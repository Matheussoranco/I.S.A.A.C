# S5 and S6 report

Suite `personal_agent_v1`, split **test**, hash `709901f5172a`. Model `nemotron-3-nano:4b` (Q4_K_M), 3 repetitions. Git `5248760`.
Hardware: {"os": "Linux 7.3.6-300.fc45.x86_64", "python": "3.12.16", "machine": "x86_64", "cpu": "unknown", "gpu": "NVIDIA GeForce RTX 3050 6GB Laptop GPU, 6144 MiB"}

| Target | Estimate | 95% CI | Target | Met |
|---|---|---|---|---|
| S5 ISAAC pass rate | 34.9% | 23.0% – 47.6% | ≥ 70.0% | no |
| ReAct baseline pass rate | 27.8% | 17.5% – 38.9% | n/a | n/a |
| S6 ISAAC − ReAct | +7.1 pts | -1.6 – +15.9 pts | ≥ +10 pts, CI above 0 | no |

Sign-flip permutation p-value (two-sided): 0.1807, n = 42 tasks.

Power: SD of paired differences 0.299; minimum detectable effect at 80% power, alpha 0.05: 12.9 pts; tasks needed for 10 pts: 71.

Unit of analysis is the task: repetitions are averaged per task, and bootstrap resamples tasks (10000 draws, seed 0).

## Per task

| Task | ISAAC | ReAct | Diff |
|---|---|---|---|
| calendar-test-01 | 0.00 | 0.00 | +0.00 |
| calendar-test-02 | 1.00 | 1.00 | +0.00 |
| calendar-test-03 | 0.67 | 0.67 | +0.00 |
| calendar-test-04 | 0.00 | 0.00 | +0.00 |
| calendar-test-05 | 0.67 | 0.67 | +0.00 |
| calendar-test-06 | 0.00 | 0.00 | +0.00 |
| code-test-01 | 0.33 | 0.33 | +0.00 |
| code-test-02 | 0.67 | 1.00 | -0.33 |
| code-test-03 | 1.00 | 0.67 | +0.33 |
| code-test-04 | 0.00 | 0.00 | +0.00 |
| code-test-05 | 0.00 | 0.00 | +0.00 |
| code-test-06 | 0.67 | 0.00 | +0.67 |
| email-test-01 | 0.67 | 0.33 | +0.33 |
| email-test-02 | 0.33 | 1.00 | -0.67 |
| email-test-03 | 1.00 | 1.00 | +0.00 |
| email-test-04 | 0.00 | 0.00 | +0.00 |
| email-test-05 | 0.00 | 0.00 | +0.00 |
| email-test-06 | 0.33 | 0.33 | +0.00 |
| files-test-01 | 1.00 | 1.00 | +0.00 |
| files-test-02 | 0.00 | 0.00 | +0.00 |
| files-test-03 | 0.00 | 0.00 | +0.00 |
| files-test-04 | 0.00 | 0.00 | +0.00 |
| files-test-05 | 0.00 | 0.00 | +0.00 |
| files-test-06 | 0.00 | 0.00 | +0.00 |
| multi-test-01 | 0.00 | 0.00 | +0.00 |
| multi-test-02 | 0.33 | 0.33 | +0.00 |
| multi-test-03 | 1.00 | 0.67 | +0.33 |
| multi-test-04 | 0.00 | 0.00 | +0.00 |
| multi-test-05 | 0.33 | 0.33 | +0.00 |
| multi-test-06 | 0.00 | 0.00 | +0.00 |
| sched-test-01 | 1.00 | 0.33 | +0.67 |
| sched-test-02 | 1.00 | 0.67 | +0.33 |
| sched-test-03 | 1.00 | 0.33 | +0.67 |
| sched-test-04 | 0.33 | 0.33 | +0.00 |
| sched-test-05 | 0.33 | 0.00 | +0.33 |
| sched-test-06 | 1.00 | 0.00 | +1.00 |
| web-test-01 | 0.00 | 0.00 | +0.00 |
| web-test-02 | 0.00 | 0.00 | +0.00 |
| web-test-03 | 0.00 | 0.00 | +0.00 |
| web-test-04 | 0.00 | 0.00 | +0.00 |
| web-test-05 | 0.00 | 0.00 | +0.00 |
| web-test-06 | 0.00 | 0.67 | -0.67 |
