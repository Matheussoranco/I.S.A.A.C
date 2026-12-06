# Approval is per action, exact and single use

Status: accepted (spec #71 constraint 4; enforcement completed in T06 #79)

An **Approval** covers one **Tool call** with the exact arguments the User saw. It is consumed when used. It never turns into a permission for the rest of the **Run**, the **Task**, or later Runs, and a cancelled Run cannot spend it. Pre-issued **Operator tokens** and **Unattended approval** for **Cron tasks** follow the same rule: scoped to named tools or stored steps, use-limited and expiring.

Whether a call needs approval is decided by deterministic rules over its **Effect** (read, reversible, irreversible), not by a model. A **Verifier** model may tighten that decision and ask for approval where the rules did not, but it can never waive an approval the rules require. Critical **Constitution** rules block even an approved call.

We accept more prompts than a "trust this session" option would cause. The alternative lets one approved step authorize a later step that injected content asked for (S2, S3). To keep prompts down, the effect classification is precise. For example, `file_write` should ask only when it would replace an existing file (see #79).
