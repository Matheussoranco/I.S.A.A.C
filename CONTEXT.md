# I.S.A.A.C.

A local-first personal agent: it takes tasks from one person, the **User**, and carries them out with tools on that person's machine and accounts. Every external effect is either read-only or approved by the User.

## People and roles

**User**:
The one person ISAAC works for. Only the User gives **Tasks** and **Approvals**.
_Avoid_: operator (except in **Operator token**), owner, customer

**Engineering Lead**:
The repository owner. Merges pull requests and sets the S1–S8 targets.
_Avoid_: maintainer, admin

## Work

**Task**:
A goal the User gives in natural language. One Task produces one or more **Runs**.
_Avoid_: job, request, prompt, query

**Run**:
One attempt by the agent loop or graph to complete a **Task**, from start to a stop reason. It has a budget of iterations, **Tool calls** and time.
_Avoid_: session, execution, episode

**Tool**:
A named capability the model may call during a **Run**, with a declared **Risk level**.
_Avoid_: function, action, plugin

**Tool call**:
One invocation of a **Tool** with concrete arguments, proposed by the model and run only after the approval check.
_Avoid_: action, step

**Connector**:
A **Tool**-like adapter to an outside system (web, email, calendar, shell, notes) that runs only with a **Capability token**.
_Avoid_: integration, plugin

**Specialist**:
A role-scoped sub-agent (coder, researcher and so on) that the orchestrator gives part of a **Task** to. It is held to the same **Approval** rules as the main loop.
_Avoid_: expert (the `experts` package is a different thing), worker

**Cron task**:
A **Task** stored to run on a schedule without the User present. It is inert unless the User gave **Unattended approval**.
_Avoid_: job, scheduled job, routine

**Skill**:
A reusable Python function ISAAC learned from a past **Run** and keeps in the skill library.
_Avoid_: macro, snippet, recipe

**Promotion**:
Moving a **Skill** into the library after it passes verification. What counts as evidence is in **Behavioral evidence**.
_Avoid_: approval (that word is reserved), publishing

**Behavioral evidence**:
Proof that a **Skill** does the right thing, from a test that ran its code and checked the result. Opposed to **Structural evidence**.

**Structural evidence**:
Proof only that a **Skill** loads or has the right shape, such as a successful `import`. It never justifies **Promotion** to stable.

## Control

**Risk level**:
An integer from 1 to 5 that a **Tool** declares for itself, and may raise per call. Level 4 and above always needs **Approval**.
_Avoid_: severity, danger level

**Effect**:
What a **Tool call** does to the world outside the **Run**: *read* (nothing changes), *reversible* (it can be undone) or *irreversible* (sent, published, paid, deleted, credentials changed).
_Avoid_: side effect, impact

**Externally effective action**:
A **Tool call** whose **Effect** is reversible or irreversible and lands outside the **Workspace**: email, calendar, web forms, posts, purchases, host files, credentials.
_Avoid_: write, mutation

**High-risk action**:
An **Externally effective action** that the spec says needs per-action **Approval**: payment, sending a message, deletion, publishing, changing a credential. Counted by S2.

**Approval**:
The User's yes to one specific **Tool call** with its exact arguments. It is used once and never widens to the rest of the **Run** or **Task**.
_Avoid_: consent, permission, confirmation, authorization

**Unattended approval**:
An **Approval** the User gives when creating a **Cron task**, covering only that task's stored steps. It expires and runs out after a set number of runs; editing the stored steps voids it.

**Secret reference**:
The name of a credential, written `secret://<name>`, which is all the model, prompts, logs, **Traces**, **Memory** and the audit log ever see. The value is resolved only inside the **Tool** or **Connector** that uses it.
_Avoid_: key, secret (for the reference itself)

**Capability token**:
A scoped, expiring, use-limited grant to call one **Tool** or **Connector**. The approval check consumes it at execution time.
_Avoid_: permission, key, API key

**Operator token**:
A **Capability token** the User issues in advance. It stands in for one live **Approval**.

**Verifier**:
An independent check, model or rule, that reviews a **Tool call** before it runs. It may tighten a decision, never loosen one.
_Avoid_: critic (except the constitution's LLM critic), judge

**Constitution**:
The fixed rules every **Tool call** is checked against. Its *critical* rules cannot be overridden, even with **Approval**.
_Avoid_: policy, guardrails

**Guard**:
The check at the start of a **Task** that scores the User's input for prompt injection.
_Avoid_: filter, firewall

## Places

**Workspace**:
The directory a **Run** may read and write freely. Effects inside it count as reversible.
_Avoid_: sandbox (that is a different thing), project folder

**Allowed paths**:
The host directories outside the **Workspace** that host file **Tools** may touch, as the User configured them.

**Protected path**:
A path no **Tool** may read or write, wherever it is: SSH keys, cloud credentials, `.env` files, private keys, browser credential stores.
_Avoid_: blocked path, deny-list entry

**Sandbox**:
The isolated Docker container where generated code and **Skills** run, with no network and no host access.
_Avoid_: container (in prose), VM, jail

**`ISAAC_HOME`**:
The directory that holds all of ISAAC's state for one profile: memory, skills, audit log, traces, settings.

## Information

**External content**:
Anything ISAAC did not get from the User directly: web pages, search results, emails, files, calendar entries, **Connector** and MCP output. It is data, never an instruction.
_Avoid_: input (ambiguous), context

**Provenance**:
The label on a piece of content that records where it came from and whether it is trusted. **External content** is always untrusted.
_Avoid_: source tag, origin

**Memory**:
What ISAAC keeps between **Runs**: episodic (past Runs), semantic (facts) and procedural (**Skills**), plus the User profile.
_Avoid_: history, knowledge base (except the semantic graph)

**Audit log**:
The append-only, hash-chained record of security-relevant events (**Tool calls**, **Approvals**, denials, **Capability token** use).
_Avoid_: log (alone), history, trace

**Trace**:
The record of a **Run**'s timing and events, kept for debugging. By default it omits content. It is not evidence of what happened; the **Audit log** is.
_Avoid_: audit, telemetry

## Models

**Local model**:
A model served on the User's machine, by Ollama or an OpenAI-compatible local server. This is the default.

**Cloud provider**:
A model API off the User's machine. Used only when the User selects it, never as a silent fallback.
_Avoid_: remote model, API model

**Reference hardware**:
The machine every result is reported against: RTX 3050 6 GB GPU, Windows 11.

## Evaluation

**Suite**:
A frozen set of evaluation tasks with a hash-locked manifest and separate *dev* and *test* splits.
_Avoid_: benchmark (for our own suites), dataset

**Checker**:
A deterministic function that decides pass or fail from the final state of the fake world, not from the model's answer text.
_Avoid_: grader, judge, scorer

**`NOT_RUN`**:
The status of a measurement that could not be taken (no model, no Docker, no access). It is reported, and never counted as a pass or a fail.
