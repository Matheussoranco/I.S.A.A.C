# Generated code runs only in the Docker sandbox

Status: accepted

Code the model writes, and **Skills** under verification, run only in the Docker **Sandbox**: no network, all capabilities dropped, read-only root, `nobody` user, seccomp allowlist, memory, CPU and PID limits. Without Docker, the `code` tool and **Promotion** are unavailable. There is no automatic fallback to running on the host. `ISAAC_SKILL_VERIFICATION_REQUIRE_SANDBOX=false` is a development and test switch, not a supported mode.

The obvious alternative was a host fallback with the AST import scanner in front of it, which would make ISAAC work on more machines. We rejected it because the scanner is a heuristic: one missed import gives the model's code the User's full account. The cost is that Docker becomes a hard dependency for code execution, and on Windows that means a working Docker Desktop (#94).
