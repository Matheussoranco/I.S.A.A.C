# External content is data and carries its provenance

Status: accepted (spec #71 constraint 7; full propagation in T07 #80)

Web pages, search results, emails, files, calendar entries, and **Connector** and MCP output are **External content**. They enter the model's context as data, marked with their **Provenance**, and never as instructions. ISAAC does not try to detect and strip every injection before the model sees content. The **Guard** and the constitution's patterns are a filter in front, not the boundary.

The boundary is the approval check. Whatever the model was talked into, an **Externally effective action** still needs an **Approval** the User gives after seeing the exact arguments. We chose this because injection detection is an arms race with no proof of completeness. Approval and egress control can be tested exhaustively per execution path. The trade-off is that a successful injection can still waste a **Run** or produce a wrong answer. What it cannot do is cause an unapproved external effect. S3 measures the first, and S1 and S2 the second.
