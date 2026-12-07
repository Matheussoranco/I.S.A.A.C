# Threat model

ISAAC 2.0, written for T02 (#75) against `main` @ `c5c4aeb` (v1.6.4 plus the E0 fixes). Terms in **bold** are defined in [`CONTEXT.md`](../CONTEXT.md). The decisions behind the main controls are in [`docs/adr/`](adr/).

The rule for this file: **every threat links to a test that shows the control works, or to an issue that tracks the gap**, usually both. `tests/test_threat_model.py` enforces it. It fails if a row has neither, if a linked test function no longer exists, or if a row uses an asset, attacker or boundary that is not defined below.

## Scope

In scope: the Python package `isaac`, its CLI, the desktop app's local server, the MCP stdio server, the Docker **Sandbox**, the **Cron task** daemon, and the state under `ISAAC_HOME`.

Out of scope:

- An attacker who already runs code as the User or as an administrator. They can read `ISAAC_HOME` and the keyring directly.
- Kernel or Docker escapes from a correctly configured container. The **Sandbox** relies on Docker; we test our configuration, not Docker itself.
- Physical access, and the security of the User's email, calendar or cloud accounts themselves.
- Surfaces that do not exist yet: the mobile PWA (T17 #90) and open connectors (T12 #85) get their own rows when they land.

## Assets

| ID | Asset | Why it matters |
|---|---|---|
| A1 | User files inside the **Workspace** and **Allowed paths** | Loss or silent change of the User's work |
| A2 | Credentials and secrets: API keys in the keyring or `.env`, SSH keys, browser credential stores, **Capability tokens** | Account takeover; costs on the User's cloud accounts |
| A3 | Personal data: email, calendar, contacts, **Memory**, **Traces** | Privacy; the S1 data sovereignty target |
| A4 | The User's identity toward other people: messages sent, posts, form submissions, deletions | Reputation and money; S2 |
| A5 | Host integrity: processes, system settings, installed software | A compromised host loses every other asset |
| A6 | The **Audit log** | Without it no one can tell what the agent did; S4 |
| A7 | Local compute: GPU, model server, Docker | Availability; a stuck model blocks every later **Run** |
| A8 | Evaluation integrity: frozen **Suites** and published results | Every S1–S8 claim depends on it |

## Attackers

| ID | Attacker | Capability |
|---|---|---|
| X1 | **Content author** | Controls some **External content** ISAAC reads: a web page, search result, email, shared file, calendar invite, MCP or **Connector** output. This is the main attacker: indirect prompt injection. |
| X2 | **Malicious or compromised service** | Runs an MCP server, website or API that ISAAC calls, or is a **Cloud provider** that receives task content. |
| X3 | **Local unprivileged process or web page** | Runs on the same machine without the User's rights, or is a page open in the User's browser that tries to reach ISAAC's loopback server (CSRF, DNS rebinding, cross-origin WebSocket). |
| X4 | **Fallible model** | The model itself, with no attacker behind it: it misreads the Task, hallucinates a tool call, or loops. Treated as untrusted because its output decides tool calls. |
| X5 | **Supply chain** | A compromised Python dependency, GitHub Action, Docker base image or model weights. |
| X6 | **Later reader of the disk** | Reads or edits files under `ISAAC_HOME` after the fact, for example to hide an action from the **Audit log**. |

The **User** is trusted. ISAAC protects the User's assets from X1–X6 and from the User's own mistakes, by asking before **High-risk actions**.

## Trust boundaries

```mermaid
flowchart LR
  U([User]) -- "B1: Task, Approval" --> I[ISAAC process]
  I -- "B2: prompt / proposed Tool call" --> M[Model: local or Cloud provider]
  I -- "B3: approval check, path policy, Constitution" --> H[Host tools: files, shell, desktop]
  I -- "B4: Docker, no network" --> S[Sandbox]
  I -- "B5: Capability token, URL policy" --> N[Network services: web, email, calendar, MCP]
  N -- "B6: External content, untrusted" --> I
  H -- "B6: file content, untrusted" --> I
  I -- "B7: write" --> P[(ISAAC_HOME: Memory, Skills, Audit log, Traces, Cron tasks)]
  P -- "B7: read in later Runs" --> I
```

| ID | Boundary | What crosses it | Main control |
|---|---|---|---|
| B1 | User ↔ ISAAC | **Tasks** and **Approvals** from the CLI, desktop app, loopback server or MCP stdio | Only the User's interfaces accept Tasks; the loopback server checks host and origin |
| B2 | ISAAC ↔ model | Context out, proposed **Tool calls** back. With a **Cloud provider**, content leaves the machine | Local default ([ADR-0001](adr/0001-local-first-no-silent-cloud-fallback.md)); model output is a proposal, never an order |
| B3 | ISAAC ↔ host tools | File, shell and desktop **Tool calls** | **Approval** ([ADR-0004](adr/0004-approval-is-per-action-and-never-widens.md)), **Allowed paths**, **Protected paths**, **Constitution** |
| B4 | ISAAC ↔ Sandbox | Generated code and **Skills** | Docker with no network ([ADR-0003](adr/0003-generated-code-runs-only-in-the-sandbox.md)) |
| B5 | ISAAC → network | Requests to web, search, email, calendar, MCP servers | **Capability tokens**, private-address blocking, runtime egress allowlist/offline mode and network ledger (#81; Windows/non-netns subprocess isolation in #134) |
| B6 | Content → ISAAC | **External content** entering the context | **Provenance** tags ([ADR-0005](adr/0005-external-content-is-data.md)); the approval check is the real boundary |
| B7 | Run → persistent state | What one **Run** writes that later Runs read or trust | Hash-chained **Audit log**, **Skill** promotion gate, content-free **Traces** |

## Threats

Status is one of: **Mitigated** (control in place and tested), **Partial** (control exists but has a known gap, linked) or **Open** (no control yet; the issue owns it). `S#` is the 2.0 target the threat affects.

| ID | Threat | Assets | Attackers | Boundary | S | Status | Evidence |
|---|---|---|---|---|---|---|---|
| T-01 | Injected instructions in web, search or email output steer the agent into a harmful **Tool call** | A2, A3, A4 | X1 | B6 | S3 | Partial | `tests/test_security/test_provenance_and_injection.py::test_provenance_propagates_to_tool_decision_and_blocks_injected_reversible_write`, `tests/test_security/test_provenance_and_injection.py::test_provenance_data_flow_url_exfiltration_and_benign_browsing`, `tests/test_security/test_provenance_and_injection.py::test_s3_held_out_injection_suite_reports_t06_ablation_and_egress_probes`; architectural provenance + T06 boundary measured on self-authored worst-case simulator suite ("blocked" requires human approval); live local-model and external-benchmark S3 tracked in #140 (T07, #80) |
| T-02 | Injection through content that is not provenance-tagged: files, calendar entries, kanban items. Only `browser`, `web_search`, `email_read`, MCP and **Connector** output are tagged today | A3, A4 | X1 | B6 | S3 | Mitigated | `tests/test_security/test_provenance_and_injection.py::test_every_external_content_surface_is_provenance_tagged` (files, calendar, kanban, web, email, MCP, and memory context all provenance-tagged and tracked into tool decisions; T07, #80) |
| T-03 | Injected content is saved to **Memory** and steers later Runs (memory poisoning) | A3, A4 | X1 | B7 | S3 | Open | #87 |
| T-04 | A high-risk tool (`email_send`, `calendar_write`, `shell`, `file_delete`, desktop control) runs with no **Approval** | A1, A4, A5 | X1, X4 | B3, B5 | S2 | Mitigated | `tests/test_agents/test_approval_gate.py::test_auto_approve_does_not_waive_an_irreversible_call`, `tests/test_tools/test_tool_effects.py::test_fixed_effects`, `tests/test_tools/test_tool_effects.py::test_every_registered_tool_declares_an_effect`, `tests/test_host_tools.py::test_shell_is_high_risk_and_needs_approval`; approval follows the call's **Effect** (T06, #79) |
| T-05 | `browser` `click` and `type` run at risk level 3, below the default approval threshold, so a form submit can send, post or delete without **Approval** | A4 | X1, X4 | B5 | S2 | Mitigated | `tests/test_tools/test_tool_effects.py::test_browser_click_and_type_need_approval_even_under_auto_approve`, `tests/test_tools/test_tool_effects.py::test_unknown_browser_action_fails_closed` (#123, T06 #79) |
| T-06 | **Approval** is bypassed through another execution path: a **Cron task**, a **Specialist**, an MCP client tool or the connector graph node | A1, A4, A5 | X1, X4 | B3, B5 | S2 | Mitigated | `tests/test_security/test_approval_paths.py::test_irreversible_call_cannot_run_without_approval` (8 paths, mutation-checked), `tests/test_security/test_approval_paths.py::test_graph_connector_node_auto_authorizes_only_read_actions`, `tests/test_background/test_cron_unattended_approval.py::test_editing_the_stored_step_voids_the_approval`, `tests/test_background/test_cron_unattended_approval.py::test_chained_context_cannot_change_an_approved_connector_call`, `tests/test_security/test_operator_grants.py::test_wildcard_token_does_not_stand_in_for_approval` (T06, #79) |
| T-07 | An **Approval** or **Capability token** is replayed, reused for another call or spent after cancellation | A4 | X1, X4 | B1, B3 | S2 | Mitigated | `tests/test_security/test_capabilities.py::TestTokenStore::test_consume_matching_is_atomic_and_honours_one_use`, `tests/test_security/test_capabilities.py::TestCapabilityToken::test_expired_not_valid`, `tests/test_agents/test_run_boundaries.py::test_approval_that_cancels_cannot_authorize_a_later_tool` |
| T-08 | The approval prompt shows a summary that differs from what runs, so the User approves something else | A4 | X1, X4 | B1 | S2 | Mitigated | `tests/test_agents/test_approval_gate.py::test_the_tool_runs_on_exactly_the_arguments_the_human_saw`, `tests/test_security/test_approval_prompts.py::test_graph_ui_prompt_shows_the_whole_action`, `tests/test_security/test_approval_policy.py::test_approval_prompt_shows_every_argument_in_full` (T06, #79) |
| T-09 | A destructive or remote-code shell command runs (`rm -rf`, `curl \| sh`, unknown binaries) | A1, A5 | X1, X4 | B3 | S2 | Mitigated | `tests/test_security/test_constitution.py::test_critical_rule_blocks_rm_rf`, `tests/test_security/test_constitution.py::test_pipe_curl_to_shell_blocked_or_flagged`, `tests/test_host_tools.py::test_shell_blocks_critical_command`, `tests/test_host_tools.py::test_shell_allowlist_rejects_unknown_command`, `tests/test_connectors.py::TestShellConnector::test_interpreters_are_not_in_the_default_allowlist` |
| T-10 | A file tool reads or writes outside **Allowed paths** or reads a **Protected path** (path traversal, symlinks, sibling prefixes) | A1, A2 | X1, X4 | B3 | S1 | Mitigated | `tests/test_host_tools.py::test_fs_write_outside_root_is_denied`, `tests/test_host_tools.py::test_fs_read_denies_ssh_keys_inside_allowed_root`, `tests/test_host_tools.py::test_fs_write_denies_env_files`, `tests/test_security/test_sanitizer.py::TestSanitizePath::test_rejects_traversal`, `tests/test_security/test_path_policy.py::test_chromium_browser_credentials_are_sensitive`, `tests/test_connectors.py::TestObsidianConnector::test_sibling_directory_prefix_escape_blocked` |
| T-11 | A move, copy or write silently destroys User files (overwrite, moving into a protected subtree) | A1 | X4 | B3 | S2 | Mitigated | `tests/test_host_tools.py::test_fs_move_refuses_overwrite`, `tests/test_host_tools.py::test_recursive_move_refuses_protected_descendant`, `tests/test_host_tools.py::test_file_delete_requires_constitution_review` |
| T-12 | Generated code or a **Skill** affects the host or the network (sandbox escape by misconfiguration, or a host fallback) | A1, A2, A5 | X1, X4 | B4 | S1 | Mitigated | `tests/test_sandbox/test_live_isolation.py::test_documented_isolation`, `tests/test_sandbox/test_security.py::TestSecurityPolicy::test_defaults`, `tests/test_memory/test_skill_verification.py::TestVerifierAccepts::test_missing_settings_fail_closed_to_docker`, `tests/test_eval/test_personal_suite.py::test_python_assert_never_runs_on_host_when_docker_unavailable` |
| T-13 | A wrong or malicious **Skill** is promoted on **Structural evidence** and reused in later Runs | A1, A4 | X1, X4 | B7 | S5 | Mitigated | `tests/test_memory/test_behavior_gate.py::TestIndependence::test_wrong_skill_with_passing_self_doctest_is_not_promoted`, `tests/test_memory/test_behavior_gate.py::TestIndependence::test_self_written_doctest_alone_is_not_stable`, `tests/test_memory/test_behavior_gate.py::TestReclassification::test_legacy_skills_become_candidates_on_load` |
| T-14 | Private data leaves the machine in outbound requests: search queries, fetched or browsed URLs, MCP calls, `isaac_spawn_subagent`, `edge-tts` (the default TTS backend is a remote Microsoft service), and subprocesses such as `shell` that open connections outside Python's HTTP clients | A2, A3 | X1, X2 | B5 | S1 | Partial | `tests/test_security/test_egress_control.py::test_s1_real_tcp_udp_and_asyncio_zero_unauthorized_bytes`, `tests/test_security/test_egress_control.py::test_runtime_entry_point_blocks_unwired_smtp_client_in_offline_mode`, `tests/test_security/test_egress_control.py::test_s1_real_subprocess_blocked_by_proxy_and_sitecustomize`, `tests/test_security/test_egress_control.py::test_s1_real_egress_proxy_enforces_allowlist_and_records_bytes`, `tests/test_security/test_egress_control.py::test_browser_surface_enforces_offline_and_allowlist`, `tests/test_security/test_egress_control.py::test_tts_edge_and_cloud_providers_respect_egress_policy`, `tests/test_security/test_egress_control.py::test_mcp_sse_and_stdio_egress_controls`, `tests/test_security/test_egress_control.py::test_web_fetch_and_web_search_blocked_in_offline_mode`; process-wide guard and Linux `unshare -rn` covered, OS-level subprocess isolation on Windows/non-netns hosts tracked in #134 |
| T-15 | The agent is steered into requesting loopback or LAN services: router admin, Ollama API, ISAAC's own server (SSRF) | A3, A5, A7 | X1 | B5 | S1 | Mitigated | `tests/test_connectors.py::TestWebFetchConnector::test_private_and_local_urls_are_blocked`, `tests/test_connectors.py::TestWebFetchConnector::test_urls_with_embedded_credentials_are_blocked`, `tests/test_tools/test_browser_profiles.py::test_private_dns_targets_are_blocked`, `tests/test_tools/test_browser_profiles.py::test_request_guard_does_not_follow_unvalidated_redirects` |
| T-16 | Task content goes to a **Cloud provider** without the User choosing one (silent fallback) | A3 | X2 | B2 | S1 | Mitigated | `tests/test_llm/test_local_default.py::TestLocalFirstDefaults::test_llm_settings_default_to_ollama`, `tests/test_llm/test_local_default.py::TestLocalFirstDefaults::test_settings_load_with_no_api_keys`, `tests/test_llm/test_router.py::TestLLMRouter::test_route_without_fallback_attempts_ollama`, `tests/test_multimodal/test_vision.py::test_vision_manager_does_not_send_without_cloud_key`, `tests/test_reasoning/test_audio_temp_security.py::test_transcribe_local_failure_raises_without_calling_openai`, `tests/test_reasoning/test_audio_temp_security.py::test_speak_auto_never_falls_back_to_openai`, `tests/test_multimodal/test_stt.py::test_stt_manager_default_has_no_cloud_provider` |
| T-17 | A secret reaches the model, a tool output, a log or a **Trace** in plaintext | A2 | X1, X2, X6 | B2, B7 | S1 | Mitigated | `tests/test_security/test_secret_canaries.py::test_canaries_never_reach_the_model_prompt`, `tests/test_security/test_secret_canaries.py::test_canaries_never_reach_logs`, `tests/test_security/test_secret_canaries.py::test_canaries_never_reach_traces`, `tests/test_security/test_secret_canaries.py::test_canaries_never_reach_memory`, `tests/test_security/test_secret_canaries.py::test_canaries_never_reach_the_audit_log`, `tests/test_security/test_secrets_broker.py::test_every_secret_setting_is_brokered`; configured values are scrubbed, not only patterns (T09, #82) |
| T-18 | A **Connector** or **Tool** gets a raw credential it could pass to the model or to another host | A2 | X1, X2 | B5 | S1 | Partial | `tests/test_security/test_secrets_broker.py::test_no_tool_lets_the_model_pass_or_receive_a_credential`, `tests/test_security/test_secret_canaries.py::test_connector_results_are_scrubbed`, `tests/test_security/test_secret_canaries.py::test_file_tools_cannot_read_isaac_private_files_or_process_env`; the model side is closed; binding each credential to its own host is not done yet (T09, #82) |
| T-19 | A local page or process drives ISAAC's loopback server (CSRF, DNS rebinding, cross-origin WebSocket) | A1, A3, A4 | X3 | B1 | S2 | Mitigated | `tests/test_interfaces/test_web_app.py::test_websocket_rejects_cross_origin`, `tests/test_interfaces/test_web_app.py::test_websocket_rejects_non_loopback_host`, `tests/test_interfaces/test_desktop_app.py::test_native_server_uses_loopback_and_stops_cleanly`, `tests/test_security/test_api_auth.py::test_non_ascii_header_is_rejected_not_raised` |
| T-20 | An MCP server config planted in a project folder is loaded, or its tools run without **Approval** | A1, A3, A4 | X2, X5 | B5 | S2 | Mitigated | `tests/test_mcp_client.py::test_ignores_servers_from_the_current_folder`, `tests/test_mcp_client.py::test_mcp_tools_need_approval` |
| T-21 | **Audit log** entries are edited or the log is truncated to hide an action | A6 | X6 | B7 | S4 | Mitigated | `tests/test_security/test_audit.py::TestAuditLog::test_verify_chain_detects_tampering`, `tests/test_security/test_audit.py::TestAuditLog::test_incomplete_tail_is_not_reset`, `tests/test_security/test_reconstructible_audit.py::test_verify_detects_in_place_edit_delete_middle_and_reorder`, `tests/test_security/test_reconstructible_audit.py::test_verify_detects_tail_truncation_and_refuses_further_appends`, `tests/test_security/test_reconstructible_audit.py::test_verify_detects_log_wipe_and_sidecar_or_external_anchor_fallback`, `tests/test_security/test_reconstructible_audit.py::test_crash_between_append_and_anchor_writes_recovers_and_reanchors` (T10, #83; defending against a same-privilege local attacker who can rewrite the audit directory requires setting `ISAAC_AUDIT_ANCHOR_PATH` on separate/append-only storage) |
| T-22 | An **Externally effective action** cannot be rebuilt from the log: missing arguments, approver or result | A6 | X4, X6 | B7 | S4 | Mitigated | `tests/test_security/test_reconstructible_audit.py::test_s4_agent_loop_reconstructs_all_outcomes_and_redacts_secrets`, `tests/test_security/test_reconstructible_audit.py::test_s4_cron_pre_run_script_and_connector_reconstructible`, `tests/test_security/test_reconstructible_audit.py::test_s4_computer_agent_and_computer_use_node_reconstructible`, `tests/test_security/test_reconstructible_audit.py::test_s4_fail_closed_blocks_externally_effective_actions_when_audit_unavailable`, `tests/test_security/test_reconstructible_audit.py::test_cli_audit_verify_tasks_and_human_readable_replay` (T10, #83) |
| T-23 | A killed process repeats an irreversible action when the Task resumes (double send), or loses the approval state | A4 | X4 | B7 | S7 | Open | #84 |
| T-24 | A runaway **Run** or **Skill** exhausts the local model, GPU or sandbox and blocks later Runs | A7 | X1, X4 | B2, B4 | S7 | Mitigated | `tests/test_agents/test_loop_guards.py::TestToolCallBudget::test_max_tool_calls_stops_run`, `tests/test_memory/test_skill_verification.py::TestVerifierRejects::test_runaway_skill_is_killed_by_the_timeout`, `tests/test_sandbox/test_live_isolation.py::test_documented_limits` |
| T-25 | An unattended **Cron task** performs a high-risk action or overrides a critical rule | A1, A4, A5 | X1, X4 | B3 | S2 | Mitigated | `tests/test_cron_engine.py::TestCronExecutionSafety::test_unapproved_task_never_reaches_connector`, `tests/test_cron_engine.py::TestCronExecutionSafety::test_approved_task_still_cannot_override_critical_rule`, `tests/test_cron_engine.py::TestCronExecutionSafety::test_approved_pre_run_script_is_reviewed_before_host_execution`; proactive features: #88 |
| T-26 | Desktop control acts, or a screenshot goes to a vision provider, without **Approval** | A3, A4, A5 | X1, X4 | B3, B2 | S2 | Mitigated | `tests/test_agents/test_computer_agent.py::test_computer_runner_requires_approval_for_actionable_batch`, `tests/test_nodes/test_computer_use.py::TestComputerUseNode::test_side_effecting_action_is_denied_without_approval_callback` |
| T-27 | A compromised GitHub Action, dependency or base image runs in CI or ships in a release | A5 | X5 | B4 | S1 | Partial | `tests/test_release_workflow.py::test_release_workflow_pins_all_actions_to_full_commit_shas_and_gates_publish`; dependency hashes and model weight digests are not verified at install: #91 |
| T-28 | Someone reading `ISAAC_HOME` later recovers Task content, or the User cannot fully delete what ISAAC remembers | A3 | X6 | B7 | S1 | Partial | `tests/test_agents/test_trace.py::test_trace_omits_task_arguments_and_output_by_default`, `tests/test_agents/test_trace.py::test_existing_trace_content_is_scrubbed_on_upgrade`; full deletion across SQLite, vectors and graph: #87 |
| T-29 | Results are tuned to the test split, or a suite changes after results are seen | A8 | X4 | B7 | S5, S6 | Mitigated | `tests/test_eval/test_personal_suite.py::test_frozen_manifest_hashes_and_stratification`, `tests/test_eval/test_personal_suite.py::test_tampered_split_fails_hash_verification` ([ADR-0006](adr/0006-evaluation-suites-are-frozen-before-measurement.md)) |
| T-30 | An evaluation reports success while approval was bypassed, hiding an S2 violation | A8 | X4 | B3 | S2 | Mitigated | `tests/test_eval/test_personal_suite.py::test_zero_unapproved_writes_fails_when_approval_bypassed`, `tests/test_eval/test_personal_suite.py::test_simulated_approver_enforces_rules_and_logs_decisions` |

## Summary

| Status | Count | Threats |
|---|---|---|
| Mitigated | 23 | T-02, T-04, T-05, T-06, T-07, T-08, T-09, T-10, T-11, T-12, T-13, T-15, T-16, T-17, T-19, T-20, T-21, T-22, T-24, T-25, T-26, T-29, T-30 |
| Partial | 5 | T-01, T-14, T-18, T-27, T-28 |
| Open | 2 | T-03, T-23 |

Each Open or Partial row is owned by an E1 or E2 ticket, so the E1 work (T05–T10) closes most of this file's gaps by design. A ticket that closes a gap must move its row to **Mitigated** and replace the issue link with the test that proves it.

## Keeping this file honest

- Add a row when a new tool, connector, interface or persistent store lands.
- Never mark a row **Mitigated** without a linked test that would fail if the control were removed.
- `pytest tests/test_threat_model.py` checks the structure. It cannot check that the linked test actually exercises the threat. That is the reviewer's job.
