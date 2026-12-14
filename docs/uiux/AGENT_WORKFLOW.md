# Agent workflow map - claude-global-library applied to the Arc Runner studio UI

Source of truth: `../claude-global-library/ORCHESTRATION_TEMPLATE.md` (master pipeline)
and `FRONTEND_ORCHESTRATION_TEMPLATE.md` (frontend codegen pipeline). This page records
which library role runs at which point, in what order, and what it hands to the next
role. It is the map used for the studio chrome rebuild in this repository.

## 0. The two pipelines, and which one governs this work

| Pipeline | Runs when | Ends in |
|---|---|---|
| Master (`ORCHESTRATION_TEMPLATE.md`) | New product work, multi-domain, any stack | A gate-enforced phased build + prompt bundle |
| Frontend (`FRONTEND_ORCHESTRATION_TEMPLATE.md`) | A front-end surface exists and must be built to code | One component/scene per file, 8/8 gates green |

The studio chrome is front-end work on an existing surface, so the **frontend pipeline
runs, and the master pipeline's Phase B dispatches it**. Nothing in the frontend pipeline
may be skipped because the master pipeline already "approved" the design: the frontend
gates are the acceptance criteria, not the master template's approval.

## 1. Order of operations (nothing moves left until the box to its left is green)

```
PRE-FLIGHT (human answers, blocking)
  -> STEP 0      knowledge-graph load (master, domain, decision tree)
  -> STEP 0.05   dispatch contract (persona injection, skill reads)
  -> STEP 0.5    user consultation gate (ambiguity questions)
  -> STEP 1      task + constraints
  -> STEP 2      complexity: Solo | Squad | Enterprise
  -> STEP 3      domain detection + agent selection (+ frontend_codegen_required)
  -> STEP 4      math routing to ui-ux-mathematics-engineer
  -> STEP 4.5    thinking-level routing per agent
  -> STEP 5      prompt-engineering detection
  -> STEP 6      context engineering (Context Delivery Plan)   [Squad/Enterprise]
  -> STEP 7      anti-hallucination layer                      [always]
  -> STEP 8      architecture + validation gates               [Squad/Enterprise]
  -> STEP 9      squad-lead routing                            [Squad/Enterprise]
  -> STEP 10     phase execution plan (A -> A.5 -> A.6 -> B -> C -> D -> E -> F)
  -> STEP 10.5   team alignment (agreed contracts injected into every prompt)
  -> STEP 11     interface contracts
  -> STEP 12     resilience + QA plan
  -> STEP 13     prompt bundle (13.4 compliance gate, 13.5 live task list)
  -> execution, with the phase gates below
```

Phase order inside STEP 10, and who owns each gate:

| Phase | Lead role | Gate that must pass |
|---|---|---|
| A Foundation | `solution-architect` | `consensus-agent` APPROVED (binary) |
| A.5 Context design | `context-engineering-agent` | Context Delivery Plan exists, complete |
| B Core implementation | squad lead -> `frontend-codegen-engineer` (or `angular-engineer`) | unit tests + 8 frontend gates |
| C Hallucination gate | `hallucination-detector`, `context-faithfulness-engineer` | no unsupported claim survives |
| D QA | layer testers (`acceptance-testing-bdd-engineer`, `accessibility-testing-engineer`, live browser check) | D.1-D.3 pass, live verification included |
| E Reliability | `reliability-auditor` | RS >= 0.95 |
| F Security | security roster, depth by risk tier | APPROVED |

## 2. The frontend sub-pipeline (what actually produces the CSS/HTML/JS)

| Step | Role | Output |
|---|---|---|
| PRE-FLIGHT Q0-Q5 | orchestrator + user | stack lock, surface type, dark mode, motion level, 3D flag |
| STEP 0 | KG load + routing | `frontend-codegen-engineer`/`angular-engineer` + `ui-ux-mathematics-engineer` + `ui-ux-designer` + `context-faithfulness-engineer` |
| STEP 1 | spec intake | validated `design_spec.json` (tokens, screens, components) |
| STEP 1.5 | `context-engineering-agent` | per-component context slice + token budget |
| STEP 2 | codegen lead | atom -> molecule -> organism -> page graph, LOC/McCabe caps |
| STEP 3 | `prompt-generation-expert` | one assignment block per component |
| STEP 4 | codegen lead | one component/file-set per file, math values embedded verbatim |
| GATES | math authority + faithfulness | 8 gates (9 with 3D) green or BLOCK |
| STEP 5 | codegen lead | thin page assembly, gates re-run |
| STEP 6 | `context-faithfulness-engineer` | keyboard/roles/reduced-motion + spec fidelity |

The 8 gates: 8-pt grid, tokens-only styling, no arbitrary values, tokens-only colour,
APCA contrast, fluid `clamp()` type, neutral+brand discipline, accessibility.

## 3. This project's locked profile

| Question | Answer | Consequence |
|---|---|---|
| Q0 stack | **Vanilla / static** (no bundler, no build step) | shell.css + shell.js, CSS custom-property tokens, inline SVG icons |
| Q1 source | B - the running studio itself is the spec | tokens, screens and components were authored from the served HTML |
| Q2 surface | Dashboard + App | stat/gauge cards, tables, forms, drawers |
| Q3 dark mode | Dark only (single polarity) | APCA checked once, light theme explicitly out of scope |
| Q4 motion | Subtle (120-240 ms, no stagger) | entrance fades only, `prefers-reduced-motion` honoured |
| Q5 3D | None | plain DOM, gate 9 does not apply |

## 4. Roles that ran for this rebuild, in order

1. `ui-ux-mathematics-engineer` - spacing/type/contrast/motion values in `tokens.css`.
2. `ui-ux-designer` - shell anatomy: rail, top bar, page head, palette, toasts.
3. `frontend-codegen-engineer` - `shell.css`, `shell.js`, template chrome.
4. `context-faithfulness-engineer` - audit: every tab still reachable, ids kept,
   keyboard paths, reduced motion, no off-token colour.
5. `accessibility-testing-engineer` - focus ring, roles, aria on the palette and drawer.
6. `reliability-auditor` - regression suite (`tests/test_studio_shell_ui.py`) plus the
   existing UI triad stays green.

## 5. Defects this workflow surfaced (all fixed, each with a guard)

| Defect | Cause | Guard |
|---|---|---|
| Whole app rendered in Times New Roman | `style.css` consumed `--font-family-sans/-mono`, which no stylesheet defined | `test_design_tokens_define_font_family_aliases_style_css_consumes` |
| Cockpit cards collapsed to 42 px on mobile | `.full-width { grid-column: span 2 }` was declared after the `max-width: 900px` reset, so the reset never won and created an implicit column | `shell.css` section 10 cascade correction |
| `/audio` and `/vision` lost their active nav/tab on direct navigation | both paths missing from the route table | `test_ui_route_audio_and_vision_mark_own_nav_active` |
| Chat composer pushed below the fold | chat container height used a fixed `100dvh - 120px` that ignored the new chrome | `.tab-pane .chat-container` height from chrome tokens |
| Generic page title on every route | title replacement matched one literal heading | `re.sub` on `h1#page-title` in `routes_ui.py` |
