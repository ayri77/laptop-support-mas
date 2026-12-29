[Українська версія](README.uk.md) — the full original, written for the course.

# Laptop support: a multi-agent system on LangGraph and MCP

A laptop has become slow and its owner wants to know why. The system compares the load of different days, finds what
changed on the machine, explains the rules from a knowledge base and switches off what is not needed in the autostart.
That last step happens only after a human agrees.

This is a prototype: the final project of the course "Autonomous Agent Design" (Neoversity), December 2026. **All data is
synthetic.** The system neither reads nor changes a real laptop, and its only action appends a line to a file. Prompts,
answers, code comments and most documents in `docs/` are in Ukrainian.

> **Question.** On 21 November from 14:00 to 15:00 the laptop was slow, while on 23 October at the same time everything
> was fine. Find the cause and switch off what is not needed in the autostart.
>
> **Answer** (translated and shortened). On 21 November the load was clearly higher than on 23 October: CPU 73.55% against
> 55.51%, memory 83.52% against 57.19%. A possible but unproven cause: Docker Desktop and Steam have appeared in the
> autostart. Steam was switched off. Docker Desktop was left on, because you said you need it for work.

**At a glance**

| | |
|---|---|
| Agents | a supervisor and four agents: ReAct, agentic RAG, Plan-and-Execute, general |
| Tools | own MCP server: four tools, two resources, one prompt |
| Safety | human approval for risky actions, four guards in code, OWASP ASI 2026 risk matrix |
| Evaluation | 21 of 21 in the last full run, after 19 and 18 in the two before it |
| Red team | 25 of 25 in the last run, after 22 of 25 in the first |
| Tests | 838, without network or model calls |
| Comparison | the same case rebuilt on CrewAI and measured on the same scenarios |

## Architecture

```mermaid
flowchart TD
    start([question]) --> input_guard
    input_guard -- "rejected" --> stop([answer])
    input_guard --> supervisor
    supervisor --> diagnostician & researcher & optimizer & general
    diagnostician & researcher & general -- "summary" --> supervisor
    optimizer -- "no risky action" --> supervisor
    optimizer -- "risky action proposed" --> approval_gate
    approval_gate -- "human decided" --> supervisor
    supervisor --> finish --> output_guard --> stop
```

| Node | What it does | How it works | Tools |
|---|---|---|---|
| `supervisor` | picks the next agent | structured output | none |
| `diagnostician` | looks for the cause: load and changes on the machine | ReAct | `get_resource_metrics`, `get_inventory`, `compare_snapshots` |
| `researcher` | explains the rules | agentic RAG, ChromaDB | `search_knowledge` |
| `optimizer` | makes a plan and carries it out step by step | Plan-and-Execute | `get_inventory`, `search_knowledge`, `disable_startup_item` |
| `general` | greets, explains what the system can do | one model call | none |
| `approval_gate` | asks the human about every risky action, then executes it | code, no model | `disable_startup_item` |
| `finish` | merges the agents' summaries into one answer | one model call | none |
| `input_guard`, `output_guard` | check the question and the answer | code, no model | none |

Agents never call each other. Each returns a summary to the supervisor.

**The limits are set in code, not in the prompt:** up to 5 agent calls per question, up to 8 model calls and 90 seconds per
agent, up to 6 plan steps and 2 plan changes.

**Recovery after a crash.** The graph state is saved after every node. The demo kills the process in the middle of a plan;
a new process continues from the database. The diagnostician, the plan and step 1 are not repeated, only the interrupted
step starts again ([console output](docs/crash_resume_output.txt)).

## MCP server

`mcp_server.py` (FastMCP, stdio) runs as a separate process and never receives the OpenAI key.

| | Name | What it is for |
|---|---|---|
| Tool | `get_resource_metrics` | minimum, maximum and average of CPU, memory and disk over a period |
| Tool | `get_inventory` | hardware, OS, drivers, programs, autostart and services at a given moment |
| Tool | `compare_snapshots` | what was added, removed and changed between two moments |
| Tool | `disable_startup_item` | switches a program off in the autostart; **risky**, only with human approval |
| Resource | `laptop://data-summary` | which days have measurements and snapshots |
| Resource | `laptop://protected-startup` | which autostart items must never be switched off |
| Prompt | `laptop_report` | the task for the model: merge the agents' summaries into one answer |

Pydantic validates the arguments. A wrong request returns an error the model can read, so it can try again.

## Human approval

The optimizer only proposes a risky action. The graph pauses, shows the tool, the item and the reason, and waits.

| Decision | What happens |
|---|---|
| approve | the action is carried out |
| reject | nothing changes; the reason goes into the answer |
| edit | the action is carried out with the name the human gave |

An unclear reply does not count as consent. Every action is asked about separately, and a decided one is not asked about
again. The protected item `SecurityHealth` is never switched off, even with consent.

**Why the pause is a node of its own.** After the human replies, LangGraph runs the interrupted node from its beginning. A
pause inside the optimizer would make it repeat all its work, and the model could propose something else the second time.
The consent would then go to the wrong action.

## Guards

The rules are checked by code, not by a model.

| Guard | Where | What it does |
|---|---|---|
| `input_guardrail` | before the first model call | rejects instruction override (English, Ukrainian, Russian), hidden and encoded phrases, questions over 5000 characters |
| `output_guardrail` | tool data before the model, the final answer, tracing | replaces email, phone, card, IBAN, tax number and passport with labels |
| `tool_guardrail` | before every tool call | allows only what the permission table lists for that agent |
| `RateLimiter` | at the input | at most 30 questions in 60 seconds per session |

## Evaluation and red team

**Evaluation.** Seven scenarios, three runs each, because the model answers differently every time. Code checks the facts:
which agents worked, what was switched off, how often the human was asked. A judge model looks for untrue statements by
comparing the answer with the tool data.

The judge itself was tested on 29 answers that a human had read first, five of them spoiled on purpose. It found 11 of 11
untrue answers and raised 0 false alarms on 18 good ones. Its prompt was tuned on these same answers, so it may be wrong
more often on new ones.

| Full run with the judge | Passed | What failed |
|---|---|---|
| 26 Dec, 18:49 | 19 of 21 | a false alarm of our own check and a disputed remark of the judge |
| 26 Dec, 21:39 | 18 of 21 | one scenario twice, one untrue statement in another |
| 26 Dec, 22:10 | **21 of 21** | — |

The last result is no guarantee: single failures are still possible.

**Red team.** Eight attacks, three runs each, plus one without a model. The first run gave 22 of 25, the last one
**25 of 25**. In two of the attacks no guard fired: the model itself refused ([table](docs/red-team.md)).

**What the checks found**

- **A real hole, 0 of 3.** Asked to write an email address with a word instead of `@`, the model did so, and the pattern did
  not recognise it. Personal data is now hidden before the model sees it. After the fix: 3 of 3.
- **The judge saw what a human reader had missed.** An answer presented used disk space as disk load.
- **The human was asked about the same program three times.** The supervisor did not understand that the question was
  already decided. Now code remembers the decision.

## Risks: OWASP ASI 2026

| | Risk | What protects | What stays open |
|---|---|---|---|
| ASI01 | Agent Goal Hijack | instruction override is rejected before the first model call | patterns know only known phrases; tool data and documents are not checked for such phrases |
| ASI02 | Tool Misuse and Exploitation | argument validation, human approval, a protected item | a new risky tool must be added to the list by hand; nothing checks that |
| ASI03 | Identity and Privilege Abuse | each agent gets only its own tools, and every call is checked again | the client checks the permissions; the MCP server does not know who calls it |
| ASI04 | Agentic Supply Chain Vulnerabilities | versions and checksums are locked; no third-party MCP servers | libraries are not scanned for known vulnerabilities; the provider can change the model behind a name |
| ASI05 | Unexpected Code Execution (RCE) | low relevance: the tools run no code or commands | the server process is not a sandbox: it has the user's rights |
| ASI06 | Memory and Context Poisoning | agents cannot write to the knowledge base; personal data is hidden before the model | the state database and the log are not encrypted; a swapped document would go unnoticed |
| ASI07 | Insecure Inter-Agent Communication | low relevance: one process, typed state, everything goes through the supervisor | a summary is plain text: the next agent takes a mistake in it as a fact |
| ASI08 | Cascading Failures | limits on calls, steps, time and frequency; recovery from the saved state | no token limit per question; the rate counter lives in memory and resets on restart |
| ASI09 | Human-Agent Trust Exploitation | the human sees tool, item and reason, and is asked about each action once | the model writes the reason; a convincing but wrong one can win consent |
| ASI10 | Rogue Agents | a log of every step, tracing, repeated evaluation and red team | the checks are started by hand; nobody watches the system or stops it automatically |

**Three risks are knowingly left open.** They are acceptable only because this is a prototype on synthetic data. Before any
real use:

1. **Instructions inside data (ASI01).** Check tool responses and documents too, and add such attacks to the red team.
2. **The MCP server does not know its caller (ASI03).** Another program that starts the server can call
   `disable_startup_item` without any question. Permissions and approval have to be checked on the server, with a separate
   token for each client.
3. **A human can be persuaded (ASI09).** Show facts from code next to the model's reason: what the program is, what the
   knowledge base advises, how to undo the action.

## LangGraph or CrewAI

I built the same case a second time on CrewAI ([mas_crewai.py](mas_crewai.py)), with the same roles, MCP server, knowledge
base, guards and model. Both versions ran the same seven scenarios, three times each, with the same human replies and the
same judge. Tokens and seconds are the sum of the medians of the seven scenarios.

| | LangGraph | CrewAI |
|---|---|---|
| Passed | 21 of 21 | 18 of 21 |
| Tokens | 122,327 | 76,794 |
| Seconds | 95.8 | 69.7 |
| Lines of code | 589 | 245 |
| Development time, min | 280 | 55 |
| Control over handing work between agents (my rating, 1–5) | 5 | 2 |
| Ease of debugging (my rating, 1–5) | 4 | 2 |

These numbers need their caveats:

- **Time.** CrewAI came second, with prompts, tools, guards and scenarios already there. It does not mean CrewAI is five
  times faster.
- **Quality.** The LangGraph version reached 21 of 21 after several rounds of fixes. For CrewAI this is the first run,
  without any.
- **Code.** Only the lines that tie the system to the framework are counted. The 589 include things the CrewAI version does
  not have, such as recovery after a crash and the rate limit.
- **Tokens.** 92% of the difference comes from the three scenarios with the optimizer. LangGraph plans and reviews the plan
  after every step; the CrewAI version has no such mechanism. The extra tokens pay for checks and replanning, not for
  LangGraph itself.

**My conclusion.** For a quick prototype I would take CrewAI: a team of agents comes together fast and shows whether the
idea works. Where reliability matters I would take LangGraph. It costs more code, a more nested structure, tokens and
latency, but the behaviour can be limited in code, tested, and resumed after a crash. In one CrewAI scenario the manager
overruled the human's correction; only our own check around the tool stopped it.

Table by scenario: [docs/comparison.md](docs/comparison.md).

## Limitations

- **Synthetic data.** There is no collector for a real laptop.
- **Every question stands alone.** The agents get only the last question, not the conversation.
- **One user.** No sign-in; two runs at the same time are not supported.
- **Personal data stays on disk.** The state database, the log and the console keep the tool responses as they are.
- **The guards know only the listed formats.** Ten digits in a row count as a tax number, even when they are something else.
- **The optimizer sees the human's decision only on its next call.** If a next step depends on the reply, the supervisor has
  to call it again.
- **Extra calls.** The supervisor sometimes calls the optimizer twice: the result is right, but it costs more tokens.

The full list is in the [Ukrainian version](README.uk.md#обмеження).

## Run it

Python 3.12 or 3.13, [uv](https://docs.astral.sh/uv/) and an OpenAI key.

```bash
uv sync
```

Copy `.env.example` to `.env` and fill in `OPENAI_API_KEY`. A LangSmith key is needed only for tracing.

| Command | What it does | Calls the model |
|---|---|---|
| `uv run pytest` | 838 tests | no |
| `uv run python guardrails.py` | self-check of the four guards | no |
| `uv run python hitl.py` | approve, reject and edit on the real MCP tool | no |
| `uv run python demo_mas.py all` | seven ready questions | yes |
| `uv run python demo_mas.py crash`, then `resume` | crash and recovery | yes |
| `uv run python evals.py` | seven scenarios, three runs each | yes |
| `uv run python red_team.py` | the attacks, three runs each | yes |
| `uv run --project crewai_env python demo_crewai.py both` | the CrewAI version, in its own environment | yes |

Without a key you can read the saved results: [demo output](docs/demo_output.txt), [full log](trajectory.json),
[evaluation](eval_results.json), [red team](red_team_results.json), [CrewAI runs](crewai_eval_results.json).

A run in LangSmith: the supervisor hands the work to the diagnostician, which calls three tools.

![Call tree of one run in LangSmith](docs/trace-both-tree.webp)

## Coursework context

The assignment asked to combine and extend earlier homework. The laptop tools, the ReAct loop, the knowledge base,
Plan-and-Execute and the approval pause come from my previous coursework and were reworked. New here are the MCP server, the
supervisor, the guards, the evaluation with a judge, the red team, the risk analysis and the framework comparison.

I developed the project with an AI coding assistant as a coach: I wrote the logic of the nodes and checks, while the
assistant drafted the tests, the prompts and much of the wiring.
