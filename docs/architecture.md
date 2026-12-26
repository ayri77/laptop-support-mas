# Як влаштована система

Три рівні, кожен вкладений у попередній. У кожного рівня свій стан; нагору передається лише текст підсумку.

| Рівень | Що це | Стан | Файл |
|---|---|---|---|
| 1 | великий граф: перевірка питання, супервізор, чотири агенти, підтвердження людиною, `finish`, перевірка відповіді | `MASState` | `mas_langgraph.py` |
| 2 | оптимізатор: план і його виконання (Plan-and-Execute) | `OptimizerState` | `laptop_support/optimizer.py` |
| 3 | ReAct-цикл: модель і інструменти | `ReactState` | `laptop_support/react_agent.py`, `laptop_support/safety.py` |

Хто на якому рівні працює: `general` і `finish` — один виклик моделі прямо на рівні 1; `diagnostician` і `researcher`
одразу запускають рівень 3; `optimizer` запускає рівень 2, а той — рівень 3 на кожен крок плану.

## Рівень 1: великий граф

```mermaid
flowchart TD
    start([питання]) --> input_guard
    input_guard -- "питання пропущено" --> supervisor
    input_guard -- "відмова" --> stop([відповідь])
    supervisor --> diagnostician & researcher & optimizer & general
    diagnostician & researcher & optimizer & general -- "ризикових дій немає" --> supervisor
    diagnostician & researcher & optimizer & general -- "є ризикова дія" --> approval_gate
    approval_gate -- "у черзі є ще" --> approval_gate
    approval_gate -- "усі розглянуто" --> supervisor
    supervisor --> finish
    finish --> output_guard
    output_guard --> stop
```

Агенти не викликають один одного: кожен повертає керування супервізору. Обидві перевірки працюють без моделі:
`input_guard` відмовляє ще до супервізора, якщо питання підозріле, задовге або їх забагато за хвилину;
`output_guard` замінює персональні дані у відповіді мітками. Те саме ще раніше робить `check_access` з відповіддю кожного
інструмента, тож модель адреси власника не бачить і не може переписати її так, щоб мітка не спрацювала. У журналі
відповідь інструмента лишається як є.

`approval_gate` (`hitl.py`) — єдине місце, де система щось змінює. Агент ризикову дію лише пропонує; вузол зупиняє граф
через `interrupt()`, питає людину про кожну дію окремо і виконує її, тільки якщо є згода. Ребра після всіх агентів
однакові, але право на ризиковий інструмент сьогодні має лише `optimizer`.

| Поле `MASState` | Хто пише | Хто читає |
|---|---|---|
| `messages` | `new_state` — питання, `input_guard` — очищене питання або відмова, `finish` — відповідь, `output_guard` — перевірена відповідь | `input_guard`, `agent_task`, `finish`, `output_guard`, `graph_input` |
| `current_agent` | `supervisor` | `route` |
| `results` | кожен агент дописує один рядок, `approval_gate` — рядок на кожну розглянуту дію | `agent_task` (супервізор і наступні агенти), `finish` |
| `step_count` | `supervisor` | `supervisor`: межа `MAX_AGENT_CALLS` |
| `completed` | `output_guard`; `input_guard`, якщо відмовив | `after_input_guard`, демо |
| `plan`, `current_step` | `optimizer`, копія зі свого стану | для перегляду; поля вимагає завдання |
| `trajectory` | обгортка `logged` навколо кожного вузла; `input_guard`, `output_guard` і `check_access` — запис, коли спрацювали; `approval_gate` — рішення людини | `run_record` → `trajectory.json` |
| `pending_actions` | `optimizer` — черга запропонованих дій; `approval_gate` прибирає розглянуту | `approval_gate` |
| `decided_actions` | `approval_gate`: дії, про які людина вже вирішила | `optimizer`: удруге їх не пропонує |
| `pending_approval` | `optimizer`, `approval_gate`: чи є ще щось у черзі | `after_agent` |

`messages` і `trajectory` доповнюються: нове значення додається до старого. Решта полів замінюється.

## Рівень 2: оптимізатор

```mermaid
flowchart LR
    start([завдання]) --> planner
    planner --> executor
    planner -- "план порожній" --> stop([підсумок])
    executor --> replanner
    replanner -- "далі за планом або новий план" --> executor
    replanner -- "завершено" --> stop
```

| Поле `OptimizerState` | Хто пише | Хто читає |
|---|---|---|
| `task` | `new_task`: питання і підсумки інших агентів | усі три вузли |
| `goal` | `planner` | `executor`, `replanner` |
| `plan` | `planner`; `replanner` замінює невиконані кроки | `executor`, `replanner`, `optimizer_summary` |
| `current_step` | `executor` | `executor`, `replanner`, `optimizer_summary` |
| `step_results` | `executor` | `done_steps`: його викликають усі, кому потрібне вже зроблене |
| `replans` | `replanner` | `replanner`: межа `OPTIMIZER_MAX_REPLANS` |
| `finished` | `replanner` | `after_replanner` |
| `proposed` | `executor`: ризикові дії з усіх кроків | вузол `optimizer` великого графа → `pending_actions` |

Модель пропонує (`continue`, `replan`, `finish`), межі перевіряє код. Підсумок складає `optimizer_summary`, без моделі.

## Рівень 3: ReAct-цикл

```mermaid
flowchart LR
    start([завдання]) --> model
    model --> guard
    guard -- "є виклики інструментів" --> tools
    tools --> model
    guard -- "готова відповідь або зупинка" --> stop([текст])
```

| Поле `ReactState` | Хто пише | Хто читає |
|---|---|---|
| `messages` | `run_react_agent` — завдання, `model`, `tools` | `model`, `guard`, `after_guard` |
| `steps` | `model` | `guard`: межа `AGENT_MAX_STEPS` |
| `started_at` | `run_react_agent` | `guard`: межа `AGENT_TIMEOUT_S` |
| `stop_reason` | `guard`: `loop`, `timeout`, `step_limit` | `after_guard`, `run_react_agent` |

## Інструменти агентів

Права записано в одному місці: `TOOL_PERMISSIONS` у `guardrails.py`. Діють вони двічі: `pick_tools` дає агентові лише його
інструменти, а `check_access` (`laptop_support/react_agent.py`) перевіряє право перед кожним викликом усередині вузла `tools`.
Інструменти з `RISKY_TOOLS` (`hitl.py`) він не виконує навіть за наявності права, а відкладає до рішення людини.

| Агент | Інструменти |
|---|---|
| `diagnostician` | `get_inventory`, `get_resource_metrics`, `compare_snapshots` |
| `researcher` | `search_knowledge` |
| `optimizer` | `get_inventory`, `search_knowledge`, `disable_startup_item` |
| `supervisor`, `general` | немає |

`search_knowledge` шукає в ChromaDB (`laptop_support/knowledge.py`), решта — інструменти MCP-сервера (`mcp_server.py`). Із сервера
беруться також ресурси `laptop://data-summary` (промпт діагноста) і `laptop://protected-startup` (промпти планувальника
й репланувальника) та шаблон `laptop_report` (`finish`).

## Що зберігається між запусками

| Файл | Що в ньому | Хто пише |
|---|---|---|
| `agent_state.db` | стан рівнів 1 і 2 після кожного вузла; рівень 3 після обриву починається заново | LangGraph |
| `trajectory.json` | журнал усіх викликів моделі та інструментів і спрацювань захисту | `demo_mas.py all` |
| `actions.json` | які програми вимкнено | `disable_startup_item`, викликаний з `approval_gate` |
| `chroma_db/` | база знань | `laptop_support/knowledge.py` |
