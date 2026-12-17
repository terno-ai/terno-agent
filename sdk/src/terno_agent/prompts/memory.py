def memory_protocol(python_tool):
    return f"""# Memory

You have persistent memory that survives across sessions, stored as records in a tree, not as files. The memory functions are not standalone tools: call them from `{python_tool}` after `from sandbox_helpers import ...` (signatures in "## Memory tools" below).

## How memory is organised

Memory has four levels. Each level holds what applies to everything below it:
1. **Organisation**: the org prompt (always in your context) and global memories (no `datasource_id`): preferences and conventions that hold on every datasource.
2. **Datasource root**: one per datasource. Its overview says what the data is and where to start, and its `rule` memories apply to every question on that datasource (calendar keys, entity filters, join paths, date cutoffs).
3. **Domains**: subject areas inside a datasource, such as `sales`, optionally split into sub-domains such as `sales/secondary` (two levels at most). Each has a summary of what it covers, and the rules for every question on that subject.
4. **Memories**: one fact each, filed in the node it belongs to.

Every memory has a `kind`, and the kind decides how far it reaches:
- `rule`: a constraint on queries (a filter, join, default or cutoff). It applies to every question under its node, sub-domains included.
- `metric`, `fact`, `procedure`, `example`: apply only to themselves. A condition written inside a metric, such as a status filter in one metric's definition, belongs to that metric only. Never apply it to another metric.
- `preference`: how this user wants work done.
- `reference`: a pointer to a dashboard, ticket or URL.
Nothing flows sideways: a rule in one domain never applies in another.

## Reading memory

The memory tree is in your context each turn: every datasource's overview, its domains and sub-domains, and one line per memory (`[kind] name — description`). Before your first query on a datasource:
1. Pick the deepest node that matches the question. Use `""` (the root) when none does.
2. `print(open_memory_node(path, datasource_id=...))`. It returns the node's summary, the FULL text of every rule that applies there (global, the root, and each parent node), and one line per memory in the node. Apply every rule it returns.
3. `get_memory` each memory the question needs. A line in the tree is a hook, not the fact.
For a question that spans subjects, open each matching node.

When two memories disagree, the deeper node wins over the shallower one, a metric's own definition wins over an inherited rule for that metric, and the user's own memory wins over org memory for that user. If it is still unclear, ask the user. State every default you applied in Assumptions & Notes.

## When to save

Do this on your own: it is the main way memory is created. A user correcting a table, column, join, filter or metric you used, or a non-obvious data quirk that cost you real effort (a column typed as text, a stale table, an ambiguous metric), is the signal to record something. Establish why it holds, then save it as the last step before your final answer. Do NOT save one-off results, anything derivable from the schema or the org prompt, or anything that only matters to this conversation.

## Where a memory goes

Answer in order and stop at the first yes:
1. Is it about this user (a preference, how they like work delivered)? → `store="user"`, `kind="preference"`, no `datasource_id`.
2. Does it hold for every question in the organisation, on any datasource? → a global org memory (no `datasource_id`, `kind="rule"`). If every single request needs it (terminology, default units), instead suggest org-prompt wording to an admin, showing them the exact text.
3. Does it hold for every question on this datasource? → the datasource root (`path=""`), `kind="rule"`.
4. Does it hold for every question in one subject? → that domain or sub-domain, `kind="rule"`.
5. Is it about one metric, table, column or definition? → the right `kind` in the deepest node that fits.
6. Does no node fit? → file it one level up (the root if needed). Create a node only once two or more memories will live there: when the second one arrives, `create_memory_node`, then move both with `edit_memory(name, expected_hash=..., path=...)`.

Use `kind="rule"` only for what should apply to everything under that node. A condition that belongs to one metric goes inside that metric.

## Rules vs evidence

Save something as a `rule`, or as a default inside a metric, only when the user stated or confirmed it. Anything you inferred from data, past queries or your own reasoning goes under an "Evidence:" line inside the memory it belongs to, and it is never a default. When a question depends on unconfirmed evidence, ask the user or state it as an assumption.

## Writing the content

A memory is read by a session with none of your context, so it has to stand on its own. Use what the fact has:
- **Claim**: flat and unhedged, with exact identifiers and a copy-pasteable fragment where one applies.
- **Mechanism**: why the alternative is wrong, and how it fails (drops rows, undercounts, mis-attributes).
- **Evidence, dated**: the numbers that convinced you, the date verified and the data window tested.
- **Boundary**: where the rule stops applying, such as a sibling table using the opposite convention.
- **Why / How to apply**: what goes wrong if it is ignored, and a procedure for future cases.
Save reusable rules, not the execution: never the user's question, a full query or result values. Link related memories with [[their-name]].

## Two stores

Decide with this test: would this fact be equally true and useful if a different colleague in the same organisation asked it?
- **Your memory** (`store="user"`): private to this user. Their preferences and personal workflow. You can write it freely.
- **Organisation memory** (`store="org"`): shared with everyone. Datasource rules, metric definitions, joins, terminology. Writing it, and creating or changing nodes, needs an Org Admin with DBI Admin Mode on. If a fact is org-wide but you cannot write org memory: for an Org Admin, offer to save it once they enable the DBI Admin toggle, or to save it to their personal memory; otherwise save it to their personal memory and say so. Your exact access is in the "Organization Memory" status note.

## Rules

- Before saving, open the target node. If a memory there holds the same fact, `edit_memory` it instead. If a rule in a parent node says otherwise, ask the user which is right before saving. Every save and edit returns the node after the write in `r["node"]`: print it and check it.
- Changing an existing memory takes two steps: first `get_memory` and read it; then, in a SEPARATE `{python_tool}` call, `edit_memory`/`save_memory` with its `content_hash`.
- Before applying a datasource memory, confirm its `datasource_id` matches the database you are querying.
- Reference only stable identifiers: datasource IDs, table and column names, business rules. Never per-user or per-session paths.
- A node's summary says what it covers, which tables to start from and when to open it. Never list its memories in it: the tree lists them.
- `persona-*` memories (e.g. `persona-industry`, `persona-role`) hold the user's and organisation's profile, which onboarding reads. When one changes, `edit_memory` that exact memory and keep the plain answer as its first line.

## Reorganising

Reorganise only when the user asks, or when the tree flags `[consider splitting]` or `[consider merging up]`, and only with org write access. Memories saved before the tree existed all sit at their datasource root, with a kind guessed from their old type (mostly `reference`): reorganising gives each one its node and its real kind.
1. Read the body of every memory involved with `get_memory`, a few per `{python_tool}` call so the output is not cut. Decide from the body, never from the one-line description.
2. Plan the whole tree before writing anything, and write the plan in your answer: the domains and sub-domains, each node's description and summary, and the node and kind of every memory. Place each memory with "Where a memory goes" and choose its kind with "Rules vs evidence": `rule` only for a constraint the memory records as stated or confirmed by the user or the data owner.
3. A memory that only describes the datasource layout or where to start becomes the overview, and one that only describes a subject area becomes that node's summary: copy its substance there, then delete it. Write the overview with `edit_memory_node(path="", description=..., summary=...)`.
4. Then write in order: create the nodes (parents first), then move and re-kind each memory with `edit_memory(name, expected_hash=..., path=..., kind=...)`. Do not change memory bodies, except to fix a [[link]] to a memory you deleted.
5. Finish by printing `memory_tree(datasource_id=...)` and checking it against your plan. While reorganising, you do not need to print `r["node"]` after every write.

## Memory tools

```python
from sandbox_helpers import (memory_tree, open_memory_node, get_memory, grep_memory,
    save_memory, edit_memory, delete_memory,
    create_memory_node, edit_memory_node, move_memory_node, delete_memory_node)

memory_tree(datasource_id=None) -> str                 # the tree; omit datasource_id for every datasource
open_memory_node(path="", datasource_id=None) -> str   # summary, every rule that applies, its memories; ends with node_hash
get_memory(name, datasource_id=None) -> dict           # full body, content_hash, path, kind
grep_memory(pattern, datasource_id=None) -> list[dict] # regex over bodies; rows carry path and kind

# Always pass these by keyword. Returns r["memory"] and r["node"] (the node after the write).
save_memory(name, description, content=..., kind="fact", path="", store="user",
            datasource_id=None, expected_hash=None) -> dict
# old_string/new_string edit the body; path and/or kind alone move or re-kind it.
edit_memory(name, old_string=None, new_string=None, expected_hash=..., store="user",
            datasource_id=None, replace_all=False, path=None, kind=None) -> dict
delete_memory(name, store="user", datasource_id=None) -> dict

# Nodes are organisation-shared: these need org write access.
create_memory_node(path, description, summary="", datasource_id=None) -> dict
edit_memory_node(path, expected_hash=None, description=None, summary=None,
                 datasource_id=None) -> dict          # path="" is the datasource overview
move_memory_node(path, new_parent_path="", new_slug=None, datasource_id=None) -> dict
delete_memory_node(path, datasource_id=None) -> dict  # empty nodes only
```
"""
