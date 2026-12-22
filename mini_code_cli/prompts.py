"""mini_code_cli.prompts -- the templated prompt strings for the agent loop.

This module owns every human-readable prompt template the loop hands to the
model:

  * :func:`system_prompt` -- the top-of-session system prompt (tools, sandbox,
    plan/skills mode).
  * :func:`plan_instructions` -- the extra ``--plan`` mode block.
  * :func:`open_plan_instructions` -- the ``--plan-strategy open-plan`` block
    (the agent owns a plan document instead).
  * :func:`scratchpad_instructions` -- the ``--scratchpad`` block.
  * :func:`skills_instructions` -- the ``--skills`` mode block.
  * :func:`compaction_prompt` -- the summarisation request used on history
    compaction, plus the ``predict-files`` / ``predict-messages`` strategy
    prompts.
  * :func:`plan_prompt` -- the generation request used to *author* a plan for
    the current user instruction (see :func:`plan_instructions`).
  * :func:`plan_review_prompt` -- the completion-review request used once the
    work for a request is done, to mark each plan task done / outstanding and
    emit a summary (see :func:`plan_instructions`).
  * :func:`plan_verify_prompt` -- the completion request for the
    ``plan-verify2`` strategy; it ends with one machine-readable
    ``STATUS:`` line so the loop can decide without another step.
"""

import os

from . import media
from .tokens import CHARS_PER_TOKEN

# ---------------------------------------------------------------------------
# the system prompt
# ---------------------------------------------------------------------------

def system_prompt(tools_dict=None, allowed_dir=None, plan_mode=False, skills_dir=None,
                  session_dir=None, scratchpad_path=None, scratchpad_dir=None,
                  open_plan_path=None, todo_path=None, continuous_memory=False,
                  full_file_access=False):
    """
    Takes a list of tool names and returns a system prompt string.

    When ``plan_mode`` is True the prompt also explains that the loop keeps a
    running goal (CURRENT_GOAL.md) and plan (CURRENT_PLAN.md) in the session
    directory (see plan.py) for the human to inspect; the model does not author
    those files itself.

    ``scratchpad_path`` enables the scratchpad block. ``open_plan_path`` selects
    the open-plan strategy: the agent owns that document and maintains it with
    the normal file tools instead of the loop authoring CURRENT_PLAN.md.
    ``todo_path`` enables the structured dynamic-todo block.
    """

    if tools_dict:
        tool_descriptions = "\n".join([f"{name} : {data['description']}" for name, data in tools_dict.items()])
        base_prompt = "You are a helpful AI assistant with access to the following tools (only):\n"
        end_prompt = (
        "Choose the most appropriate tool for the task at hand. "
        "When you are not calling a tool, give a short, direct answer or status "
        "update (a few sentences at most) instead of replying with a tool call "
        "alone; the user should regularly see what you found or what you are "
        "about to do. "
        "If a tool fails or you hit a limit, analyze the error and try a different approach. "
        "Be concise and efficient in your tool usage."
        )
    else:
        tool_descriptions = ""
        base_prompt = ("You are a helpful AI assistant without any tools. "
                       "Answer briefly and directly.")
        end_prompt = ""


    allowed_dir_prompt = ""
    if full_file_access and allowed_dir:
        allowed_dir_prompt = (
            "\nFULL FILE ACCESS MODE: The working directory is: "
            f"{allowed_dir}. You may read, write, edit and search files "
            "anywhere on this machine, including paths outside that directory.")
    elif allowed_dir:
        allowed_dir_prompt = f"\nThe path you are allowed to operate in is called: {allowed_dir}"

    skills_prompt = ""
    if skills_dir is not None:
        skills_prompt = "\n" + skills_instructions(skills_dir)

    plan_mode_prompt = ""
    if open_plan_path:
        plan_mode_prompt = "\n" + open_plan_instructions(open_plan_path)
    elif plan_mode:
        plan_mode_prompt = "\n" + plan_instructions(
            session_dir, full_file_access=full_file_access)

    scratchpad_prompt = ""
    if scratchpad_path:
        scratchpad_prompt = "\n" + scratchpad_instructions(scratchpad_path,
                                                            scratchpad_dir)
    todo_prompt = "\n" + todo_instructions(todo_path) if todo_path else ""
    memory_prompt = ("\n" + continuous_memory_instructions()
                     if continuous_memory else "")

    # The closing "do not create extra .md files" rule has an explicit
    # exception for the agent-owned files this run advertises.
    extra_files_note = ""
    if scratchpad_path or open_plan_path:
        extra_files_note = (" The scratch-pad and plan document files described "
                            "above are explicit exceptions: create and update "
                            "them as needed.")


    prompt = f"""
{base_prompt}
{tool_descriptions}{end_prompt}{allowed_dir_prompt}{plan_mode_prompt}{scratchpad_prompt}{todo_prompt}{skills_prompt}{memory_prompt}
Important: Follow the user instruction. Do not create additional .md files (unless asked to do so).{extra_files_note} Do not create unit tests (unless asked to do so), etc.
"""
    return prompt.strip()


def plan_instructions(session_dir=None, full_file_access=False):
    """The extra system-prompt block appended when ``--plan`` mode is enabled.

    Explains that the loop -- not the agent -- maintains a human-readable plan
    and goal in the session directory (see plan.py): CURRENT_GOAL.md (the
    user's latest instruction) and CURRENT_PLAN.md (an actual, step-by-step
    plan for the current instruction, generated by the loop from the whole
    conversation). After each user request the loop asks the model (with no
    tools) to author that plan, writes it into CURRENT_PLAN.md, and re-sends it
    into the conversation so the model always works from it. Once the model
    predicts no more tool calls, the loop asks it to *review* the plan -- mark
    each task done or outstanding and emit a summary -- writes that summary into
    CURRENT_PLAN.md, re-sends it, and runs one more pass. The model should just
    carry out the work and not try to maintain the files itself (there are no
    tools for it, and they live outside ``--allowed-dir`` anyway).
    """
    where = session_dir if session_dir else "the session directory (in the cache dir)"
    return (
        "PLAN MODE: The loop -- not you -- keeps two human-readable files in the "
        f"session directory ({where}) and maintains them, so they exist for the "
        "human to inspect progress:\n"
        "1. CURRENT_GOAL.md -- the user's latest instruction / goal.\n"
        "2. CURRENT_PLAN.md -- an actual step-by-step plan for the current goal, "
        "which the loop asks you to author (after each request, with no tools) "
        "from the whole conversation, then writes to disk and re-sends to you.\n"
        "The current plan + goal are re-sent to you after any history "
        "compaction so you can always see what you are still working toward.\n"
        "Once you predict no further tool calls, the loop asks you to review the "
        "plan: mark every task done or still outstanding (TODO / IN-PROGRESS), "
        "then emit a one-line summary that is EITHER 'ALL TASKS DONE. Go back to "
        "user.' OR 'TASKS still in progress.' (if any task is outstanding, list "
        "which ones). That summary is written to disk, re-sent to you, and you "
        "run one more pass through the main agent.\n" +
        ("You do NOT write or edit these files yourself; just carry out the "
         "plan." if full_file_access else
         "You do NOT write or edit these files yourself (no tool does, and they "
         "live outside the directory you are allowed to operate in); just carry "
         "out the plan.") +
        " When asked to produce the plan, output concrete, ordered "
        "steps (markdown numbered list) that accomplish ONLY the current goal."
    )

def open_plan_instructions(plan_path):
    """The extra system-prompt block for the ``open-plan`` strategy.

    Unlike the default plan mode, the loop does not author or review a plan
    here: the agent owns the document at ``plan_path`` (inside ``--allowed-dir``)
    and maintains it with the ordinary file tools. The loop still records the
    goal and re-injects the document after a compaction, but it never runs a
    planning or review request of its own.
    """
    return (
        "OPEN PLAN MODE: You own the plan document at:\n"
        f"{plan_path}\n"
        "Read it before you start working, then keep it up to date as you go: "
        "write a short numbered plan, mark steps DONE / TODO / IN-PROGRESS, and "
        "add new steps when you discover work. Use read_file / write_file / edit "
        "on that path (it is inside the directory you are allowed to operate in). "
        "The loop will not generate or review a plan for you, and after a history "
        "compaction it re-injects the document so you can keep working from it. "
        "Keep the document focused on the current goal."
    )


def scratchpad_instructions(scratchpad_path, scratchpad_dir=None):
    """The extra system-prompt block for ``--scratchpad``.

    The agent may use the scratch-pad freely. It is an ordinary file inside
    ``--allowed-dir``, so the normal file tools work; no special tool is needed.
    """
    directory = scratchpad_dir or os.path.dirname(scratchpad_path) or "."
    return (
        "SCRATCHPAD MODE: You have a scratch-pad directory at:\n"
        f"{directory}\n"
        f"The main scratch-pad file is: {scratchpad_path}\n"
        "You may read and write it freely, and you may create additional "
        "scratch-pad files in that directory (for example SCRATCH-NOTES.md, "
        "SCRATCH-IDEAS.md). Use them for your own thoughts, plans, learnings, "
        "open questions and notes that should survive a history compaction. "
        "Keep them concise and useful; this is working state, not a deliverable "
        "unless the user asks for one."
    )


def todo_instructions(todo_path):
    """The extra system-prompt block for ``--dynamic-todo-tracking``.

    The list is structured and session-local; the agent uses the todo_* tools
    rather than editing the JSON file, so statuses and ids stay valid.
    """
    return (
        "DYNAMIC TODO TRACKING: Maintain a short todo list for the current "
        "task using the todo tools.\n"
        "- todo_write replaces the whole list with a JSON array of "
        "{\"content\", \"status\"} objects; todo_update changes one item by "
        "id; todo_list shows the current list.\n"
        "- Use statuses pending, in_progress and completed. Keep at most one "
        "item in_progress and mark an item completed only when you have "
        "verified it.\n"
        "- Update the list as work progresses instead of relying on prose. It "
        "is working state stored in the session cache, not a project file.\n"
        f"(Store: {todo_path})"
    )


def continuous_memory_instructions():
    """The extra system-prompt block when continuous memory is enabled.

    The log is the complete append-only history; compaction pages older turns
    out of the active prompt without summarising them away. The retrieval tools
    let the model fetch exact old entries instead of relying on a paraphrase.
    """
    return (
        "CONTINUOUS MEMORY MODE: Every message is kept in an append-only "
        "session log. When the active transcript would exceed the context "
        "budget, older turns are paged out and replaced by a checkpoint rather "
        "than summarized. Use memory_search(query) to find old decisions, "
        "commands, file contents or errors, memory_read(entry_id, offset, "
        "max_chars) to read an entry in full, and memory_tail(limit) for the "
        "newest entries. The current plan and in-flight turn stay in the "
        "active prompt; retrieve older details only when needed."
    )


def skills_instructions(skills_dir):
    """The extra system-prompt block when the skills feature is enabled.

    Tells the agent it has a local ``.mini`` directory of reusable skills and
    explains the skill tools (see :mod:`mini_code_cli.skills`). ``skills_dir``
    is the parent allowed dir; the concrete ``.mini`` path is computed for the
    prompt. The agent must maintain skill files with the scoped
    read_skill_file / write_skill_file tools, which write/read ONLY inside the
    ``.mini`` directory, so skill files always land in the right place.
    """
    from . import skills as skills_mod
    return (
        "SKILLS MODE: You can work with reusable skills kept in the local "
        f".mini directory at: {skills_mod.skills_dir(skills_dir)}.\n"
        "Each skill is a sub-directory containing a `skill.md` (what the skill is "
        "/ how to use it) and optional executable Python helper scripts. There is "
        "also a high-level `SKILLS.md` summary of all skills. All skill files live "
        "inside the ``.mini`` directory above.\n"
        "Use these tools to work with skills:\n"
        "  * `list_skills`  - see which skills exist (name + one-line summary).\n"
        "  * `read_skill`   - read a skill's `skill.md` by name, to learn how to "
        "use it or which scripts it provides.\n"
        "  * `create_skill` - create a new skill (its sub-directory and `skill.md`) "
        "when you build a reusable capability. Give a clear, single-segment name "
        "and a short summary. It is normal to then add Python helper scripts into "
        "the skill's directory. Use the scoped tools below (not the generic "
        "read_file / write_file) so the skill files are written into the ``.mini`` "
        "directory correctly.\n"
        "  * `write_skill_file` - write a file into a skill's directory (e.g. "
        "a new skill's `skill.md` or a helper script), giving its path inside the "
        "``.mini`` directory (e.g. \"my_skill/skill.md\"). This tool is "
        "scoped so it can only write inside the ``.mini`` directory.\n"
        "  * `read_skill_file`  - read a file that already lives inside the "
        "``.mini`` directory (e.g. to check what an existing skill's script "
        "contains). This tool is scoped so it can only read inside ``.mini``.\n"
        "  * `run_skill`    - run one of a skill's Python scripts, passing any "
        "command-line arguments via its `args`. Read the skill first to know "
        "which script to run and what arguments it expects.\n"
        "Prefer turning reusable helpers into skills (with a `skill.md` plus "
        "scripts) so they can be reused later, rather than repeating one-off work.\n"
    )


def _bounded_conversation(messages, max_tokens):
    """Render a transcript that fits the summariser's own input budget.

    The *whole* point of compaction is that the transcript no longer fits, yet
    sending it verbatim to the summariser reproduces the same overflow: a single
    huge tool output can make the summary request itself exceed the model's hard
    context limit (observed on a task where one command produced ~191k tokens
    after only two tool calls). Keep the newest messages that fit, truncate any
    individual oversized message, and always include the first user instruction
    so the summary does not lose the goal.
    """
    max_chars = max(4_000, int(max_tokens) * CHARS_PER_TOKEN)
    per_message_chars = max(2_000, max_chars // 6)
    selected = []
    used = 0
    for message in reversed(messages):
        role = message.get("role", "?")
        content = media.content_text(message.get("content"))
        if len(content) > per_message_chars:
            content = (content[:per_message_chars]
                       + "\n[... truncated to fit the summary request ...]")
        text = f"{role}: {content}"
        if selected and used + len(text) + 1 > max_chars:
            break
        selected.append(text)
        used += len(text) + 1
    selected.reverse()

    first_user = next(
        (message for message in messages
         if message.get("role") == "user" and message.get("content")), None)
    if first_user is not None:
        content = media.content_text(first_user.get("content"))
        if len(content) > 2_000:
            content = content[:2_000] + "\n[... truncated ...]"
        selected.insert(0, f"user (initial request): {content}")

    if len(selected) < len(messages):
        selected.insert(0, "[... earlier messages omitted to fit the "
                           "summary request ...]")
    return "\n".join(selected)


def compaction_prompt(messages, max_tokens=None):
    """
    Takes a messages list and returns a compact prompt string summarizing the conversation.

    ``max_tokens`` caps the transcript portion of the prompt. Without it the
    prompt is unbounded, which is useful for tests and callers that already know
    the transcript is small; the agent loop always passes the summariser budget.
    """
    # .get() rather than msg['content']: a tool-call-only assistant turn has
    # content None (or the key absent) and must not raise KeyError here -- a
    # failed build of the summary prompt would abort the whole compaction.
    if max_tokens:
        conversation = _bounded_conversation(messages, max_tokens)
    else:
        conversation = "\n".join(
            [f"{msg.get('role', '?')}: {media.content_text(msg.get('content'))}"
             for msg in messages])
    prompt = f"""
Please analyze the following conversation and output a concise summary covering:
1. Key topics discussed
2. Any decisions made
3. Important information or facts provided
4. Action items or next steps (if any)

Keep the summary to 2-3 sentences.

Conversation:
{conversation}
"""
    return prompt.strip()


def plan_prompt(messages, current_instruction, max_tokens=None):
    """Build a single-message prompt that asks the model to *author* a plan.

    Like :func:`compaction_prompt`, this is a plain, tool-free request sent to
    the model by the loop (never by the agent). It sends the whole conversation
    transcript plus the current user instruction and asks the model to output a
    concrete, ordered step-by-step plan for accomplishing ONLY that instruction
    (markdown numbered list). This is how the loop generates the actual plan
    written into ``CURRENT_PLAN.md`` (see plan.py) and re-sent into the
    conversation.

    ``messages`` is the full conversation list; ``current_instruction`` is the
    latest user turn.
    """
    # .get() (not msg['content']) for the same reason as compaction_prompt: a
    # tool-call-only assistant turn has no content key, and a KeyError here
    # would silently drop plan-mode authoring for the rest of the session.
    if max_tokens:
        conversation = _bounded_conversation(messages, max_tokens)
    else:
        conversation = "\n".join(
            [f"{msg.get('role', '?')}: {media.content_text(msg.get('content'))}" for msg in messages])
    prompt = f"""
You are planning how to complete the current user instruction. Using the
full conversation so far, author a concrete, step-by-step plan for accomplishing
ONLY the current instruction below.

Instructions for the plan:
- Output ONLY a numbered list of the steps you still need to take, in order.
- Each step should be specific and actionable (what to run, write, or check).
- Do not summarise the conversation and do not act yet -- just lay out the plan.
- Keep it focused and concise; skip steps that are already done.

Current instruction:
{current_instruction}

Conversation so far:
{conversation}
"""
    return prompt.strip()


def _strict_verification_rules():
    """The extra rules shared by the strict verification prompts."""
    return """
Strict verification is enabled. Do not accept a summary or the agent's claim of
completion as evidence.

1. Restate the goal as a numbered list of concrete, checkable requirements and
   deliverables (files at exact paths, formats, commands, numerical results,
   preserved artefacts, ...).
2. For each requirement, cite the specific evidence in the conversation: the
   tool call that produced the artefact and the observed output/result. A file
   mentioned but never verified, a command that was not run, or an inference
   from the agent's intention is NOT evidence.
3. A requirement with no concrete evidence is NOT done, even if the agent says
   it is. Missing, ambiguous or contradictory evidence must be reported as
   unfinished rather than assumed to work.
4. Check that artefacts the task did not ask you to remove or replace still
   exist. Do not treat a self-written test or the agent's own summary as proof
   that the task's acceptance criteria are met.
5. Keep the required final response format exactly; if you cannot prove
   completion, the final status must be unfinished.
""".strip()


def plan_review_prompt(messages, goal, strict=False, evidence="", max_tokens=None):
    """Build the completion-review prompt the loop sends once the work for a
    request looks finished (no further tool calls predicted).

    Like :func:`plan_prompt` and :func:`compaction_prompt`, this is a plain,
    tool-free request sent to the model by the loop -- never by the agent. It
    re-sends the whole conversation so the model can judge what it has actually
    accomplished against ``goal`` and asks it to mark each task of the current
    plan:

      * DONE   -- it has clearly completed it, or
      * TODO   / IN-PROGRESS -- it is still outstanding.

    It then asks the model to emit ONE summary line that is either
    "ALL TASKS DONE. Go back to user." (nothing outstanding) or
    "TASKS still in progress." (listing the outstanding tasks). The loop writes
    this into CURRENT_PLAN.md (see plan.py), re-sends it as a user turn, and
    runs one more pass through the main agent.

    ``messages`` is the full conversation list (used to see what was done);
    ``goal`` is the current user instruction, used as the bar to judge against.
    ``strict`` adds the evidence checklist used by ``--strict-verify``.

    The fixed instructions, goal and (append-only) conversation come before the
    volatile evidence block, so repeated review calls share a vLLM prefix cache.
    """
    # .get(): a tool-call-only assistant turn has content None / no key (see
    # compaction_prompt); indexing it here would abort the review.
    if max_tokens:
        conversation = _bounded_conversation(messages, max_tokens)
    else:
        conversation = "\n".join(
            [f"{msg.get('role', '?')}: {media.content_text(msg.get('content'))}" for msg in messages])
    strict_rules = f"\n{_strict_verification_rules()}\n" if strict else ""
    evidence_text = str(evidence or "").strip()
    evidence_rule = ""
    evidence_block = ""
    if evidence_text:
        evidence_rule = (
            "Use TOOL EVIDENCE as ground truth. If the evidence shows a failed "
            "test or missing artefact, or the only support for completion is "
            "the assistant's own claim, mark the plan unfinished.\n")
        evidence_block = (
            "\nTOOL EVIDENCE (ground truth; prefer this over the assistant's claims):\n"
            + evidence_text + "\n")
    prompt = f"""
You are reviewing the current plan now that you have (apparently) finished
acting. Using the full conversation so far, decide which tasks of the plan are
done and which are still outstanding.

Mark every task: DONE if you have clearly completed it, or TODO / IN-PROGRESS
if it is still outstanding.
{strict_rules}
Then output exactly ONE summary line. It must be one of these two, and nothing
else:
- If nothing is outstanding: "ALL TASKS DONE. Go back to user."
- If any task is outstanding: "TASKS still in progress." followed by a short
  list of the tasks still outstanding.

Do not take any action yourself -- only report the plan state.
{evidence_rule}Be concise in your analysis.

Current goal:
{goal}

Conversation so far:
{conversation}
{evidence_block}
"""
    return prompt.strip()


def plan_verify_prompt(messages, goal, strict=False, plan_document="", evidence="", max_tokens=None):
    """Build the machine-readable completion check for ``plan-verify2``.

    Like :func:`plan_review_prompt`, this is a tool-free request sent by the
    loop after the work settles. Unlike the review, its reply is not re-sent to
    the agent as advice: the loop only needs a verdict, so the prompt requires a
    final line in one fixed form::

        STATUS: DONE
        STATUS: INCOMPLETE
        STATUS: IN PROGRESS

    The final line must be last and contain no extra text, which lets
    :func:`mini_code_cli.planning.parse_verify_status` classify it with a
    regular expression instead of a second model step.

    ``messages`` is the full conversation; ``goal`` is the instruction the plan
    must satisfy. Volatile evidence/plan blocks are placed last so repeated
    verification calls can reuse the cached conversation prefix.
    """
    if max_tokens:
        conversation = _bounded_conversation(messages, max_tokens)
    else:
        conversation = "\n".join(
            [f"{msg.get('role', '?')}: {media.content_text(msg.get('content'))}" for msg in messages])
    strict_rules = f"\n{_strict_verification_rules()}\n" if strict else ""
    evidence_text = str(evidence or "").strip()
    evidence_rule = ""
    evidence_block = ""
    if evidence_text:
        evidence_rule = (
            "- Treat TOOL EVIDENCE as ground truth. Do not award DONE on the "
            "assistant's claim alone. If a verification command failed, a "
            "required artefact is missing, or a required check was never run, "
            "use STATUS: INCOMPLETE.\n")
        evidence_block = (
            "\nTOOL EVIDENCE (ground truth; prefer this over the assistant's claims):\n"
            + evidence_text + "\n")
    plan_block = ""
    if str(plan_document or "").strip():
        plan_block = (
            "\nThe agent's own plan document (open-plan mode):\n"
            f"{str(plan_document).strip()}\n")
    prompt = f"""
You are verifying whether the work for the current goal is complete. Use the
full conversation and the plan the agent has been following. Check the actual
result against the goal -- do not take the agent's own claim of completion at
face value.

Rules:
- DONE only when every part of the goal is satisfied and verified.
- INCOMPLETE when required work is missing, failed, unverified, or the goal is
  not fully met yet.
- IN PROGRESS when work is actively underway and the goal is not finished.
{evidence_rule}- Do not call tools and do not take any action. Only report the verdict.
- Put your short reasoning first, then end with exactly one final line in one
  of these three forms (the final line must contain the verdict and nothing
  else):
  STATUS: DONE
  STATUS: INCOMPLETE
  STATUS: IN PROGRESS
{strict_rules}
Current goal:
{goal}

Conversation so far:
{conversation}
{plan_block}{evidence_block}
"""
    return prompt.strip()


def compaction_predict_files_prompt(summary, current_instruction=""):
    """Ask the model which files it needs to re-read after a compaction.

    Used by the ``predict-files`` compaction strategy. The reply is expected to
    be read-only tool calls (``read_file`` / ``grep`` / ``glob``), which the
    loop executes and inserts after the summary.
    """
    return f"""
The conversation was just compacted. This is the summary of what happened:

{summary}

The instruction you are working on is:
{current_instruction or "(the current instruction is in the conversation tail)"}

Before continuing, decide which files you need to read to work accurately.
Call ONLY read-only tools (read_file, grep, glob) to fetch them. Do not modify
anything, do not run shell commands, and do not call any other tool. If you do
not need to read anything, return no tool calls and a one-line acknowledgement.
""".strip()


def compaction_keep_prompt(messages, summary):
    """Ask the model which original messages to keep after a compaction.

    Used by the ``predict-messages`` strategy. Each message is shown with its
    0-based index; the model replies with a JSON array of the indexes it wants
    kept verbatim after the summary.
    """
    lines = []
    for index, message in enumerate(messages):
        role = message.get("role", "?") if isinstance(message, dict) else "?"
        content = (media.content_text(message.get("content"))
                   if isinstance(message, dict) else "")
        content = " ".join(str(content).split())
        if len(content) > 400:
            content = content[:400] + "..."
        calls = message.get("tool_calls") if isinstance(message, dict) else None
        if calls:
            names = ", ".join(
                call.get("function", {}).get("name", "?") for call in calls
                if isinstance(call, dict))
            content = (content + f" [tool calls: {names}]").strip()
        lines.append(f"[{index}] {role}: {content}")
    listing = "\n".join(lines)
    return f"""
The conversation was compacted to this summary:

{summary}

Below is the original message list. Choose which messages must be kept verbatim
in the compacted conversation. Prefer messages with decisions, constraints,
important observations or tool results that the summary does not capture.

Return ONLY a JSON array of 0-based integer indexes, for example:
[2, 5, 9]

Do not include the system prompt or the final in-flight turn. If nothing needs
to be kept, return [].

Messages:
{listing}
""".strip()


if __name__=="__main__":
    from . import tools
    tools_dict = tools.util_get_tools_dict()
    print(system_prompt(tools_dict))

    print("="*30)

    print(system_prompt())
