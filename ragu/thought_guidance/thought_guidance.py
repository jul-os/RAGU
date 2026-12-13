"""Execution of guidebook procedures with retrieval between reasoning steps.

The procedure format intentionally follows the small dictionary-based format
used by the original Thought-Guidance implementation.  A procedure node may
contain a ``cot_guide`` and children of type ``sequential`` or ``choices``::

    {
        "child_type": "sequential",
        "child": [
            {"cot_guide": {"words": "Check A.", "max_words": 256}},
            {
                "child_type": "choices",
                "child": [
                    {
                        "choice_words": "A is confirmed",
                        "cot_guide": {"words": "Check B."},
                    },
                    {
                        "choice_words": "A is not confirmed",
                        "cot_guide": {"words": "Formulate a conclusion."},
                    },
                ],
            },
        ],
    }

Each guided step is a separate LLM call.  Completing one call before starting
the next is the practical interruption boundary available through ordinary
chat-completion APIs: the next call receives the results produced so far.
"""

from collections.abc import Awaitable, Callable, Sequence
from typing import Any, TypedDict

from pydantic import BaseModel, Field
from typing_extensions import TypeAlias

from ragu.models.llm import LLM


class CotGuide(TypedDict, total=False):
    """One instruction from a guidebook procedure."""

    words: str
    max_words: int
    knowledge: str


class CotTree(TypedDict, total=False):
    """A procedure node in the original Thought-Guidance dictionary format."""

    cot_guide: CotGuide
    child_type: str
    child: list["CotTree"]
    choice_words: str


RetrieveContext: TypeAlias = Callable[[str], Awaitable[str]]


class ChoiceSelection(BaseModel):
    """Validated choice returned by the LLM at a branching node."""

    choice_index: int = Field(description="Zero-based index of the selected child")


async def generate_guided_step(
    llm: LLM,
    question: str,
    cot_guide: CotGuide,
    previous_results: Sequence[str],
    retrieved_context: str = "",
) -> str:
    """Generate one bounded step of a guidebook procedure.

    This function does not try to interrupt an already running LLM request.
    Instead, one request is deliberately limited to one procedure step.  The
    caller can then retrieve new evidence and start the next request.

    :param llm: RAGU LLM interface used for the step.
    :param question: Original user question.
    :param cot_guide: Current guidebook instruction.
    :param previous_results: Results returned by preceding procedure steps.
    :param retrieved_context: Evidence retrieved specifically for this step.
    :return: Model-generated result for the current step.
    """
    instruction = cot_guide.get("words")
    if not instruction:
        raise ValueError("Every cot_guide must contain a non-empty 'words' field")

    max_tokens = cot_guide.get("max_words", 512)
    if max_tokens < 0:
        raise ValueError("cot_guide['max_words'] must be non-negative")
    if max_tokens == 0:
        return instruction

    previous_text = "\n\n".join(previous_results) or "(no previous step results)"
    static_knowledge = cot_guide.get("knowledge", "")

    user_prompt = f"""Original question:
{question}

Current guidebook instruction:
{instruction}

Additional instruction knowledge:
{static_knowledge or '(none)'}

Evidence retrieved for this step:
{retrieved_context or '(none)'}

Results of previous procedure steps:
{previous_text}

Perform only the current procedure step. Return a concise result that can be
used to select the next procedure branch. Do not invent evidence."""

    conversation = [
        {
            "role": "system",
            "content": (
                "You are following a domain-specific expert procedure. "
                "Use the supplied evidence and distinguish facts from uncertainty."
            ),
        },
        {"role": "user", "content": user_prompt},
    ]

    return await llm.chat_completion(
        conversation=conversation,
        output_schema=str,
        max_completion_tokens=max_tokens,
    )


async def select_cot_words(
    llm: LLM,
    question: str,
    previous_results: Sequence[str],
    cot_choices: Sequence[str],
) -> int:
    """Select one child at a branching node.

    The model only selects among the supplied children.  It cannot create a
    new node or jump to an arbitrary part of the procedure.  The returned
    index is zero-based, or ``-1`` when the model selects no valid child.

    :param llm: RAGU LLM interface used for branch selection.
    :param question: Original user question.
    :param previous_results: Results available at the branching node.
    :param cot_choices: Human-readable descriptions of the child branches.
    :return: Selected zero-based child index, or ``-1`` on invalid selection.
    """
    if not cot_choices:
        raise ValueError("A choices node must contain at least one child")

    options = "\n".join(
        f"{index}. {choice}" for index, choice in enumerate(cot_choices)
    )
    history = "\n\n".join(previous_results) or "(no previous step results)"
    conversation = [
        {
            "role": "system",
            "content": (
                "Select the single procedure branch supported by the results. "
                "Return only a JSON object with the selected zero-based index."
            ),
        },
        {
            "role": "user",
            "content": f"""Question:
{question}

Results so far:
{history}

Available branches:
{options}""",
        },
    ]

    try:
        selection = await llm.chat_completion(
            conversation=conversation,
            output_schema=ChoiceSelection,
        )
    except Exception:
        return -1

    if 0 <= selection.choice_index < len(cot_choices):
        return selection.choice_index
    return -1


async def generate_open_guidance(
    llm: LLM,
    question: str,
    previous_results: Sequence[str],
) -> str:
    """Generate a fallback instruction when no branch can be selected.

    Open guidance is deliberately a fallback.  A static guidebook branch is
    preferred because it is reviewable by a domain expert.
    """
    history = "\n\n".join(previous_results) or "(no previous step results)"
    conversation = [
        {
            "role": "system",
            "content": (
                "Suggest one short next analytical step. Do not perform the step. "
                "Return only the instruction, without explanation."
            ),
        },
        {
            "role": "user",
            "content": f"Question:\n{question}\n\nResults so far:\n{history}",
        },
    ]
    return await llm.chat_completion(conversation=conversation, output_schema=str)


async def run_with_cot_tree(
    llm: LLM,
    question: str,
    cot_tree: CotTree,
    retrieve_context: RetrieveContext | None = None,
    *,
    max_steps: int = 20,
    allow_open_guidance: bool = False,
) -> list[str]:
    """Execute a guidebook procedure, including branch selection.

    ``retrieve_context`` is called before every guided step.  The callback is
    where an existing RAGU search engine is connected, for example by calling
    ``engine.search`` with the original question and the current instruction.
    When it is ``None``, the procedure runs without retrieval context.

    Sequential children are executed in order.  At a ``choices`` node, the
    LLM selects one of the explicitly provided children and execution follows
    only that child.  If selection fails, the runner raises by default; open
    guidance can be enabled explicitly for an experimental fallback.

    :param llm: RAGU LLM interface used by all procedure steps.
    :param question: Original user question.
    :param cot_tree: Guidebook procedure in the dictionary format above.
    :param retrieve_context: Async callback returning context for a step.
    :param max_steps: Maximum number of guided LLM calls.
    :param allow_open_guidance: Allow generated fallback instructions.
    :return: Results of all executed guided steps in execution order.
    """
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")

    previous_results: list[str] = []
    step_count = 0

    async def execute_node(node: CotTree) -> None:
        nonlocal step_count

        guide = node.get("cot_guide")
        if guide is not None:
            if step_count >= max_steps:
                raise ValueError("The guidebook procedure exceeded max_steps")

            instruction = guide.get("words", "")
            retrieval_query = f"{question}\n\nCurrent procedure instruction:\n{instruction}"
            context = (
                await retrieve_context(retrieval_query)
                if retrieve_context is not None
                else ""
            )
            result = await generate_guided_step(
                llm=llm,
                question=question,
                cot_guide=guide,
                previous_results=previous_results,
                retrieved_context=context,
            )
            previous_results.append(result)
            step_count += 1

        children = node.get("child", [])
        if not children:
            return

        child_type = node.get("child_type")
        if child_type == "sequential":
            for child in children:
                await execute_node(child)
            return

        if child_type == "choices":
            choices = [child.get("choice_words", "") for child in children]
            choice_index = await select_cot_words(
                llm=llm,
                question=question,
                previous_results=previous_results,
                cot_choices=choices,
            )
            if choice_index == -1:
                if not allow_open_guidance:
                    raise ValueError("The LLM did not select a valid guidebook branch")
                open_instruction = await generate_open_guidance(
                    llm=llm,
                    question=question,
                    previous_results=previous_results,
                )
                await execute_node({"cot_guide": {"words": open_instruction}})
                return
            await execute_node(children[choice_index])
            return

        raise ValueError(f"Unsupported cot_tree child_type: {child_type!r}")

    await execute_node(cot_tree)
    return previous_results
