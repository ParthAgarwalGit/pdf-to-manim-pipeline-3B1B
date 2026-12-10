"""Prompt text for the presenter's bridges, and the spoken-text cleanup they share.

``bridge_prompt`` asks for what the on-camera presenter says between scenes
(``pipeline_v2.presenter.write_bridges``); ``spoken_plain`` turns any leaked
``snake_case`` name into words before text reaches a voice. The lesson plan
and narration prompts live in ``pipeline_v2.prompt_text``.
"""

import re
from typing import Any, List, Optional


_SNAKE_CASE = re.compile(r"\b([A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+)\b")


def spoken_plain(narration: str) -> str:
    """Narration with any snake_case name (a leaked motif or object id) turned into words.

    A text-to-speech voice reads ``best_fit_line`` as "best underscore fit
    underscore line"; the writer is told never to do this, and this makes sure.
    """
    return _SNAKE_CASE.sub(lambda m: m.group(1).replace("_", " "), narration or "")


def bridge_slot_line(
    slot: int,
    kind: str,
    before: str,
    after: str,
    next_question: str = "",
    next_part: str = "",
    problem: str = "",
) -> str:
    """One slot of the bridge listing. ``next_question`` is the viewer
    question of the act that starts right after this bridge ("" if unknown);
    ``next_part`` says what an intro introduces (a new chapter, a hard step,
    its goal); ``problem`` is why the previous text for this slot was refused."""
    line = (
        f"- slot {slot} ({kind}): BEFORE: {before or '(video start)'} | "
        f"AFTER: {after or '(video end)'}"
    )
    if next_question:
        line += f" | QUESTION THE NEXT PART ANSWERS: {next_question}"
    if next_part:
        line += f" | NEXT PART: {next_part}"
    if problem:
        line += f" | YOUR LAST TEXT FOR THIS SLOT WAS REFUSED: {problem}"
    return line


def bridge_prompt(slot_lines: List[str], plan: Any, outline: Optional[List[str]] = None) -> str:
    """Presenter bridges for a planned video. Each bridge has one job and no content of its own.

    ``outline`` (an in-depth lecture with intro slots): every scene in order
    with its chapter and goal, so an intro can name what came before it.
    """
    outline_block = (
        "The lecture, part by part (for reference; never read it out):\n"
        + "\n".join(outline) + "\n\n"
        if outline else ""
    )
    return (
        "The professor appears on camera between animated scenes of an explainer video. "
        "Write what they say in each slot below, in the first person.\n\n"
        f"The video's central question: {plan.central_question}\n"
        f"The hook: {plan.hook}\n"
        f"The takeaway: {plan.takeaway}\n\n"
        + outline_block
        + "What each kind of slot is for:\n"
        "- opening: say the hook to camera, in your own words, and end on the central question "
        "without answering it. At most 35 words. No greeting, no \"today we will\", no list of topics.\n"
        "- transition: one sentence that makes the viewer want the next part: what is still "
        "unexplained, or what is at stake. At most 20 words. The next scene asks its own question "
        "(shown as QUESTION THE NEXT PART ANSWERS), so do not ask that question or reword it, and "
        "do not summarize what came before.\n"
        "- intro: the professor steps in before a new chapter or a hard step of an in-depth lecture "
        "(NEXT PART says which), so a student who is losing the thread can find it again. Two or "
        "three short sentences, at most 40 words. First the link: name, in a few plain words, the "
        "earlier result or picture this part builds on, or, when it is a new idea that does not "
        "build on earlier parts, say so and name the problem it is for. Then the goal and the "
        "payoff: what this part sets out to get, and what that will let us do or answer once we "
        "have it. Say the goal as a problem, not as a method or an announcement (\"we still can't "
        "tell whether that gap between the groups is real or luck\", not \"next we derive "
        "Hotelling's T squared\").\n"
        "- why: say in one sentence why the next step is worth the effort. At most 25 words.\n"
        "- recap: say the takeaway once, plainly, then one sentence on what it lets the viewer do "
        "or notice. At most 35 words. No list of topics covered.\n\n"
        "Rules for every slot:\n"
        "- A bridge links, raises a question or lands a conclusion. It never explains: no formula, "
        "no definition, no analogy, no step of an argument.\n"
        "- The AFTER text is spoken right after your bridge, so never say what it says.\n"
        "- Never restate a fact, number or conclusion the video has already said (in the hook or any "
        "earlier scene). Point forward to what is still open instead. An intro may name an earlier "
        "result in a few plain words to link to it, without its numbers or its working.\n"
        "- A slot marked YOUR LAST TEXT FOR THIS SLOT WAS REFUSED needs a new text that fixes "
        "what it says.\n"
        "- Sound like a person talking: contractions, short sentences, math said in words. No stock "
        "phrases (\"let's dive in\", \"here's the key\", \"building blocks\", \"now that we have\", "
        "\"before we get into the details\"), no em dashes, no exclamation marks.\n\n"
        + "\n".join(slot_lines)
        + "\n\nRespond in JSON as {\"bridges\": [{\"slot\": 0, \"text\": \"...\"}]}"
    )
