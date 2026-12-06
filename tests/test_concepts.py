"""Two lies the call records kept telling, and the suite never asked about.

A per-child yes with no child is not a finding. A child whose sex was never said is not a boy.
"""

from __future__ import annotations

import unittest

import tests  # noqa: F401 — isolated storage before intake

from intake import reports
from intake.engine import new_state, reduce_turn, which_item_prompt
from intake.models import AnswerStatus, CallState, CursorStep, ProfilePatch, RosterInput, RosterItem, SubStep, TurnCommand, TurnOutcome
from intake.pack import load_pack

PACK = load_pack("shishu-hi")
QID = "birth_term"
AMAN = RosterInput(age_years=6.0, tag="male", name="अमन")
MEERA = RosterInput(age_years=2.0, tag="female", name="मीरा")
YES = "हाँ, समय से बहुत पहले हुआ था"


def _two_children() -> CallState:
    st = reduce_turn(PACK, new_state(PACK), TurnCommand(profile_patch=ProfilePatch(slots={"caller_name": "कविता"})))
    st = reduce_turn(PACK, st, TurnCommand(outcome=TurnOutcome.ANSWERED, value="married"))
    st = reduce_turn(PACK, st, TurnCommand(profile_patch=ProfilePatch(roster=(AMAN, MEERA), roster_complete=True)))
    if st.cursor.qid == "birth_mode_detail":
        st = reduce_turn(PACK, st, TurnCommand(outcome=TurnOutcome.ANSWERED, value="normal"))
    st = reduce_turn(PACK, st, TurnCommand(outcome=TurnOutcome.ANSWERED))
    st = st.model_copy(deep=True)
    st.cursor = CursorStep(qid=QID)
    return reduce_turn(PACK, st, TurnCommand(outcome=TurnOutcome.CONCERN, utterance=YES))


def _yes_block(state: CallState) -> str:
    return reports.project_summary(PACK, state).report_markdown.split('### Reported "Yes"', 1)[-1].split("\n###", 1)[0]


class ConceptualRecordTests(unittest.TestCase):
    def test_a_per_child_yes_with_no_child_is_not_a_finding_and_opens_no_followup(self):
        # She said the thing happened, then never said which child. Filing that as Reported Yes
        # names nobody, and the followup ("how long") would be about nobody too.
        stem = PACK.by_id[QID].stem
        gave_up = _two_children()
        self.assertEqual(gave_up.cursor.substep, SubStep.WHICH_ITEM)
        gave_up = reduce_turn(PACK, gave_up, TurnCommand(outcome=TurnOutcome.NOT_ABOUT_ACTIVE, utterance="क्या?"))
        gave_up = reduce_turn(PACK, gave_up, TurnCommand(outcome=TurnOutcome.NOT_ABOUT_ACTIVE, utterance="फिर से पूछो"))
        doesnt_know = _two_children()
        doesnt_know = reduce_turn(PACK, doesnt_know, TurnCommand(outcome=TurnOutcome.UNKNOWN, utterance="पता नहीं कौन"))

        self.assertNotEqual(gave_up.cursor.substep, SubStep.FOLLOWUP, "a followup needs a child")
        self.assertNotEqual(gave_up.cursor.qid, QID, "the question is given up, not parked on its followup")
        self.assertIs(gave_up.answers[QID].state, AnswerStatus.UNANSWERED)
        self.assertNotIn(stem, _yes_block(gave_up), "an unscoped yes is not a reported finding")

        self.assertNotEqual(doesnt_know.cursor.substep, SubStep.FOLLOWUP, "not knowing which child is the answer")
        self.assertIs(doesnt_know.answers[QID].state, AnswerStatus.UNKNOWN)
        self.assertNotIn(stem, _yes_block(doesnt_know), "don't know which child is not a yes")
        self.assertIn("पता नहीं", doesnt_know.answers[QID].verbatim_text)

    def test_a_named_child_whose_sex_was_never_said_is_not_addressed_as_a_boy(self):
        state = CallState(roster=[
            RosterItem(id="item_1", age_years=5, age_label="5 साल", tag="", name="रीना"),
            RosterItem(id="item_2", age_years=2, age_label="2 साल", tag="female", name="मीरा"),
        ])
        prompt = which_item_prompt(PACK, state)
        self.assertNotIn("वाले", prompt, prompt)
        self.assertNotIn("बेटे", prompt, prompt)
        self.assertIn("वाली मीरा", prompt, prompt)
