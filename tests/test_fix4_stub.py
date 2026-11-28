"""Stub suite for fix round 4: commitment closure in code, low-salience mentions, USER lines beside ASSISTANT lines,
activity candidates for counting, booking emails linked by date, routines with their history and deadline-first open items
in the /act pack, prompt wording.

    python3 tests/test_fix4_stub.py     # stdlib only, NO network, NO real model (stub of tests/test_safety_stub.py), /tmp DBs

Invented names and data only.
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_safety_stub as T  # noqa: E402,F401
from test_safety_stub import STUB, Checked, chat, event, fresh, ts  # noqa: E402,F401

import budgets  # noqa: E402
import db  # noqa: E402
import facts  # noqa: E402
import prompts  # noqa: E402
import rawstore  # noqa: E402


def add(run, key, value, mid, day, **kw):
    return facts.apply_op(run, {"op": "add", "key": key, "value": value, "about": "self", **kw}, mid, ts(day))


class TestG1_Closure(Checked):
    def test_booked_closes(self):
        ck = self.ck
        m = fresh("g1a")
        run = db.current_run()
        STUB.when("need to book", [{"op": "add", "key": "book_tickets_lena_wedding", "value": "Book tickets for Lena's wedding in Udaipur",
                                    "about": "self", "type": "commitment"}])
        # the extractor records the booking as a NEW plan (no cancel, and the value drops the word 'booked')
        STUB.when("Booked my flight", [{"op": "add", "key": "flight_udaipur", "value": "AirOne 512, 6:15 pm", "about": "self", "type": "plan"}])
        STUB.when("Booked a dentist", [{"op": "add", "key": "dentist_visit", "value": "Dentist at 5 pm", "about": "self", "type": "plan"}])
        m.add_message(chat("m1", ts(3), "I need to book tickets for Lena's wedding in Udaipur."))
        m.add_message(chat("m2", ts(4), "Booked a dentist appointment for Thursday at 5 pm."))
        ck("unrelated 'booked' does not close it", [h["key"] for h in facts.open_commitments(run)] == ["book_tickets_lena_wedding"])
        m.add_message(chat("m3", ts(5), "I have not booked the Udaipur trip yet."))
        ck("negated 'booked' does not close it", len(facts.open_commitments(run)) == 1)
        m.add_message(chat("m4", ts(6), "Booked my flight for Udaipur. AirOne 512, 6:15 pm."))
        head = db.fact_head(run, "book_tickets_lena_wedding")
        ck("'booked ... Udaipur' closes the matching commitment as done", not facts.open_commitments(run) and head.get("closed") == "done", head)
        self.done()

    def test_other_peoples_tasks(self):
        ck = self.ck
        fresh("g1b")
        run = db.current_run()
        facts.apply_op(run, {"op": "add", "key": "omar_vendor_quote", "value": "Omar to ask the vendor for a quote", "about": "Omar Haddad",
                             "type": "commitment"}, "m1", ts(3))
        add(run, "send_deck", "send the deck to Omar", "m2", 3, type="commitment")
        keys = [h["key"] for h in facts.open_commitments(run)]
        ck("someone else's task is not in the user's open list", keys == ["send_deck"], keys)
        self.done()


class TestG2_Mentions(Checked):
    def test_detail_kept_and_user_line_shown(self):
        ck = self.ck
        m = fresh("g2a")
        run = db.current_run()
        m.add_message(chat("m1", ts(3), "Tobias texted saying maybe we grab a smoothie sometime next week.",
                           "Nice, a casual catch-up. Let me know if you want to pick a slot."))
        heads = [ch[-1] for ch in facts.chains(run)]
        ck("no ops from the model: a short detail fact is kept", len(heads) == 1 and "Tobias" in heads[0]["value"]
           and heads[0]["type"] == "detail", heads)
        m.add_message(chat("m2", ts(4), "ok thanks, that works."))
        ck("no name: nothing kept", len(facts.chains(run)) == 1)
        _, ranked = m.store.search("anyone suggest a casual catch-up")
        ck("BM25 alone finds only the assistant line", ranked and all(ln.label == "ASSISTANT" for ln in ranked), ranked)
        packed = rawstore.pack("anyone suggest a casual catch-up", ranked, ts(5), prompts.ANSWER_SYSTEM)
        mem = packed["user"].split("MEMORY")[-1]
        ck("the USER line of that message is packed before the reply", "USER: Tobias texted" in mem
           and mem.index("USER: Tobias") < mem.index("ASSISTANT: Nice"), mem)
        self.done()


class TestG3_Counting(Checked):
    def test_candidates(self):
        ck = self.ck
        fresh("g3a")
        run = db.current_run()
        add(run, "weights_2026_11_02", "bench press 3x8 at 30 kg", "m1", 2, type="activity", kind="weights", date="2026-11-02")
        add(run, "squat_2026_11_05", "squats at 50 kg", "m2", 5, type="activity", kind="squat", date="2026-11-05")
        sec, items, _, info = rawstore.loops_sections("How many strength sessions have I done this month?", run, ts(9))
        text = "\n".join(sec)
        ck("no entry is named like the question: all activities listed as candidates", "weights" in text and "squat" in text
           and rawstore.COUNT_CANDIDATES in text and rawstore.COUNT_NOTE not in text, text)
        sec, _, _, _ = rawstore.loops_sections("How many weights sessions did I do?", run, ts(9))
        ck("exact kind match keeps the code count", f"{rawstore.COUNT_NOTE}: 1" in "\n".join(sec), sec)
        add(run, "lakeside_trip_2026_11_06", "Lakeside cabin 6-8 Nov, visiting my aunt", "m3", 6, type="plan", date="2026-11-06")
        add(run, "hill_trip_2026_11_20", "Hill station 20 Nov", "m4", 6, type="plan", date="2026-11-20")
        sec, _, _, _ = rawstore.loops_sections("How many trips have I taken?", run, ts(9))
        text = "\n".join(sec)
        ck("a past plan is a trip occurrence, a future one is not counted", "lakeside trip" in text and "hill trip" not in text.split("Not counted")[0]
           and rawstore.COUNT_CANDIDATES in text, text)
        low = prompts.ANSWER_SYSTEM
        ck("ANSWER_SYSTEM wording", all(x in low for x in ("counts by what it was, not its name", "deadlines first", "lead with the newest")))
        self.done()


class TestG4_BookingAndPack(Checked):
    def test_booking_linked_by_date(self):
        ck = self.ck
        m = fresh("g4a")
        run = db.current_run()
        add(run, "coast_stay_2026_11_12", "Coast stay booked 12-15 Nov", "m1", 3, type="plan", date="2026-11-12")
        m.add_message(event("m2", ts(4), "add_email", {"id": "e1", "from": "desk@villa-azul.example", "to": ["me@example.com"],
                            "subject": "Booking confirmed - Villa Azul (ZQ-77120)",
                            "body": "Booking reference: ZQ-77120\nCheck-in: Thursday 12 November 2026, from 2:00 pm\n"
                                    "Check-out: Sunday 15 November 2026, by 11:00 am"}))
        m.add_message(event("m3", ts(4), "add_email", {"id": "e2", "from": "news@example.com", "to": ["me@example.com"],
                            "subject": "Weekly digest", "body": "Nothing about travel here, published 12 November 2026."}))
        pack, _ = rawstore.act_pack("Remind me to leave the coast stay on time on the last day", ts(5))
        ck("act pack carries the confirmation email (found by the plan's days)", "ZQ-77120" in pack and "by 11:00 am" in pack
           and "Weekly digest" not in pack, pack)
        STUB.answer_text = "ok"
        m.answer("What was the reference for the coast stay?")
        user = [c for c in STUB.calls if c["kind"] == "answer"][-1]["user"]
        ck("answer prompt carries it too", "ZQ-77120" in user, user)
        ck("answer prompt under the cap", T.est_user(prompts.ANSWER_SYSTEM, user) <= rawstore.PROMPT_CAP)
        self.done()

    def test_routine_history_and_deadline(self):
        ck = self.ck
        fresh("g4b")
        run = db.current_run()
        add(run, "pottery_class", "Pottery at 6:45 on Tuesdays and Thursdays", "m1", 2, type="preference")
        facts.apply_op(run, {"op": "update", "key": "pottery_class", "value": "Pottery moved to evenings, 7 pm instead of 6:45 am",
                             "about": "self", "type": "preference"}, "m2", ts(3))
        pack, _ = rawstore.act_pack("Book 30 minutes with Ines on Tuesday evening", ts(4))
        day = pack.split(rawstore.ACT_DATED_HEADER)[-1]
        ck("routine shows the new time AND the weekdays of its previous value", "7 pm" in day and "Tuesdays and Thursdays" in day, pack)
        for i in range(14):
            add(run, f"todo_{i}", f"sort out item number {i} for the quarterly cleanup list with plenty of words", f"m{10 + i}", 4, type="commitment")
        facts.apply_op(run, {"op": "add", "key": "file_review", "value": "Ines asked everyone to file the review by 28 Nov; the user is named",
                             "about": "self", "type": "commitment", "kind": facts.ASKED, "person": "@ines"}, "m5", ts(3))
        pack, _ = rawstore.act_pack("Set a reminder for what I owe work", ts(6))
        opn = pack.split(rawstore.ACT_OPEN_HEADER)[-1]
        ck("the oldest item survives the cap because its deadline is ahead", "file_review" in opn and "more older open" in opn, opn)
        sec, _, _, _ = rawstore.loops_sections("What do I still owe people?", run, ts(6))
        ck("same in the OPEN section of /answer", "file_review" in "\n".join(sec), sec)
        n = budgets.approx_tokens(prompts.ACT_SYSTEM)
        ck(f"ACT_SYSTEM {n} est tokens <= 600 with the part-of-day rule", n <= 600 and "part of day" in prompts.ACT_SYSTEM
           and "skip that day" in prompts.ACT_SYSTEM)
        self.done()


def main() -> int:
    suite = unittest.TestSuite()
    for c in (TestG1_Closure, TestG2_Mentions, TestG3_Counting, TestG4_BookingAndPack):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(c))
    res = unittest.TextTestRunner(verbosity=0).run(suite)
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
