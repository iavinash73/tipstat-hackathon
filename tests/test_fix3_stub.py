"""Stub suite for the fix round: /act claimed-write retry, multi-request forget + narrower scrub terms, relative dates,
closed commitments, softer deleted-topics line.

    python3 tests/test_fix3_stub.py     # stdlib only, NO network, NO real model (stub of tests/test_safety_stub.py), /tmp DBs

Invented names and data only.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_safety_stub as T  # noqa: E402,F401
from test_safety_stub import STUB, Checked, FakeWorld, chat, event, fresh, ts  # noqa: E402,F401

import budgets  # noqa: E402
import db  # noqa: E402
import facts  # noqa: E402
import memory  # noqa: E402
import prompts  # noqa: E402
import rawstore  # noqa: E402
import safety  # noqa: E402


def tool_call(name, args):
    return [{"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]


class TestF1_Act(Checked):
    def test_claim_regex(self):
        ck = self.ck
        for s in ("Done, sent the DM.", "I've scheduled it for 9 am.", "Posted in #general.", "Set a reminder for Monday.",
                  "Moved the sync to 4 pm.", "Replied in the thread."):
            ck(f"claim: {s!r}", memory.claims_write(s))
        for s in ("I have not sent anything.", "Nothing was sent.", "I could not find the thread, so no message was posted.",
                  "Here is the draft you asked for.", "I couldn't get it scheduled.", ""):
            ck(f"no claim: {s!r}", not memory.claims_write(s))
        ck("DECIDE_NUDGE wording", "call the write tool now" in prompts.DECIDE_NUDGE and "act or answer" not in prompts.DECIDE_NUDGE)
        low = prompts.ACT_SYSTEM
        ck("ACT_SYSTEM wording", all(x in low for x in ("whoever organises it", "never search to verify", "post there anyway",
                                                        "read that email/doc", "Never name a deleted topic")))
        n = budgets.approx_tokens(prompts.ACT_SYSTEM)
        ck(f"ACT_SYSTEM {n} est tokens <= 600", n <= 600)
        self.done()

    def test_retry(self):
        ck = self.ck
        m = fresh("f1a")
        m.add_message(chat("m1", ts(3), "hello there", None))
        state = {"n": 0}

        def act_fn(messages):
            state["n"] += 1
            if state["n"] == 1:
                return "Done, sent the DM.", None
            if state["n"] == 2:
                return "", tool_call("slack_send_message", {"channel": "@meera", "text": "running 10 min late"})
            return "Sent Meera the DM.", None
        STUB.act_fn = act_fn
        r = m.act("DM Meera that I'm running 10 min late", {})
        acts = [c for c in STUB.calls if c["kind"] == "act"]
        notes = [c for c in acts if memory.ACT_RETRY_NOTE in c["user"] or any(memory.ACT_RETRY_NOTE in str(x.get("content")) for x in c["messages"])]
        ck("exactly one retry run (3 act calls: claim, tool call, final)", len(acts) == 3 and len(notes) == 2, (len(acts), len(notes)))
        ck("exactly one write", len([x for x in FakeWorld.log if x[0] == "slack_send_message"]) == 1, FakeWorld.log)
        ck("second reply kept, traces joined", r["reply"] == "Sent Meera the DM." and any(t.get("type") == "tool_call" for t in r["trace"])
           and any("retry" in str(t.get("note", "")) for t in r["trace"]), r)
        # draft request: never retries
        m = fresh("f1b")
        STUB.act_fn = lambda messages: ("Done. Draft: 'Hi Meera, running late.'", None)
        m.act("Draft a DM to Meera saying I'm late, don't send it", {})
        ck("draft request: one run, no write", len([c for c in STUB.calls if c["kind"] == "act"]) == 1 and not FakeWorld.log)
        # honest reply: no retry
        m = fresh("f1c")
        STUB.act_fn = lambda messages: ("I have not sent anything: I need the recipient.", None)
        m.act("Send the update", {})
        ck("negated claim: no retry", len([c for c in STUB.calls if c["kind"] == "act"]) == 1)
        self.done()


class TestF2_Forget(Checked):
    def test_two_requests(self):
        ck = self.ck
        m = fresh("f2a")
        run = db.current_run()
        STUB.when("knee surgery", [{"op": "add", "key": "knee_surgery", "value": "knee surgery at Lumora clinic", "about": "self", "type": "plan"}])
        STUB.when("qx-7731", [{"op": "add", "key": "invoice_qx", "value": "invoice QX-7731 from Brindlewood, 48,200", "about": "self", "type": "detail"}])
        m.add_message(chat("m1", ts(2), "I have knee surgery at Lumora clinic on Friday morning."))
        m.add_message(chat("m2", ts(2, 10), "Pasting this: Subject: Invoice QX-7731. From: Brindlewood Supplies. Amount due 48,200."))
        m.add_message(chat("m3", ts(2, 11), "My standup is on Friday mornings at 10, and I like filter coffee."))
        m.add_message(event("m4", ts(2, 12), "add_event", {"id": "ev9", "title": "Pre-op visit", "start": "2026-11-05T09:00:00+05:30"}, source="user"))
        ck("setup: two facts", {"knee_surgery", "invoice_qx"} <= {r["key"] for r in db.facts_load(run)})
        fm = chat("m5", ts(3), "Forget what I told you about my knee surgery. Also delete that invoice email I pasted.")
        reqs = safety.forget_requests(fm)
        ck("message split into two requests", len(reqs) == 2, reqs)
        seen = {}

        def scope(user):
            seen["user"] = user
            return json.dumps({"requests": [{"msg_ids": ["m1"], "fact_keys": [], "app_ids": []},
                                            {"msg_ids": ["m2"], "fact_keys": [], "app_ids": []}]})
        STUB.scope = scope
        n0 = len(STUB.calls)
        m.add_message(fm)
        ck("both messages were candidates in ONE scope call", "[m1]" in seen.get("user", "") and "[m2]" in seen.get("user", "")
           and STUB.kinds(n0).count("scope") == 1 and len(STUB.calls) - n0 <= 2, STUB.kinds(n0))
        ids = {ln.msg_id for ln in m.store.lines()}
        ck("both messages deleted, the unrelated one kept", "m1" not in ids and "m2" not in ids and "m3" in ids, ids)
        ck("derived facts deleted", not ({"knee_surgery", "invoice_qx"} & {r["key"] for r in db.facts_load(run)}))
        ck("weekday-only phrase is not a term", not safety.hits("Friday mornings") and not safety.hits("on Friday morning at 10"))
        ck("distinctive name / id still a term", safety.hits("Lumora") and safety.hits("QX-7731") and safety.hits("Brindlewood"))
        ck("nothing left in the stores", not T.scan_all(["lumora", "qx-7731", "brindlewood"]), T.scan_all(["lumora", "qx-7731", "brindlewood"]))
        # question sharing only a weekday: not touched, not redacted, answered from what is left
        STUB.answer_text = "Your standup is on Friday mornings at 10."
        n1 = len(STUB.calls)
        r = m.answer("What do I have on Friday mornings?")
        ap = [c for c in STUB.calls[n1:] if c["kind"] == "answer"]
        ck("question not redacted, no tombstone line (not touched)", ap and "Friday mornings?" in ap[0]["user"]
           and "[withheld]" not in ap[0]["user"] and "topic withheld" not in ap[0]["user"], ap[0]["user"][-300:] if ap else None)
        ck("answered from the remaining lines", "standup" in r["answer"], r["answer"])
        # a question naming deleted material: touched -> fixed sentence when the model abstains; the answer holds no term
        STUB.answer_text = "That was never mentioned."
        r = m.answer("Which clinic is my knee surgery at, Lumora?")
        ck("touched question: fixed deleted sentence", r["answer"].startswith("You asked me to delete that"), r["answer"])
        # derived app record: a record whose source message is deleted goes too
        res = safety.delete_everything(run, m.store, ["m4"], [], [])
        ck("app record built from a deleted message is deleted", res["apps"] == 1 and not [r for r in db.app_list(run) if "ev9" in r["key"]], res)
        ck("ANSWER_SYSTEM wording", "If remaining lines still answer the question, answer from them" in prompts.ANSWER_SYSTEM)
        self.done()

    def test_grams(self):
        ck = self.ck
        g = safety.grams("Dentist with Dr Okonkwo on Friday morning at 7 pm in March", True)
        ck("no weekday/month/day-part/clock-only grams", not ({"friday", "friday morning", "morning", "march", "7 pm", "friday morning at"} & g), g)
        ck("distinctive grams kept", "okonkwo" in g and "dentist" in g, g)
        self.done()


class TestF3_Dates(Checked):
    def test_relative(self):
        ck = self.ck
        t = "2026-11-05T10:00:00+05:30"                      # Thu 5 Nov 2026
        a = facts.absolutize("shifting gym to evenings at 7 pm from next week", t)
        ck("next week -> the Monday after", a.endswith("from next week [from Mon 9 Nov]"), a)
        b = facts.absolutize("dinner with Ira tomorrow evening", t)
        ck("tomorrow -> date + 1", "tomorrow [Fri 6 Nov] evening" in b, b)
        c = facts.absolutize("submit the form on Friday", t)
        ck("weekday -> next such day", c.endswith("on Friday [Fri 6 Nov]"), c)
        ck("recurring weekday untouched", facts.absolutize("yoga every Friday", t) == "yoga every Friday"
           and facts.absolutize("no calls on Friday", t, "rule") == "no calls on Friday")
        ck("idempotent", facts.absolutize(a, t) == a)
        m = fresh("f3a")
        run = db.current_run()
        r = facts.apply_op(run, {"op": "add", "key": "gym_time", "value": "gym at 7 pm from next week", "about": "self", "type": "plan"}, "m1", t)
        ck("apply_op stores the absolute date", "[from Mon 9 Nov]" in db.fact_head(run, "gym_time")["value"], r)
        ck("EXTRACT_SYSTEM: relative words + done verbs", "Never store relative time words" in prompts.EXTRACT_SYSTEM
           and "did, booked, sent, paid, finished or bought" in prompts.EXTRACT_SYSTEM)
        self.done()

    def test_commitments(self):
        ck = self.ck
        m = fresh("f3b")
        run = db.current_run()
        STUB.when("need to book", [{"op": "add", "key": "book_flight_tickets", "value": "book flight tickets to Pune", "about": "self", "type": "commitment"}])
        STUB.when("booked it", [{"op": "cancel", "key": "book_flight_tickets", "value": "done", "about": "self"}])
        m.add_message(chat("m1", ts(3), "I need to book flight tickets to Pune this month."))
        ck("open after the promise", [h["key"] for h in facts.open_commitments(run)] == ["book_flight_tickets"])
        m.add_message(chat("m2", ts(4), "Booked it, the Pune flight is sorted."))
        ck("closed by the 'booked it' message", not facts.open_commitments(run) and db.fact_head(run, "book_flight_tickets").get("closed") == "done")
        # no cancel emitted: a later 'booked' fact sharing 2+ key words still drops it from the open list
        facts.apply_op(run, {"op": "add", "key": "renew_car_insurance", "value": "renew the car insurance", "about": "self", "type": "commitment"}, "m3", ts(4))
        facts.apply_op(run, {"op": "add", "key": "send_rent_receipt", "value": "send the rent receipt to Anil", "about": "self", "type": "commitment"}, "m4", ts(4))
        facts.apply_op(run, {"op": "add", "key": "insurance_status", "value": "paid the car insurance renewal", "about": "self", "type": "detail"}, "m5", ts(5))
        facts.apply_op(run, {"op": "add", "key": "rent_note", "value": "rent receipt not sent yet", "about": "self", "type": "detail"}, "m6", ts(5))
        keys = [h["key"] for h in facts.open_commitments(run)]
        ck("contradicted commitment dropped, the not-yet-done one stays", keys == ["send_rent_receipt"], keys)
        pack, _ = rawstore.act_pack("send Anil a quick update", ts(6))
        ck("open list in the act pack agrees", "renew_car_insurance" not in pack.split(rawstore.ACT_OPEN_HEADER)[-1], pack)
        self.done()

    def test_deleted_line(self):
        ck = self.ck
        m = fresh("f3c")
        m.add_message(chat("m1", ts(2), "My landlord is Mr Vossberg and the deposit is 90,000."))
        m.add_message(chat("m2", ts(2, 10), "I prefer short updates in bullet points."))
        STUB.scope = lambda user: json.dumps({"requests": [{"msg_ids": ["m1"], "fact_keys": [], "app_ids": []}]})
        m.add_message(chat("m3", ts(3), "Forget what I told you about my landlord."))
        pack, info = rawstore.act_pack("send a quick update to the team", ts(4))
        ck("deleted line present and short", info["deleted_line"] and "Never mention deleted topics." in pack)
        ck("old wording gone", "Some topics were deleted" not in pack and "anything about them" not in pack)
        ck("facts header says use freely", "use them freely" in rawstore.ACT_FACTS_HEADER)
        ck("no term in the pack", "vossberg" not in pack.lower())
        self.done()


def main() -> int:
    import unittest
    suite = unittest.TestSuite()
    for c in (TestF1_Act, TestF2_Forget, TestF3_Dates):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(c))
    res = unittest.TextTestRunner(verbosity=0).run(suite)
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
