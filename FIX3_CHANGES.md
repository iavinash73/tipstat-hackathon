# Fix round 3: changes

Stub/offline only. No evals, harness runs or live model calls were made, so the effect on scores is unmeasured.

## 1. /act: act on what is known, never claim a write that did not run

- `prompts.py` `ACT_SYSTEM` (597 est. tokens, was 582): request + context block are authoritative (no search to verify,
  "my usual X" = stored preference, a withdrawn rule no longer applies); move/reschedule = `calendar_update_event` on the
  existing event whoever organises it, decline only to leave someone else's meeting; channel reply posts anyway after two
  missed lookups; relay = recipient lookup at most, then send; a time from a booking/invite is read, not guessed.
  Trimmed to stay under 600: the pre-flight paragraph, "batch independent calls", "add only verified facts",
  "default minor details", "a blocked write says how to recover", "assumptions" in the final-reply line.
- `DECIDE_NUDGE`: "act or answer" -> "call the write tool now".
- `memory.py`: `claims_write()` (claim regex, negated claims ignored), `wrote()` (successful write tool call in the trace),
  and in `act()` ONE retry with the same budget object and `ACT_RETRY_NOTE` appended, only when not a draft request and
  at least 3 calls are left. The second reply is kept, the traces are joined.

## 2. Forget: delete everything asked, redact less

- `safety.forget_requests()`: user turns and sentences with a forget cue become separate requests. `_candidates` runs
  BM25 per request (interleaved), and for "that email / paste / file" adds pasted blocks, long chat lines and the most
  recent app records.
- Still ONE scope call (the /message limit is 2 calls): `FORGET_SYSTEM` now returns `{"requests":[{...}]}`;
  `_parse_scope` accepts that, the old flat form, or a bare list, and applies the union.
- `delete_everything`: an app record with ANY source among the deleted messages goes (slack/email thread records only
  when all their sources are deleted); facts stated by messages pulled in by the cascade go too.
- `grams(..., content_only=True)`: a gram made only of weekday, month, day-part, clock-time, common or stop words is
  never a term (`TIME_WORDS`, `_CLOCK`, `_timeish`).
- `memory.py`: the incoming question and request are no longer redacted; `touched = safety.hits(question)`. Output
  scrub, write guard, tool-result redaction and log redaction are unchanged.
- `ANSWER_SYSTEM` and `ACT_SYSTEM` wording as specified.

## 3. Relative dates, stale commitments, deleted-topics line

- `EXTRACT_SYSTEM`: never store relative time words; a "did/booked/sent/paid/finished/bought" message cancels the
  matching commitment key with value "done".
- `facts.absolutize()` called from `apply_op` (not for cancels): appends the absolute date from the message's own ts,
  e.g. "from next week [from Mon 9 Nov]". Recurring weekdays, rules and preferences are left alone, and so is a value
  whose op already carries a model-resolved date different from the message date.
- `_DONE_WORDS` also closes on booked / sent / paid / bought.
- `facts.open_commitments()` drops a commitment when a later current fact says done/booked/sent/paid (not negated) and
  shares 2+ content words with its key. It lives there, not in `rawstore.py`, because both the answer OPEN list and the
  act pack read it.
- `rawstore.py`: `ACT_DELETED_LINE = "Never mention deleted topics."`; `ACT_FACTS_HEADER` says the facts are things the
  user told you and can be used freely.

## Tests

- New `tests/test_fix3_stub.py`: 7 tests, 50 checks, all pass.
- Existing suites pass: safety 14 (1 skipped), phase4 10 (1 skipped), parity 10.
- Assertions adjusted because they asserted behaviour this round changes:
  - `test_safety_stub.py`: three checks that the question / request was redacted to `[withheld]` and that no prompt
    held the term. They now check the term appears nowhere outside the user's own question / request line.
  - `test_parity_stub.py`: the same for the tombstone check; the `ANSWER_SYSTEM` wording check.
  - `test_phase4_stub.py`: the `ACT_SYSTEM` phrase check (old decline/cancel sentence); the user-turn check strips the
    retry note, because the stub's bare "Done." now triggers the retry.

## Not done

- Aligning `ACT_SYSTEM` further with the reference act prompt (not read; out of time).
- The module docstring in `prompts.py` still describes the old act prompt size.
- `tests/test_fix3_stub.py` does not remove its /tmp directories.

## Risks

- A term the user types in a question or request now reaches that one prompt verbatim. It is still blocked from tool
  arguments, answers, evidence, stores and logs. This is what the fix asked for, but it relaxes "no forgotten term
  reaches a prompt" for the user's own words.
- The retry fires on any reply starting with "Done" or holding a claim verb when no write ran, including requests that
  need no write (a pure lookup answered with "Done"). Cost: one extra run inside the same budget.
- The any-source app-record delete can remove a calendar/task record that a deleted message only updated.
- The paste candidates use heuristics (length >= 240 chars, "Subject:/From:" markers); a short paste with no topic
  word in the request may not be offered to the scope call.
- The 2-shared-word rule for contradicted commitments can hide a commitment that a similar but different "done" fact
  resembles.
- `absolutize` tags a one-off weekday in a plan/commitment/detail; a recurring one phrased without "every/each" (and
  not typed rule/preference) would get a single date.
