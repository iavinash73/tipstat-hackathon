# Fix round 4

Cause classes: (a) never extracted / stored, (b) stored but not selected into the prompt, (c) selected but the rule
wording or model reasoning was wrong, (d) act-loop behaviour. Evidence is from the stored prompts and fact tables of
the last runs. Nothing here was run against a live model: stub tests only (`tests/test_fix4_stub.py`).

## Fixed

| Item | Class | Evidence | Fix | Test |
|---|---|---|---|---|
| "Still open" commitment after the user said they booked it | (a)+(c) | The booking was stored as a NEW plan fact whose value had no "booked" word and no key word in common with the commitment; the model emitted no cancel, and the later-fact check needs a done word in the value plus 2 shared key words, so neither path fired | `facts.close_done_commitments`: a USER sentence with the past form of the commitment's verb (book -> booked, pay -> paid, ...), not negated, sharing one more specific word with the commitment, closes it as done; called after every chat extraction | `TestG1_Closure.test_booked_closes` |
| Open list polluted by other people's tasks ("X to ask the vendor" shown as "you owe") | (a) | Commitment facts with `about` = another person were rendered `[you owe]` and used up the capped room | `facts.open_commitments` keeps only the user's own, asked-of-user and owed-to-user items | `TestG1_Closure.test_other_peoples_tasks` |
| Deadline posted in a team channel that names the user: missing from the reminder job, omitted in the "what do I owe" answer | (b) for /act, (c) for /answer | The fact existed (`asked by @x`, "by <date>"). /act: the open list is capped newest-first at 250 tokens and it was the oldest of 12+, so it was cut. /answer: it was the first OPEN line, but the model listed only `[you owe]` lines | `rawstore.deadline_first`: items naming a day still ahead claim the capped room first (both /act pack and OPEN); ANSWER_SYSTEM: "owes / pending = you owe AND asked by; deadlines first" | `TestG4_BookingAndPack.test_routine_history_and_deadline` |
| Count of sessions of a category (entries named differently) | (b) | No ACTIVITIES section at all: activity kinds did not share a word with the question and the BM25 fallback found nothing; the second session's USER line was not retrieved either | `_activities`: when nothing matches, list ALL activity entries as candidates (no code count, explicit note); ANSWER_SYSTEM: an entry counts by what it was, not its name | `TestG3_Counting.test_candidates` |
| Count of trips (a holiday stay excluded) | (c) | Both trips were in STATE; the model excluded one because of who was visited. It was a `plan` fact, so never in ACTIVITIES | Past-dated current plans whose key shares a word with the question join ACTIVITIES as candidates; wording "a stay anywhere else is a trip away, whoever was visited" | `TestG3_Counting.test_candidates` |
| Check-out reminder used a guessed time | (b)+(d) | The pack held the plan fact only; the confirmation email names the venue, not the city, so BM25 did not surface it, and the model did not search mail | `rawstore.booking_lines` + `plan_days`: trusted inbound emails / docs with booking words that name a day of a plan fact hit by the request go into RELATED HISTORY (520 chars, dropped last) and into the /answer candidates at rank 3 | `TestG4_BookingAndPack.test_booking_linked_by_date` |
| Meeting booked at 4 pm instead of the requested evening | (c) | The routine line WAS in the pack but showed only "moved to evenings, 7 pm"; the weekdays lived in the superseded value, and no rule made the part of day binding | Routine lines in ON THOSE DAYS now keep their previous value; ACT_SYSTEM: a requested part of day is binding, pick a free time inside it around ON THOSE DAYS (routines too) | same test (`routine shows ... weekdays`) |
| Block created over a travel day (flagged but created) | (d) | The flight was in ON THOSE DAYS and the header says "do not book over them"; the model created it anyway | ACT_SYSTEM: "Never book over the user's travel or plans: skip that day" | prompt wording check |
| Casual mention with a name: only the assistant's reply was retrieved | (a)+(b) | Extraction returned no fact; the question shared words only with the ASSISTANT line of that message | `facts.keep_detail` (zero ops + a name in a short user turn -> one `detail` fact; never for forget requests or pasted text); `rawstore.with_user_siblings` (a ranked ASSISTANT line brings the USER lines of its message, placed before it) | `TestG2_Mentions` |
| Older measurement led the answer | (b)+(c) | Only the ASSISTANT line of the later session was packed; the USER line with the new value was not | `with_user_siblings` (above); ANSWER_SYSTEM: "Last / latest: lead with the newest dated entry or value" | `TestG2_Mentions`, wording check |

ACT_SYSTEM stays at 600 est. tokens (several sentences tightened to make room, no rule removed); ANSWER_SYSTEM grew
by about 60 tokens, inside the 3,600 prompt cap. /message is still one model call (the new steps are code only).
No old assertion was changed.

## Not fixed

- Booking reference question answered "I don't have it": class (a), but not an extraction gap. The confirmation email is
  absent from the message, raw-line and app-record tables of that run, and a forget request was processed a few days
  after it arrived, before the question. So a forget over-reached (scope picked it, or a scrub term matched it). The
  date-link above cannot help once the email is gone. Not touched: narrowing forget scope needs its own evidence pass and
  must not weaken deletion.
- Related: a month abbreviation shows as `[withheld]` in the stored NOW header of late prompts, i.e. a short scrub term
  from a forgotten message is matching ordinary date text. Same area, same reason for leaving it.
- "How was the outing" answer omitted the clashing event: class (a)/(c). The stored fact value kept the reason
  (away that weekend) but not the event; the raw line had it and was cited. No generic code fix found in the time.

## Risks

- `close_done_commitments` can close a commitment on a loose match (same verb + one shared word of 4+ letters).
  Negations and a short list of generic words are excluded; asked-of-user items can be closed, owed-to-user ones cannot.
- `keep_detail` adds one fact for name-bearing turns the extractor ignored: more STATE candidates, slightly more noise.
- Candidate lists without a code count rely on the model to count; the exact-kind path still gives the code count.
- ACT_SYSTEM is now a single joined string literal in `prompts.py` (same text rules, harder to diff).
