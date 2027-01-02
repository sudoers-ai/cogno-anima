# Tool dispatch adapters

Moved verbatim from `CLAUDE.md` on 2026-11-08: the contract did not change. `CLAUDE.md` keeps a short summary and points here. Update this file in the same pull request as any change to `cogno_anima/tools/`, as `CLAUDE.md` used to be updated.

### Tool dispatch adapters (`cogno_anima/tools/`)

`ToolDispatcher`/`ToolPolicyDispatcher` (`tools/base.py`) is the contract; `CompositeDispatcher`
(`tools/composite.py`) is the ROUTER that unions many sources behind it. The rest of the package is
the **wrapper** side of the same contract — the generic, business-free adapters a host stacks around
the composed dispatcher. They were written in the host, one per live incident, and moved here
because a wrapper that implements this protocol belongs beside the protocol: each one is a rule
that every wrapper author was otherwise re-deriving alone, and the hand-written copies are the ones
that failed. **What did NOT move is every policy that names a tool** — which writes ask before they
commit, which are exempt, which roles see what, which ids are guarded. That is the host's catalog
and its business; the core ships the mechanism and takes the declaration as a parameter.

- **`bind_delegated(wrapper, inner, *members)`** (`tools/binding.py`) — bind DELEGATED protocol
  members onto the INSTANCE, conditionally, so `isinstance(x, ToolPolicyDispatcher)` keeps telling
  the truth about the source underneath. Three shapes fail and this is the one that does not:
  `__getattr__` alone is invisible to Python 3.12's `getattr_static` (the wrapper leaves the probe
  and gate B silently stops firing); declaring on the class LIES for a source with no policy (a
  safety wrapper arming a gate over guesses); `__slots__` is the same lie with a descriptor, and it
  reads True on 3.10 **and** 3.12 — the older, quieter trap, only ever hidden by `__getattr__`
  failing the other way first. A member the wrapper's own class defines is never overwritten, so a
  wrapper that TIGHTENS `requires_confirmation` cannot be disarmed by forwarding the inner's.
- **`CallFacts`** (`tools/call_facts.py`) — the PROTOCOL a host answers about its own tools, asked by
  tool name: which argument is the text a person will read (`delivered_text`), whether that person
  is somebody other than the requester (`third_party`), which argument names them
  (`recipient_name`), which one makes the text be composed at the send (`composed_when`), which one
  holds the date and hour of a scheduled send (`schedule_when`), and the one argument that carries
  what a message is about (`about`). The answers are argument NAMES, and `""` means "not declared".
  The core ships no implementation: one that answered "nothing is declared" would switch off, in
  silence, every rule that reads it. The same module exports `executions`, which is
  `types.executions_of` (`docs/TYPES.md`) under the name rules take it by. Import both from
  `cogno_anima.tools.call_facts`.
- **`CommitRecordingDispatcher` + `new_sink()`/`committed()`** (`tools/commit_sink.py`) — records a
  turn's commit (`types.call_committed`, the per-call rule `committed_this_turn` applies: `ok`,
  `side_effect`, and not a proposal that only asked) into a
  container the CALLER pre-placed. Two facts make the shape: a turn's metadata is copied shallowly on
  the way in, so a pre-placed object is the same object all the way down while a key stamped from
  inside never comes back **and fails silently**; and the record has to land in `execute`, not in a
  post-turn hook, because the branch it exists for is "attempt 1 wrote, a later stage raised" — the
  branch where a hook after the loop never fires at all.
- **`ConfirmArgumentRecordingDispatcher` + `call_key`/`held_calls`** (`tools/confirm_args.py`) — the
  RETURN half of the EGO's gate C. A tool that asks about THIS call names what it needs back; the
  recorder captures it keyed by `(tool, arguments)` (so a step with two proposals keeps them apart)
  and `held_calls` merges it into the replay, **only ever ADDING** — the proposal named a row and the
  commit must be that row. Read duck-typed off a `confirm_arguments` attribute that `ToolResult`
  deliberately does not declare: what a skill needs in order to commit is the skill's business, so the
  carrier belongs to the bridge (`cogno_mcp.MCPToolResult`). `held_calls`' keyword has no default on
  purpose — forgetting the return trip is otherwise invisible until production. **The last ask is the
  one on record**: when the same call asks again, what its earlier ask named is dropped first, so a
  second ask that names nothing (or more than `MAX_CONFIRM_ARGS`) leaves nothing to replay.
- **`ConfirmedCallDispatcher` + `canonical_arguments`/`confirmed_rows`/`take_confirmed`**
  (`tools/confirmed_calls.py`) — a yes runs the call it was given to, once. `mk.EGO_CONFIRMED` opens
  gate B by tool NAME for the whole turn, so the model can call the confirmed tool again, inside the
  loop of the same turn, with arguments nobody was shown. On a turn that carries
  `mk.EGO_CONFIRMED_CALLS`, a call to one of those tools reaches the source only when its arguments
  are one of the confirmed rows, and each row is spent by one call, also when that call failed.
  Anything else to that tool is a recoverable refusal. The comparison is exact, over JSON with
  sorted keys: `"15:00"` is not `"15h"`. Arguments that are not plain JSON (a `NaN`, a tuple, a key
  that is not text) match nothing, and a row whose arguments cannot be read keeps its tool held.
  **It stops no other tool**: one that no row names passes through it and is gate B's to hold, and
  with `ego_confirmed=True` gate B holds nothing, so any other write of that turn runs. Stamp the
  names, or leave the key out.
  `confirmed_calls` has no default. `leave_third_party=True` leaves out the tools `CallFacts`
  declares as delivering a text to another person, and is right only where another wrapper of the
  stack holds them to the same rule. It goes above whatever injects the caller's ids and below the
  recorders. Fresh per turn, not per attempt. Import from `cogno_anima.tools.confirmed_calls`.
- **`TerminalOnceDispatcher`** (`tools/terminal_once.py`) — a tool whose outcome settles the turn
  (passing the conversation to a person) runs at most once per turn, compared by NAME. The loop's
  duplicate guard and the idempotency window both compare the arguments, so a second call with other
  words is a new call to them. The repeat gets the first outcome behind `[ALREADY TRIED]`, as a
  recoverable refusal. **An attempt counts when it starts**: a first call that raised, returned
  `None` or is still running may have taken effect, so its repeat is refused and told that the
  outcome is unknown; `repeat_when_unknown=True` runs it again. **It stops only the repeat of the SAME
  tool**: it does not end the turn, and any other call, a write included, still runs after it. `terminal_tools` is the caller's
  catalog and has no default. Fresh per turn. Import from `cogno_anima.tools.terminal_once`.
- **`AskedClockDispatcher` + `divergence`/`held_proposal`** (`tools/asked_clock.py`) — a declared
  write runs with the ONE hour and the ONE date the person asked for, or it does not run. **Only a PLAIN
  hour runs a call, and whatever is not plain is asked about**: a wrong hour that runs books the wrong time, a
  right one that is refused blocks the person, and a question costs one message. An hour is plain when it is the
  only one in the message, when its clause is a booking ask made only of the words of a booking (a list: `às 15h
  em reunião`, `a loja fecha às 16h` and `quero estar em casa às 16h` have a word that is not on it) and at most one
  thing that is booked before the hour (`reserva um táxi às 15h`, and not `um táxi pro voo às 15h`), and when no word
  of the message, in any clause, denies, limits, corrects or replaces an hour (`não pode ser às 15h?`, `menos às 15h`,
  `depois das 15h`, `corrigindo: era 15h, agora 16h`, `outro horário`). A message with two hours is asked about
  whichever one it seems to settle on (`às 15, aliás 16`), except `muda das 15h para as 16h` with no other word in it, which runs at 16:00 only. Dates keep their own rule: the last
  one said wins where it takes the first one back. An hour written with minutes is read
  whole (`15h30`, `15:30h`, `15h30min`, `às 15.30`, `3:30 p.m.`, `3:30 da tarde`) or not at all, never as the hour
  without them. Minutes in words or apart are read too (`15h e meia`, `às 15 30`, `às 9 e 15`, `quinze pras 4`,
  `a las 4 menos cuarto`, `half past 3`), and so is an hour in words (`às oito e quinze`, `15 para as
  oito`, `meio-dia e meia`, `las ocho menos cuarto`, `half past seven`). An hour that contradicts the word beside it or has two
  readings (`3:30 da noite`), or whose minutes can be something else (`às 14 e 15`, `às 9 e dez
  pessoas`, `marca 15 pras 4`), could not be compared. A number that is something else is no hour, no
  minutes and no end of a range: a length (`uma aula de 1h`, `por 2 horas`, `1h de duração`, `for 2
  hours`, `1h30min` with no `às` before it), the day of a month (`15h 20 de novembro` is 15:00), who or
  what it counts (`mesa para 4 às 21h`, `sala 3`, `table for 4`). An hour of 1 to 12 agrees with a call for either half of the
  day (`às 3:30` with 03:30 and 15:30) unless the message says which (`da tarde`, `de la tarde`, `in
  the afternoon`, `pm`), and then only with that one. All of it in Portuguese, Spanish and English. An answer
  is read the same way (`16h`, `é às 16h`, `a das 16h`), and a message that is one number runs a call at that hour and no
  other. `offered`, the assistant's message being answered, gives the hours of `a segunda opção` and `pode ser`: a yes
  and nothing else runs the one hour offered, a no and nothing else (`não posso`) refuses it, and what is neither
  (`vou pensar`) is asked about, and so is a day with no hour (`sexta`, to `que dia?`). An hour given as taken, or beside a
  question about another one (`às 15h já tem gente. Quer ver outro?`), is not offered. It has no default: `""` says that there was no such message, and `None` that the
  caller does not know, which lets no hour run on a bare `sim`. One
  message is read, not the conversation. A call value with a time zone is compared in `ClockReaders.zone`, and
  cannot be read without it. One predicate, two
  doors: at EXECUTE the call is refused recoverably with both values in the reason (a call the
  person confirmed passes, once, on a yes that says nothing about when; `sim, mas às 16h` is compared); at the
  HOLD the call never reaches `execute`, so `held_proposal`
  says the difference before the proposal. The caller brings everything that is its own, with no
  default: which writes and which arguments (`ClockArguments`), how a date is read (`ClockReaders`),
  today in the person's zone, and the sentences the person reads (`DivergenceWording`). **What could
  not be compared did not agree**: a reader that raises, or a value nobody can read in the call,
  refuses the call (`CLOCK_NOT_COMPARED`) and makes the hold door say `DivergenceWording.unchecked`.
  **Three outcomes at EXECUTE.** The call RUNS when it agrees, or when the message says nothing about when.
  It is REFUSED when the message asks for a plain hour and it carries another, when its date differs, when a value of
  it cannot be read, when the message is absent or blank, when the person says no to what was offered or the
  hour is not among the offered ones, and, where the message asks for no plain hour and has no word that leaves
  every hour open, when the call's hour is none of the numbers the person wrote, in digits or in words
  (`HourNotWritten`, `HOUR_NOT_WRITTEN`): a call at 10:00 is not what `às 14 e 15` asks for, whatever that is. It is to be ASKED when its hour is one of them, or when a word says no, gives a limit or measures from another
  hour (`1h antes das 18h`, `das 14h às 16h`), whatever its hour is (`HourNotRead`): the result is a
  `HourToAsk`, a `ToolResult` with `ok=False` and nothing executed whose `error` tells the executor to
  ask the person, and whose type lets the host ask by itself instead, with a proposal of its own
  (`needs_confirmation=True`) that can offer `call_time`. The hold door says `unchecked` for both.
  **Every part of a declared call that runs with no comparison writes `asked_clock_passed_unchecked`**, with a
  `reason` of a closed list: `nothing_said`, `not_one_date`, `no_value` (whether the value is required is the
  tool's schema to say) and `confirmed`; and, only with `pass_unchecked=True`, `hour_to_ask`,
  `hour_not_written`, `not_readable`, `message_absent` and `reader_failed`. Leave that option out. It never runs
  a call already known to differ. The guide has the table. `day_is_grounded` is the companion question for a
  scheduled call whose day was named relatively: was that day resolved on this turn? It is a
  different reader from `explicit_values.py`, which finds every time a text states. Import from
  `cogno_anima.tools.asked_clock`.
- **`IdProvenanceDispatcher`** (`tools/id_provenance.py`) — refuses (recoverably) a guarded write
  whose id did not appear in a successful result of its read EARLIER IN THE SAME TURN, so a stale id
  recalled from an old session's memories cannot reach a write. `guarded` (`tool → (id argument, the
  READ that legitimises it)`) is INJECTED with no default: which tools carry ids, and which read names
  them, is the caller's catalog — and the read tool is part of the REFUSAL, so naming one the persona
  does not have turns a self-correction into a loop. Build a fresh instance per turn. The match is by
  WHOLE TOKEN, not substring: a forged `12345` that sits INSIDE a longer printed value (a phone, a
  date, another id) is not legitimised, while a real id (`ap-7f3a2c`, a 16-hex reminder id,
  `dr_silva`) matches as itself.
- **Proof of an id is per tool: `ids_proven_by(tool, arguments, result, *, for_tool, guarded)`**
  (`tools/id_provenance.py`) — the ids ONE successful result of `tool` proves for a call to
  `for_tool`, the tool about to receive the id. A guarded tool that declares its read accepts the ids
  of THAT read's results and of no other tool's. The dispatcher keeps the turn's results by the tool
  that gave them and never pools them: with a pool, a model that writes a remembered id into a
  reminder, a note or a draft and lists it back has "read" the id for any guarded tool, although no
  call of its own echoed it.

  | Where the id comes from | Accepted, read declared | Accepted, bare string |
  | --- | --- | --- |
  | Memory, an old conversation, the injected context, an invention | no | no |
  | The person typed it and nothing was read | no: the refusal asks for the read | no |
  | The tool's declared read listed it, or was asked by it | yes | — |
  | Any other tool printed it and its own call carried it, nested or not (an echo) | no | no |
  | Written as free text through one tool and listed back by another | no | yes |
  | The read ANOTHER tool declares listed it | no | yes |
  | Any other tool printed it and its own call did not carry it (a row found) | no | yes |
  | Created this turn | no: refused, asks for the read | yes |
  | The declared read listed it, and a later call echoed it | yes | yes |
  | A failed result, a result of another turn | no | no |

  **A bare string declares no read**, also when a subclass names a tool in `DEFAULT_READ_HINT`. It
  gets the weaker rule: a result proves what it printed minus what its own call was given (keys and
  values, at any depth, in any case), and a read some other entry declares (or the hint names) counts
  whole. That stops an echo and nothing more, so declare the read. `for_tool` has no default, because
  the answer without it is the pooled one.

  **The limit: a declared read counts whole, free text included.** An id inside a text the read
  prints is proven for the tools that declare that read, like any id it lists. So a host must not
  declare a read that returns text a person or a model wrote. The other duty of a declared read: when
  it finds nothing it fails (`ok=False`) or does not print the id it was asked for.

  The declaration is checked when the dispatcher is built: an entry is the argument's name or the pair
  `(id argument, read)`, each a non-blank string, and anything else raises `ValueError`.
- **`id_was_read(value, reads)`** (`tools/id_provenance.py`) — the pure predicate the guard above
  uses, exported so a SECOND reader shares the one definition: a host deciding whether to ARM a held
  (gate-B) call on the next turn asks the SAME question — did this id appear as a whole token in a
  read THIS turn? — rather than re-deriving it and drifting. One definition per rule, the reason
  `committed_this_turn` is one function too. `reads` is what `ids_proven_by` returned for each
  successful call of the turn, with `for_tool` naming the held call's tool and the arguments as the
  model wrote them.
- **`IdempotentDispatcher` + `IdempotencyStore`/`InMemoryIdempotencyStore`/`idempotency_key`**
  (`tools/idempotency.py`) — the same effect never goes out twice without saying so. Before a
  DECLARED call runs, the digest of `(scope, tool, normalised arguments)` is CLAIMED atomically in a
  store; when the same key already succeeded inside the tool's window the call is NOT executed and
  the executor gets `ok=True, side_effect=False` with a note saying when (so `committed_this_turn`
  and its family read it as what it is — this turn wrote nothing — and the contact is always told,
  never blocked in silence). The key is EXACT: normalisation drops only what carries no meaning
  (key order, whitespace runs, NFC, `None`, `150.0`), case and every word stay, so one word changed
  is another message. Claim before, **complete** on `types.call_committed`, **release** when nothing was
  committed (`ok=False`, no write, a gate-C proposal), and **keep PENDING when the call raised** —
  the outcome is unknown, so an identical call inside the window is told it *may* have gone out and
  is not run (at most once; the pending claim expires with the window). A dead store fails OPEN by
  default (`event=idempotency_store_unavailable` + the caller's `on_unavailable` hook), because a
  side table must not switch off every write — **unless the tool's rule sets `fail_closed=True`**
  (2026-11-12): then a store it cannot reach makes the call REFUSE instead
  (`ok=False, side_effect=False`, `event=idempotency_refused_unavailable`, the contact told to
  retry via `closed_notice`/`default_closed_notice`, in `output` and in `error`: a confirmed call
  that failed is shown to the executor by its error), because a silently repeated financial entry
  or appointment is worse than a retryable refusal. **An answer outside `CLAIMED`/`DONE`/`PENDING`
  is a store that did not answer** and takes the same path in the same direction: executed by
  default, refused under `fail_closed`. `rules` (which tools, which window, optionally
  which arguments, optionally `fail_closed`), `scope` (an empty one DISABLES the guard rather than
  merging contacts) and `notice`/`closed_notice` (the sentences in the tenant's language) are all
  injected — the caller's catalog. **What the guard does not offer is a way to repeat inside the
  window**: a "shall I send it again?" whose "yes" lands on the same key would be answered "already
  done" again, so the note names the exit that works (change what is sent, or let the window pass);
  an explicit repeat needs the gate-C return trip and is a separate change. A caller CAN,
  deliberately, un-remember one key with **`IdempotencyStore.forget(key)`** — it erases a key
  whatever its state, the `DONE` row included (which `release` never does), for a confirmed "yes,
  this one is a DIFFERENT one" on a write where two identical calls can both be legitimate (a
  ledger entry); the next identical call then runs once. The guard never calls it itself.
  Implementers of `IdempotencyStore` add `forget(key)` (a new protocol member; the bundled
  in-memory store has it). Build a fresh instance per turn; the store is shared.
- **`RepeatGuard` + `RepeatRule`/`RepeatStore`/`DeliveredCheck`** (`tools/repeat_guard.py`) — the guard
  above, with the caller's half checked first. `IdempotentDispatcher` lets a write through when the scope
  is empty, the rule is missing or the store does not answer, because each of them can be meant.
  `RepeatGuard` **is built whole or raises `RepeatGuardNotBuilt`**, with a closed `reason`: no store, a
  store that lacks a method, a blank company or actor, an unusable window, no clock. A host that has to go
  on without it uses `WritesRefusedDispatcher`: reads run and no write does, except the ones `allow=` names
  (the way out to a human being; none by default, and nothing keeps one of them from running twice).
  **The key is company, actor, tool and the ERRAND**, the arguments the rule declares. An argument
  declared `aside` makes no difference. One that is in neither list refuses the call, because it may be
  what changes to send the same thing twice. `EVERY_ARGUMENT` puts them all in the key and refuses none:
  it is the weaker reading. **What says the same has one key**: invisible characters make no difference, a
  blank argument is one that is left out, and a whole date and hour counts in one spelling
  (`2031-05-04T16:30`, `2031-05-04 16:30:00` and the same instant with a zone), on the clock of the guard's
  `tz`. A time written in another way counts as it is written.
  **One configuration, two doors.** `.over(dispatcher)` claims, runs and marks; a store that gives no usable
  answer refuses the call, whatever the rule: it takes the fail-closed direction and has no other. `await .delivered(held)`
  asks, before a held call is proposed, whether it already went out: `NEW` (`.clear` is `True`),
  `DELIVERED`, `UNKNOWN` (a crash between the run and the mark: it MAY have gone out), `PARTLY`, or
  `UNREADABLE`. **A read that failed is never "not sent".** The window has to be longer than the slowest
  run. `undoes` maps a tool to the writes it reverses, and its success forgets them for the whole company.
  **A message that was scheduled and then cancelled can be scheduled again.** A rule names its `when`, the
  argument with the time the message goes out at. A call that carries a time is of a family of its own, and that
  is what the cancellation undoes: `undoes={"cancel_postcard": [scheduled("send_postcard")]}`. A message that
  left at once keeps the family of its tool, and a guard with an undo of that one is not built: nothing undoes
  what a person has read. A cancellation from outside a conversation, where no dispatcher sees it, calls
  `await forget_scheduled(store, company=…, tools=[…])`. A repeat is told as what it was: `CallCheck.how` is
  `SENT` or `SCHEDULED`, `.when` is the instant the second goes out at, and its sentence is the caller's
  `scheduled_notice=`, without which `notice=` is refused for such a rule. While its
  hour is still to come, the library's own sentence says that the message was not sent yet and when it leaves by
  itself. The hour it was asked for is not in it: of two hours, the person may be told the wrong one. Once the hour
  has passed, or when nobody can read it, the sentence says only what was asked for, and when: the message may have
  left. The rows have no new field: a twin has the same arguments, so the time is read
  from the call at hand.
  `InMemoryRepeatStore` is the double: bounded, and full it raises rather than drop a live row. Every
  instant is the caller's `clock`. It goes above the gates that may refuse a call and below the recorders:
  a call that raises above it keeps no claim, and one that raises below it does. Fresh per turn. Import
  from `cogno_anima.tools.repeat_guard`.
- **`HiddenToolsDispatcher`** (`tools/hidden_tools.py`) — the tools in `names` are off the table for one
  turn: a job that runs with nobody watching must not schedule another one. The condition is the host's; the
  wrapper gets the names (exact; a bare text is one name; what is no collection of names raises `ValueError`), the `refusal` a caller reads (**required**, and a
  blank one raises `ValueError`: only the host knows what the turn can do instead) and `active`.
  **It takes the tool away in two places.** The schema loses the entry, and with it whatever is built from
  the schema: the native list, the list in the prompt of the text path, `EgoResult.tools_offered`, the scope
  guard's table. And `execute` refuses the call (`ok=False`, no side effect) without reaching the source.
  **Under the EGO that refusal is not what the model reads**, because the EGO runs no name outside the schema
  it was given. Native: it answers `unknown tool` and records the call. Text path: its parser does not read the
  call as one, so nothing is answered or recorded and the words stay in the draft. The refusal is for the other
  callers of `execute`: a host's own loop, a step that calls a tool by name.
  **A call the person confirmed on the turn before does not run either.** In an acting turn the EGO records it as
  not available this turn; in a read-only turn it drops the call and records nothing. Either way the model is
  told nothing, so a host that has to honour that yes leaves the name out of `names`.
  A hidden tool **keeps its policy**: both probes answer what the source answers, so gate B is still there for
  the tools that stay. `active=False` is the source, unchanged, schema object included; only the literal `False`
  switches the wrapper off, so an answer that went missing hides. `hidden` counts the entries the last
  `tools_schema()` took out, `refused` the calls. The log line has the phase and a count and no name
  (`event=tools_hidden`); `on_hidden(phase, count)` lets a host keep a line of its own, and one that raises
  costs nothing but a warning. It goes around the composed dispatcher, not around one source: inside the router,
  another source with a tool of the same name would take its place. It does not reach text that names the tool:
  the persona's prompt, another tool's description, the history. Fresh per turn; two of them add up.
- **`resolve_recipient`/`align_held_recipients`/`split_unresolved`/`one_call_each`**, and
  **`stamp_recipients`/`shown_recipients`/`person_shown`/`as_written`** for the yes
  (`tools/held_recipient.py`) — a held message goes to exactly one person. The people come as
  `(id, label, company)`, and only the sender's company is searched. `ONE` is the only outcome a proposal may
  go on. The others are `SEVERAL` (one name of several people, with the options), `JOINED` (one text with more
  than one name in it), `TOO_MANY` (with no option), `NOBODY` (with what the rule would suggest), `SELF`,
  `OTHER_COMPANY` (which names nobody, and is the caller's fact, not the sender's) and `UNREADABLE`.
  **The sender in the list is read there.** They receive nothing either way. With them among `people`, a name that
  fits them and somebody else is `SEVERAL`, with both in the options, and nothing is held for the other one; without
  them it is the other person's. The caller says which by listing the sender or not.
  **"Wren and Isko" is never held for one of them.** What joins two names is a sign (`&`, `+`, a comma, a
  semicolon, a bar, a slash, a new line) or a word of the caller's languages. The words, the ones that stand
  before a name and how a text is folded are `JoinedNames`, required. Two names are ONE when somebody is
  registered with that very join ("Reed and Sons", also in "Reed and Sons Ltd" while no Sons Ltd is registered),
  or when it is "Surname, First" of one person and of nobody else; any other two are a question. The words are
  compared here: a rule that offers both people of a list as if each had every word of it changes nothing. A
  question too is one person joined by a word to a name nobody has, or beside one in a list when the person wrote
  it (`JoinedNames.typed`); a room after a slash and a role in a list are no second name.
  `one_call_each(held, records)` says when the executor can put it right by itself, calling once for each person:
  every name carries the first name of its person, also when the sender, who receives nothing, is left out of the
  directory, and nothing of the batch can be proposed as it is. Otherwise the person is asked. Tell the executor
  once: which pass this is, the caller knows.
  **Nothing is held for a name the send refuses.** `sends_to(name)`, required, is the send's own resolver, asked
  about the name the call is going to carry, before the yes. Any outcome of it but `ONE` takes the place of ours,
  and a person who is not the one found is `UNREADABLE` (`send_disagrees`). The argument is then left as the
  executor wrote it.
  **The library has no rule for near names.** `search_name=None` accepts an equal name only. The caller's
  rule is called as `search_name(query, [(id, label), …], said=…)` and read by `.outcome`, `.chosen` and
  `.options`; one that raises, or answers with an id it was not given, answered nothing. Each of two joined
  names is asked about twice, with `said=""` and with `said` equal to that name, and the stricter answer stands:
  told the whole of what the person typed, a rule could find one of them for the other. Two people
  registered under one name are `SEVERAL` whatever the rule says, and a character no screen shows does not make
  it another name. The registered name is written into the call, so the name in the proposal is the one the send
  finds; `write_label=False` leaves the executor's.
  `split_unresolved` parts the calls to ask about (`apart`) from the ones that go on (`kept`), and gives the
  `records` of these with the places they have now: hand both to `held_message_refusal`.
  **The yes goes to the person who was shown, or to nobody.** Between a proposal and its yes a name can change
  hands, so the send of a confirmed message does not look for it again. `stamp_recipients(rows, shown, facts=…)`
  writes WHO was shown into the row of the hold, under `SHOWN_RECIPIENT` and beside its arguments:
  `{"id": <recipient_mark of the person's id>, "written": <the name as it was written>}`, the second one only when
  it is another name. `shown` has `(tool, the name in the argument, the person's id, the name as it was written)`
  for each message that was proposed. One name that is two people marks nobody, and neither does a name that more
  rows without the key have than were shown: one of them is of another turn. On the turn of the yes
  `shown_recipients(confirmed_calls, tool=…, facts=…)` gives the mark of each name that this tool was going to write
  to (the one in the argument, without the blanks around it), `""` for a message without one and for a name that only
  another tool has, and nothing at all only when no message to a person was confirmed.
  `person_shown(people, mark, sender=…, still_called=…)` gives the person: of the sender's company, with that id,
  while the caller's `still_called(entry)` is literally `True`, which is where the name that was shown is compared
  with the one of today. It takes no name, and whatever else happens is `None`: nothing is sent, and the caller
  tells the person. A hold written before there were marks has none, so its yes finds nobody and the message is
  asked for again.
  **A mark is not a secret**: an id that is a phone number is found again from it. It stays in the state, and is in no
  log line and in no prompt.
  **Such a message has two names**, and whoever COMPARES a hold reads both: `as_written(rows, facts=…)` gives the
  rows with the name that was written in the argument. Those rows are never executed.
- **`held_message_refusal`/`message_problem`/`ThirdPartyMessageDispatcher`/`PresendJudge`**
  (`tools/held_message.py`) — one list of checks for a message to another person, in three places: before
  the proposal, in front of the judge (so the executor can write it again inside the loop) and at the
  execution. In order: the recipient; the text (there is one, it is the one that will be sent, no personal
  data, unchanged by the caller's `guard`, not too long: a text is given back to be shown only after it was
  read); the time; the caller's own checks (its
  `findings` about the words, then `each` and `whole`); the judge's approval of the attempt that survived.
  **A check that breaks has not passed** (`check_failed`), and **nothing is corrected**: a text the guard
  would change is refused, since the person would confirm words they were not shown.
  **A time that is wrong is never a message without a time.** Whatever is in the time argument and cannot
  be read is `when_incomplete`, what the scheduler does not take is `when_not_accepted`, and only an absent,
  null or blank argument is a message for now. `MessageRules` is the caller's half, and what decides in it
  has no default. The library returns codes; the sentence the person reads is the caller's.
  **So is what the executor reads around a reason**: `ExecutorWording` has a frame for a refusal at the
  execution, a sentence for a check that broke and for a call that is not the confirmed one, two frames for the
  critique in front of the judge, and what stands for a code without a reason. All six are required, at both
  doors, and are rendered to the byte. The reasons inside them are `EXECUTOR_REASONS` for each code that
  `reasons=` does not replace.
  On the turn of a yes `ThirdPartyMessageDispatcher` runs the confirmed call and no other, once, as
  `ConfirmedCallDispatcher` does, and it is the wrapper that `leave_third_party=True` leaves those tools to.
  **Two people in one name are asked about once, and none of them is written to.** "Vale e Rossa" is refused
  as `JOINED`, for the person to say who it is, and each half alone is somebody's name, which a second call would
  find. So the same wrapper keeps the words of the name it refused. Until the turn ends, a call whose recipient is
  made of those words, or of some of them, is refused with the same reason, whatever their case, their accents and
  their order, and whatever the tool. It keeps whoever one of those names may be as well (`Recipient.everyone`): an
  executor that looked "Vale" up and came back with "Sunna Vale" is refused too. A name with another word in it goes
  to the resolver as always, and is refused when it is one of those people. **Nothing else is kept**: no other
  refusal is, and when the executor was told to call once for each person, those calls go on. No call that a yes
  confirmed is held back. What is kept lives in the instance, so build one for each turn. The reason tells the
  executor the same: nobody gets the message now, no other call in this reply, and one question.
  `PresendJudge` wraps the SUPEREGO stage: a message that does not pass is a rejection made without a model,
  with the reason as the critique. A yes waives those checks for the tool it was given to and for no other: a
  message held after a yes to something else was shown to nobody, and is checked. `text_findings` reads a text
  over the caller's words (`TextPatterns`). With `dictated=` it asks the caller whether a text is, whole, one the
  person handed over to be sent: a list of questions is then the content of the message, and not an empty one.
  **A message the judge rejected may be shown with a warning, where the host turns that on.** Without
  `warned=`, the default, it is refused. A `WarnedProposal` says what has to hold for the person to be shown it
  and to decide, and no part of it has a default. **The judge's reason never opens it**: one that names a danger
  (the caller's pattern), that has fewer than three words or that copies the answer's shape back closes it, and one
  that names none proves nothing. What opens it is the rest of the turn: a person wrote it, outside a group; every
  call is a private note to whom they NAMED (`named_by_the_requester`), with nothing the proposal does not show;
  the turn did nothing else; the text has no link, number or proper name they never wrote, is not cut and promises
  no attachment. The refusal keeps its code and says in `reading` the first thing that did not hold, a closed word
  of `REJECTION_READINGS`. `with_a_warning` is true for the ones in `SHOWN_WITH_A_WARNING`, which has one: a new
  reading refuses until somebody puts it there.
  **The record says that a person went over the judge.** `approval_stamps(…, refusal=…)` marks the stamp,
  `stamp_the_hold` writes `OVERRULED` in the row beside the digest, and `overruled(rows)` reads it on the turn of
  the yes. Such a message does not wait behind another one: on a turn that proposes nothing, `stops_waiting` is
  true when a message was refused or another one was tried, because the next yes would send the text the person
  asked to change. The same message under the name that was shown, or under the one that was written, is no other
  one (`another_was_tried`). A notice to a room that promises a video has a reading of its own (`VIDEO_TO_A_ROOM`); the
  sentence about it is the caller's.
  Import each from its own module.
- **`PreJudgeDispatcher` + `PreJudgeSink`/`Proposal`/`PreJudgment`** (`tools/pre_judge.py`, F2.3a) —
  the judge reads a WRITE before it goes out, **in SHADOW**: it changes nothing. For every call the
  source underneath classifies as a write (`is_mutating`; a source with no policy is never judged —
  the core does not guess, and judging every call would spend a model call on every read), an
  INJECTED `judge` callback is started over the PROPOSAL (tool + a deep COPY of the arguments the
  executor chose — a layer below may edit them in place) **beside the call, never in front of it**:
  `execute` does not await it, does not read it and returns exactly the inner's result, exception
  included. The verdict lands in a caller-placed sink from a closed alphabet
  (`PRE_VERDICTS = approved|critique|error|timeout`) with **no text** — a critique quotes the
  arguments, and the arguments are contact data — plus the tool, the wall ms and `committed`
  (`types.call_committed` over the call's own result, so a call that only asked is `False`; `None` when it raised): the facts the activation
  decision needs (agreement with the post-execution judge; writes the pre-judge would have stopped
  that went out anyway). The cost is a `StageMetrics` whose stage the WRAPPER forces to
  `JUDGE_PRE_STAGE = "judge_pre"` whatever the callback labelled it, so a ledger grouping by stage
  books it on its own line and can never fold it into the judge's. The ceiling is a timer beside the
  task (not `wait_for`, which before 3.12 runs the judge as a second task and makes an answered
  verdict need several loop turns); `settle(grace_s=0.0)` at the end of the turn yields one loop
  turn, waits at most `grace_s`, then CANCELS the stragglers and files them as `timeout` — a task
  that outlives its turn is a model call nobody accounts for, and grace 0 means the shadow never
  delays a reply. A judgement cut AFTER its callback handed the prompt over is charged the
  callback's estimate (`Proposal.note_prompt(n)`, called BEFORE the await — since 0.1.4
  `note_prompt(n, prompt_sha)`, so the estimated row carries the digest of the template that was
  SENT, and `ProposalJudge` stamps `prompt_digest(_SYSTEM, <its # Decide block>)` on every row it
  builds: these rows are filed by the host and pass through no orchestrator's stamp, so only the
  layer that authors the text can label them; `ProposalJudge` uses
  `estimate_prompt_tokens`, len//4, declared) on its own ledger line, `JUDGE_PRE_ESTIMATED_STAGE =
  "judge_pre:estimated"` — the provider bills a request it received, and a 0 there makes the
  activation's cost per turn come out low (F2.3a-bis). A callback that never calls the hook, or a
  judgement cut before its first step, records 0 as before (unknown; the `timeout` beside it is
  what makes that readable); an errored one records what the callback measured. The callback this
  package ships is `cogno_anima.stages.ProposalJudge` (`stages/proposal_judge.py`): criterion #1 of
  the judge asked of the CALL — the contact's message, the reply a "yes" answers, the tool's own
  description and the fenced arguments; no rules, no tool results (named in its prompt: an id the
  executor READ is not wrong by itself) — and STRICT about the verdict (only a JSON boolean counts;
  a string `"false"` is `error`, never coerced — since 0.1.3 through `cogno_anima.verdict.read_verdict`,
  the one reader the judge and the scope guard share, which also refuses a verdict key written twice). **F2.3a-v2 gave it the context the first replay
  showed it lacked** — of 43 writes labelled right it rejected 20, every one for want of it — as
  four OPTIONAL inputs, each fenced as the tenant's data and each rendering its own rule inside
  `# Decide` only when given: `now` (the HOST's clock in the tenant's zone, never this library's —
  relative dates are resolved against it), `persona` (the running persona's purpose: an action that
  is its job, with values given in passing, is what was asked), `personas` (`PersonaCard` id → name
  → purpose, the only transfer targets: moving the conversation to the persona the user NAMED, or
  the owner of the task, IS the request; to any other is a different action) and
  `facts_not_wording` (a free-text argument is judged by the facts it states, never its phrasing).
  Without them the prompt is byte for byte the first cut's, pinned by digest with a control
  (`test_pre_judge_context.py`). The tool's name and description, which a server somebody else runs may
  write, open no fence and no section of that prompt (`docs/PROMPT_GUARD.md`). It lives apart from `superego.py` and shares only
  its parser, so no rendering of the post-execution judge moves by a byte. **Enforcement is
  opt-in and per tool (F2.3a-on)**: with `enforce=<(tool) -> bool>` (host-injected — the core names
  no tool) a WRITE it names WAITS for its judgement (`DEFAULT_ENFORCE_TIMEOUT_S = 8.0`) and
  `approved` runs it, `critique` does NOT — the executor gets the host's `confirm` PROPOSAL (gate C,
  replaced by a neutral one if it is not a proposal, so a held call can never read as a write) —
  and `error`/`timeout` run it FAIL OPEN, counted (`PRE_OUTCOMES = executed|held|executed_fail_open`,
  two more keys on that record only). `confirmed(tool, arguments)` lets a call the contact already
  confirmed run unjudged, asked with the call's own arguments so a yes to one object never covers
  another — and it is REQUIRED whenever `enforce` names a tool: it is gate C's return trip, and
  without it the confirmed replay is judged again, so a repeated critique makes the EGO's
  `_refuse_if_still_asking` fail the call the contact confirmed. One judgement per call; without
  `enforce` the wrapper is the shadow byte for byte (`test_pre_judge_enforce.py`, `docs/ACT_CONFIRM_READONLY.md` § enforcement). Build a fresh
  instance and sink per turn.

- **The write policy: `WriteConfirmingDispatcher`, `HesitantWriteDispatcher`,
  `DeEscalationDispatcher`** (`tools/write_policy.py`) — a write asks before it commits, by default.
  Gate B holds what a source marks destructive; whether CREATING a record needs the person's OK is a
  rule of the host, and leaving it to the prompt means a model that skips the proposal has already
  written. The mechanism is here and **no tool is named here**: the four tables are arguments.
  - **Where each one goes.** `WriteConfirmingDispatcher` around each source, INSIDE the router.
    `DeEscalationDispatcher` and then `HesitantWriteDispatcher` around the composed dispatcher. The
    last two read `TurnSignals`, an object the caller places before the turn and fills after the ID
    (`signals_from_id`).
  - **`exempt`** — writes that ask nobody. An exemption never lowers what the source itself marked
    destructive. `extra_confirm` holds a name whatever the tables say and is read first. `aliases`
    (`{function: the name in the tables}`) is for a skill whose functions are one entry of the
    catalog: the tables are read under both names.
  - **`self_confirming`** (`{tool: argument}`) — a tool that reads and then asks (gate C) is not held
    by name, because held by name it never runs and never asks. It counts only while the source
    DECLARES that argument in its schema: a probe of capability, not a list of trusted names. The
    argument carries what the proposal hands back, so it has to be something a caller cannot know
    before the proposal. `confirms_itself(name)` is the same question for a layer above, and the
    router forwards it to the source that owns the tool. Where a layer does not forward it, nobody
    answers and the write is held.
  - **`never_held`** — writes for which being asked is the harm (the way out to a human being). It is
    read BEFORE the inner verdict, on every turn, and never waives what the source marked
    destructive (`source_requires_confirmation`, which the router forwards). A name here belongs in
    `exempt` as well: if asking is the harm, it is whichever gate asks.
  - **`allow`** (required) — what a frustrated turn still offers besides the reads. It has to hold
    everything in `never_held`: a held write is offered again on the next turn and a masked one is
    not. It is read by name, before any question to the policy, so the way out does not depend on a
    source that answers. `confirmed` adds what the person already said yes to.
  - **A tentative turn only tightens.** The exempt writes ask too; a read does not, and a source with
    no policy does not, because without the protocol gate B does not exist. `checked_elsewhere` is for
    a write that a layer above asks about after checking the call.
  - **What the source says needs confirmation is held**, whatever a table says and even when the same
    source says that the tool does not write. A layer is asked `source_requires_confirmation` and
    `requires_confirmation`; a member that is absent or `None` is no answer, and the other one decides.
    The one thing that is not held is a name in `never_held` whose confirmation is only a gate's: its
    blanket rule, or its `extra_confirm`. The router passes such an answer on from a source that has
    `requires_confirmation` alone, and reads an answer to either question that is no boolean as a yes. The
    executor's own probe wants the whole protocol: see § *When a call runs without the question* below.
  - **What lets a write through is exactly `False`.** A policy that raises, or answers with something
    that is no boolean, is read as the strict answer (`event=policy_unreadable`). In the mask, a tool
    nobody could classify is not offered. `offer_unclassified=True` offers it: it is the unsafe legacy
    behaviour, and over a source with no policy it lifts the whole mask. Each time it offers something
    the log says so (`event=deescalation_mask_degraded offered_unclassified=True`).
  - **With no envelope** (`turn=None`) every turn is tentative, and masked.
  - `delegation_record(signals, stop_reason=…)` is the record of a hand-over to another persona. A
    record with a target never leaves with `offered=None`, and a `False` always says why.
  - `tests/unit/test_a_write_asks_first.py` tries each rule on the composed chain, not only on its
    class, and walks every cell of the decision: each answer a source may give, the layers over it, the
    turn, and the tables.

- **The caller's scope: `RoleScopedDispatcher`, `IdentityScopedDispatcher`** (`tools/scoped.py`) — what
  the person of this turn may see and call, and who they are taken for. A source is blind to roles; these
  two know the caller. The tables are the host's: a `RolePolicy` for each role (`policy_for` picks it,
  `merge_policies` joins the ones of several groups of tools) and `RowTools`, the tools that act on
  somebody's rows. Import from `cogno_anima.tools.scoped`.
  - **A role holds what its policy lists and nothing else.** `allowed=None` is no tool. A table is a
    collection of names; a mapping raises `ValueError`, because `{"wipe": False}` read by its keys opens `wipe`. A role the
    library does not know, or a blank one, is a guest (`sanitize_reader_role`), and with no `GUEST` policy
    a guest holds nothing. Case and blanks around do not matter: a stored `admin` holds the `ADMIN` tools. **Check
    the roles you have stored before you adopt it**, if you used to look the table up by the text as it was stored. `refused` keeps a tool on the table and refuses the call, so the executor says so
    instead of improvising. `always_allow` is what every caller has; only `refused` stops one.
  - **Who is asking is written by the host.** Seven arguments say it: `identity_id`, `user_id`, `role`,
    `said`, `identity_label`, `identity_email`, `identity_directory`. A tool takes one by declaring it.
    The model does not see it, and what the model writes there never arrives. When the policy does not
    give one, or the host has no value for it, **the argument is removed and never left blank**: a role
    beside a blank name reads as somebody with that role asking about everybody. One function decides it
    for what is offered and for what is sent. `RolePolicy.model_fills` names the exceptions, as pairs
    `(tool, argument)`: a role that sees everybody asks about a person by naming them. A flag wins over it,
    a visitor has none of it, and the directory cannot be named. Only the arguments at the top of the call
    are read, so a tool must not take who is asking inside a nested one.
  - **A visitor** is given their id, `GUEST` and their own words, whatever the policy says, and never a name,
    an address or the directory: the first two are what they typed.
  - **`RowTools`** has four tables and no default, because a tool left out of them loses its scoping without
    a word. An `agenda_writes` tool gets the caller's own id in `host_id`, unless `model_fills` opens it. A
    `row_writes` tool always gets `identity_id` and `role`, declared or not, and **has to check the row
    against them**. One that does not declare `identity_id`, a list included, is refused to whoever holds only
    their own rows (a visitor, a role with `own_listing_only`): it says it checks nothing. A `listings` tool gets the same two and loses the filters by person. In a `bookings` tool a
    visitor books for themselves. A caller with no id, who holds only their own rows, lists and changes none.
    An `own_id` that is not a text (a number, a `UUID`) raises `ValueError`; blank or `None` is no id.
  - **`merge_policies` never opens what one of its tables closed.** A flag any table sets is set. The one pair
    that would open a booking (`own_listing_only` in one table, `pin_host_id` in another: the role stops booking
    for itself and books for whoever it names) raises `ValueError`. A role that needs both has them in one policy.
  - **A permitted tool that the source does not offer now is refused**, because a layer may hide a tool
    for one turn without refusing it. `offered_only=` narrows that to the names it holds: use it only
    where every source refuses by itself.
  - **`IdentityScopedDispatcher`** is one person's own list on top of the role. `allowed=None` holds nothing;
    `allow_unlisted=True` reads it as every tool but the `denied` ones, and is right only around a dispatcher
    already cut to the person.
  - **The policy of the source.** Both declare `is_mutating` and `requires_confirmation`. When the object right
    under the wrapper does not answer the second, the person is asked; `run_unclassified=True` is the unsafe
    legacy answer (it runs with no question), and covers a member that is absent, never one that raised or gave
    no boolean. **Around `CompositeDispatcher` that protects nothing**: the router answers for its sources, and
    a tool of a source with no policy runs with no question. `WriteConfirmingDispatcher` around that source,
    inside the router, is what asks.
    `source_requires_confirmation` and `confirms_itself` are bound when the source has them, and **nothing else
    of the source is reachable** but the names in `forward`.
  - **What would be refused is refused at once.** `requires_confirmation`, and `source_requires_confirmation` when the
    source has it, are `False` for a tool that `execute` refuses to this caller, whatever the source says, so nobody says yes and only then hears that they may not. If
    the source starts to offer that tool afterwards, it does not run until the question is put again. A
    gate ABOVE these wrappers that asks by a rule of its own (a tentative turn, over a write) still asks first.
  - `identity_directory(members, active=…, addresses=…)` builds the team's list, a name and an address for each
    row. Who is active and which address may be written to are the caller's, with no default. The dispatcher awaits
    the list once, when a tool that takes it is called, and one that fails is no list. `own_email` is given only
    as `check_address` returns it.
  - They go around the composed dispatcher, the person's outside the role's, and below the wrappers of the
    turn. The tests are `tests/unit/test_scoped_dispatcher.py`.

The two recorders, the idempotency guard, the repeat guard, the pre-judge and the gates that only refuse
(`confirmed_calls`, `terminal_once`, `asked_clock`, `held_message`, `WritesRefusedDispatcher`) bind their policy conditionally (they add
no verdict of their own, so claiming one would be a lie about the source), and so do the two masks (`DeEscalationDispatcher`,
`HiddenToolsDispatcher`). The
tentative-turn wrapper overrides `requires_confirmation`, which it tightens, and binds `is_mutating`.
The provenance guard, the write gate and the router DECLARE it: the first and the last answer the EGO's
own fail-safe defaults, and the write gate that everything writes, because all three must answer on
behalf of a source that may have none. So do the two scope wrappers, with the write gate's answers.
`tests/unit/test_protocol_probe_contract.py` derives the wrapper list from the package and fails a new
wrapper that arrives without the binding — the rule is pinned by mechanism, not by a hand-written list.
A wrapper imported by its own path, as those gates and the repeat guard are, pins it in its own file.

### When a call runs without the question

**The executor asks for a policy once, of the object it is given.** `EgoStage.process` keeps the
dispatcher as its policy only when `isinstance(dispatcher, ToolPolicyDispatcher)` holds, which takes
`is_mutating` AND `requires_confirmation`. When it does not hold, gate B does not exist for that pass:
`requires_confirmation` is never called, so a tool it would have held runs at once, with no question, and
nothing in the log says that one was lost. It happens when the object handed to the EGO

- has `requires_confirmation` and no `is_mutating` (absent, or `None`);
- is a wrapper that reaches either member only through `__getattr__`, on Python 3.12 or later;
- is a wrapper that binds what its source has, around a source with half of the protocol.
  `HesitantWriteDispatcher` is one: it asks, and the executor does not listen.

The rest does not depend on the probe: the read-only mask still hides every tool, and a tool that asks by
itself (gate C) is still held.

**To close it, make the OUTERMOST object pass the probe.** Put each source in the router
(`CompositeDispatcher`, which declares both members and asks a source by member) or in
`WriteConfirmingDispatcher`, and have every wrapper above declare both members or bind them with
`bind_delegated`. Then assert `isinstance(dispatcher, ToolPolicyDispatcher)` on the object that goes to the
EGO, after the last wrapper and under the Python version that serves. The router alone does not make a source with NO policy ask: it declared
nothing. `WriteConfirmingDispatcher` around that source does. The scope wrappers
(`tools/scoped.py`) ask only when that source is right under them: around the router they hear the router's
answer, and the tool runs with no question.

### A "yes" opens the tool, not the target

`ctx.metadata["ego_confirmed"]` is `True` or a collection of tool NAMES, and no gate compares arguments.
After a yes to `wipe(A)`, a `wipe(B)` that the model adds in the same turn passes gate B and runs;
`True` does that for every tool of the turn.

**A host that needs the yes to cover one target passes the approved calls and not the name.**
`ctx.metadata["ego_confirmed_calls"]` holds the exact calls (tool and arguments); the EGO runs them before
it consults the model, and does not read `ego_confirmed` to do it. With `ego_confirmed` left out, `wipe(A)`
runs, an identical repeat is blocked as a duplicate, and `wipe(B)` is held and asked about like any first
request.

A host that has to keep `ego_confirmed` wraps `execute` of the composed dispatcher and refuses
(`ToolResult(ok=False, error=…)`) a destructive call whose tool and arguments are not among the approved
ones. `ConfirmedCallDispatcher` (`tools/confirmed_calls.py`) is that wrapper, for the tools of the approved
calls and for no other: under `True`, a call to a tool that no approved row names still runs. Answering `needs_confirmation=True` there asks nobody: for a name already confirmed the EGO records
a failed call. `PreJudgeDispatcher`'s `confirmed(tool, arguments)`
does compare the arguments, but it only spares a confirmed call a second judgement.
