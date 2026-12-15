# Technical Decisions

Record of key architectural and implementation decisions and trade-offs.

## Retry Semantics & `replay_on_retry`

GUI automation actions (clicking submit buttons, typing text, pressing Enter) **cannot generally guarantee exactly-once execution**. An action may have already taken effect on the target application even when post-action verification fails or is uncertain (e.g., due to slow UI rendering or a transient error).

Blindly replaying the previous action sequence on retry can duplicate text, submit forms twice, or corrupt state. Therefore:
- `Limits.replay_on_retry` defaults to `False`.
- When `False`, the orchestrator captures a fresh observation and re-queries `Actor.act(subtask, context, advice)` with the bounded `ActorContext.history` so the actor can inspect what was already attempted.
- When `True`, the orchestrator explicitly replays the previous action sequence for that subtask without re-querying the actor.
