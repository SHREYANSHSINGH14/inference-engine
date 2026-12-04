# sessions.go

Details behind the doc comments in [`llama/sessions.go`](../../llama/sessions.go).

## Sessions

Holds one KV cache per session, keyed by a session ID the caller picks.

It lives beside the model, not in it: the model is weights only and shared by every session,
while each session's cache is its own conversation so far.

**The mutex guards the map, not the caches in it.** Looking up, adding and removing sessions is
safe from any goroutine. Running two Forward calls on the **same** session at once is not: both
would read the same position and write the same rows. One session is one conversation, so its
steps happen one after another; different sessions can run in parallel.

Every cache is sized the same way, so the store owns the sizing and callers only ever deal in
session IDs.

## Get

A new session starts at position 0, so its first Forward is the prefill of its prompt. Each
cache is ~24 MB at maxT 512 (30 layers × K and V × 3 heads × 512 × 64 floats), allocated here
and not again.
