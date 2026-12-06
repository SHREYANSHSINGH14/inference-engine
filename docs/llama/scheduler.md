# scheduler.go

Continuous batching on top of `ForwardBatch`. Many client goroutines submit requests, and one
scheduler goroutine decides what goes into every pass.

## Request

One generation for one session: feed `Prompt` into `Cache`, then sample up to `MaxNew` tokens.
Every sampled token is sent to the client, including EOS. The client decides what to print.

**At most one Request per session in flight.** The scheduler does not check this. Two requests
on the same `Cache` in one pass would be two segments of one session, which breaks two things:

- **positions:** both would read the same `N()`, so their tokens would overwrite each other's slots
- **memory safety:** `Block` runs segments in parallel, so it would be a data race on the cache

It is the same rule as a chat app: one in-flight request per conversation.

## Scheduler

```
clients (many goroutines)              Run (ONE goroutine)
  Submit ──► inbox (unbuffered) ──►  active []*job   arrival order
                                     plan -> ForwardBatch -> deliver
  <-chan int ◄─────────────────────  one buffered channel per request
```

**One goroutine owns all the state.** Only `Run` reads or writes `active`, the jobs, and the
caches while a request is in flight, so none of them need a lock. It is the same shape as a Raft
node's event loop: other goroutines only talk to it through channels.

**No timer, no "wait until full".** A pass starts as soon as the previous one ends. Requests that
arrive during a pass are picked up by the next one. The pass length is the clock. The only
waiting is when `active` is empty, and then `Run` blocks on the inbox instead of spinning.
Waiting to fill a batch would delay every decoding session's next token, to gain at most one pass
for the newcomers.

**`budget`** is the most rows a pass may hold. It bounds the latency of a pass, so a long prompt
cannot take over a pass: it gets chunked. Choose it by measuring pass time against rows.

## Submit

Wraps the request in a job and hands it to `Run`.

- **The inbox is unbuffered.** A send succeeds only while `Run` is receiving. Once `Run` has
  returned, only `done` is ready, so `Submit` returns `ErrStopped` instead of blocking forever.
  With a buffered inbox, a request could sit in the buffer after `Run` exits, and its channel
  would never close.
- **The output channel is buffered to `MaxNew`.** The scheduler sends at most `MaxNew` tokens,
  so its sends never block. A slow or gone client can never stall the engine for every other
  session.

## Run

The loop: block if idle, collect everything in the inbox, check for shutdown, plan, pass, deliver.

**Shutdown is checked only between passes.** `Infer` calls `Advance` on every cache before layer
0, so a pass cut halfway would leave caches whose counters claim tokens that were never written.
On shutdown, every active job's channel is closed, so no client waits forever.

A client cannot tell "finished" from "engine stopped". Both just close the channel.

## plan

Builds one pass from `active`. A job is in exactly one of two states:

| state | `generated` | `pending` | goes into the pass as |
|---|---|---|---|
| prefill | 0 | rest of the prompt | a chunk of up to `room` tokens |
| decode | > 0 | the last sampled token | one row |

**Decode goes first.** A decoding session costs one row and someone is waiting for its next
token. Prefill fills whatever budget is left, oldest request first. A prefill job is
not started separately from one mid-prompt: both just have `pending` left to feed.

**Only the final chunk samples.** `NeedsLogits` is true only when the chunk takes all of
`pending`. Earlier chunks only fill the cache.

Each job appears at most once per pass: the two loops select disjoint states. That is what keeps
the one-segment-per-session rule inside a pass.

**Starvation.** If at least `budget` sessions are decoding, prefill gets no rows, so new requests
wait until some finish. vLLM avoids this with a separate cap on running sessions (`max_num_seqs`).
There is no such cap here.

## deliver

Applies one pass's results:

- **non-final chunk:** drop the tokens just fed from `pending`
- **sampled:** send the token, count it, and either finish (EOS or `MaxNew` reached, so close the
  channel) or make that token the next `pending`

The remaining jobs keep arrival order, so prefill stays first come, first served.

**The final token is never fed.** A finished request's last sampled token is not in the cache.
A chat that continues the session must feed it with the next turn's prompt.
