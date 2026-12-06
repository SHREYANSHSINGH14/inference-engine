package llama

import (
	"context"
	"errors"
)

// ErrStopped is returned by Submit once the scheduler's Run has returned.
var ErrStopped = errors.New("scheduler: stopped")

// Request is one generation: feed Prompt into Cache, then sample up to MaxNew tokens.
// A session (Cache) may have at most one Request in flight.
// Details: docs/llama/scheduler.md#request
type Request struct {
	Cache   *KVCache
	Prompt  []int
	MaxNew  int
	Sampler *Sampler
}

// job is a Request's progress, owned by the scheduler goroutine.
type job struct {
	req       Request
	pending   []int    // tokens not yet fed: the prompt's remainder, or the last sampled token
	generated int      // tokens sampled so far
	out       chan int // buffered to MaxNew, so a send never blocks
}

// Scheduler packs many sessions' requests into shared passes, at most budget rows each.
// Details: docs/llama/scheduler.md#scheduler
type Scheduler struct {
	m      *LlamaForCausalLM
	budget int
	inbox  chan *job     // unbuffered: a send succeeds only while Run is receiving
	done   chan struct{} // closed when Run returns
}

// NewScheduler builds a scheduler; call Run in its own goroutine.
func NewScheduler(m *LlamaForCausalLM, budget int) *Scheduler {
	return &Scheduler{
		m:      m,
		budget: budget,
		inbox:  make(chan *job),
		done:   make(chan struct{}),
	}
}

// Submit queues a request and returns a channel of its sampled tokens, closed when it ends.
// Details: docs/llama/scheduler.md#submit
func (s *Scheduler) Submit(r Request) (<-chan int, error) {
	j := &job{req: r, pending: r.Prompt, out: make(chan int, r.MaxNew)}
	select {
	case s.inbox <- j:
		return j.out, nil
	case <-s.done:
		return nil, ErrStopped
	}
}

// Run is the engine loop: admit, build a batch, run one pass, deliver; until ctx is done.
// Details: docs/llama/scheduler.md#run
func (s *Scheduler) Run(ctx context.Context) {
	defer close(s.done)

	var active []*job // arrival order
	for {
		// idle: block until work arrives, never spin
		if len(active) == 0 {
			select {
			case j := <-s.inbox:
				active = append(active, j)
			case <-ctx.Done():
				return
			}
		}

		// admit everything that arrived during the last pass, without blocking
	drain:
		for {
			select {
			case j := <-s.inbox:
				active = append(active, j)
			default:
				break drain
			}
		}

		// shutdown is checked between passes only; a pass is never cut short
		if ctx.Err() != nil {
			for _, j := range active {
				close(j.out)
			}
			return
		}

		reqs, jobs := s.plan(active)
		toks := s.m.ForwardBatch(reqs)
		active = s.deliver(active, reqs, jobs, toks)
	}
}

// plan picks this pass's segments: decode jobs first, then prompt chunks, within budget.
// Details: docs/llama/scheduler.md#plan
func (s *Scheduler) plan(active []*job) ([]BatchRequest, []*job) {
	var reqs []BatchRequest
	var jobs []*job
	room := s.budget

	// decode: exactly one pending token, one row each
	for _, j := range active {
		if room == 0 {
			break
		}
		if len(j.pending) == 1 && j.generated > 0 {
			reqs = append(reqs, BatchRequest{Cache: j.req.Cache, Tokens: j.pending, NeedsLogits: true, Sampler: j.req.Sampler})
			jobs = append(jobs, j)
			room--
		}
	}

	// prefill: the rest, oldest first, chunked to what is left of the budget
	for _, j := range active {
		if room == 0 {
			break
		}
		if j.generated > 0 {
			continue
		}
		n := min(len(j.pending), room)
		reqs = append(reqs, BatchRequest{
			Cache:       j.req.Cache,
			Tokens:      j.pending[:n],
			NeedsLogits: n == len(j.pending), // only the prompt's final chunk samples
			Sampler:     j.req.Sampler,
		})
		jobs = append(jobs, j)
		room -= n
	}
	return reqs, jobs
}

// deliver advances each planned job by its pass result and returns the jobs still active.
// Details: docs/llama/scheduler.md#deliver
func (s *Scheduler) deliver(active []*job, reqs []BatchRequest, jobs []*job, toks []int) []*job {
	eos := s.m.Config().EOSTokenID
	finished := make(map[*job]bool)

	for i, j := range jobs {
		if !reqs[i].NeedsLogits {
			// a non-final prompt chunk: drop what was fed, sample nothing
			j.pending = j.pending[len(reqs[i].Tokens):]
			continue
		}

		t := toks[i]
		j.out <- t
		j.generated++
		if t == eos || j.generated == j.req.MaxNew {
			close(j.out)
			finished[j] = true
			continue
		}
		j.pending = []int{t}
	}

	// keep arrival order for the jobs that remain
	kept := active[:0]
	for _, j := range active {
		if !finished[j] {
			kept = append(kept, j)
		}
	}
	return kept
}
