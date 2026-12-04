package llama

import "sync"

// Sessions holds one KV cache per session, keyed by a session ID the caller picks.
//
// It lives beside the model, not in it: the model is weights only and shared by
// every session, while each session's cache is its own conversation so far.
//
// The mutex guards the MAP, not the caches in it. Looking up, adding and removing
// sessions is safe from any goroutine. Running two Forward calls on the SAME
// session at once is not: both would read the same position and write the same
// rows. One session is one conversation, so its steps happen one after another;
// different sessions can run in parallel.
type Sessions struct {
	mu     sync.Mutex
	caches map[string]*KVCache

	// Every cache is sized the same way, so the store owns the sizing and callers
	// only ever deal in session IDs.
	config Config
	maxT   int
}

// NewSessions creates an empty store whose caches hold up to maxT tokens each.
func NewSessions(c Config, maxT int) *Sessions {
	return &Sessions{
		caches: make(map[string]*KVCache),
		config: c,
		maxT:   maxT,
	}
}

// Get returns the cache for id, creating an empty one the first time id is seen.
//
// A new session starts at position 0, so its first Forward is the prefill of its
// prompt. Each cache is ~24 MB at maxT 512 (30 layers x K and V x 3 heads x 512 x
// 64 floats), allocated here and not again.
func (s *Sessions) Get(id string) *KVCache {
	s.mu.Lock()
	defer s.mu.Unlock()

	c, ok := s.caches[id]
	if !ok {
		c = NewKVCache(s.config, s.maxT)
		s.caches[id] = c
	}
	return c
}

// End drops a session and its cache, so the memory can be collected. Ending an
// unknown id does nothing.
func (s *Sessions) End(id string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.caches, id)
}

// Len is how many sessions are open.
func (s *Sessions) Len() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.caches)
}
