package llama

import "sync"

// Sessions holds one KV cache per session ID. The mutex guards the map, not the caches.
// Details: docs/llama/sessions.md#sessions
type Sessions struct {
	mu     sync.Mutex
	caches map[string]*KVCache

	// the store owns cache sizing; callers only deal in IDs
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
// Details: docs/llama/sessions.md#get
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

// End drops a session and its cache. Ending an unknown id does nothing.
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
