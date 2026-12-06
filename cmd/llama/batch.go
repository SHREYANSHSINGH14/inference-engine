package main

import (
	"bufio"
	"fmt"
	"os"
	"strings"
	"sync"
	"time"

	"inferenceengine/llama"
)

// runBatch reads one prompt per non-empty line of path and runs them all at once,
// one goroutine and one session each, through the shared scheduler. Results print
// as each request finishes, so short ones come back first.
//
// Every request gets its own sampler with the SAME seed. That makes each prompt's
// output what a solo run with that seed would produce, independent of what else
// happened to share its passes. One shared sampler would hand out its random
// numbers in whatever order the passes visited the requests.
func runBatch(model *llama.LlamaForCausalLM, tok *llama.Tokenizer, sched *llama.Scheduler, path string,
	temp float64, topK int, seed int64, maxNew, ctx int) error {
	prompts, err := readPrompts(path)
	if err != nil {
		return err
	}

	ids := make([][]int, len(prompts))
	for i, p := range prompts {
		ids[i] = tok.Encode(p)
		// the scheduler does not check capacity; an overflow would panic mid-pass
		if len(ids[i])+maxNew-1 > ctx {
			return fmt.Errorf("prompt %d is %d tokens; with -max %d it does not fit in -ctx %d", i, len(ids[i]), maxNew, ctx)
		}
	}

	sessions := llama.NewSessions(model.Config(), ctx)
	eos := model.Config().EOSTokenID

	fmt.Printf("%d prompts, submitted together\n\n", len(prompts))
	start := time.Now()

	var mu sync.Mutex // one result block prints at a time
	var wg sync.WaitGroup
	total := 0
	for i := range prompts {
		wg.Add(1)
		go func() {
			defer wg.Done()
			id := fmt.Sprintf("batch-%d", i)
			defer sessions.End(id)

			out, err := sched.Submit(llama.Request{
				Cache:   sessions.Get(id),
				Prompt:  ids[i],
				MaxNew:  maxNew,
				Sampler: llama.NewSampler(temp, topK, seed),
			})
			if err != nil {
				fmt.Fprintf(os.Stderr, "prompt %d: %v\n", i, err)
				return
			}

			var got []int
			stopped := fmt.Sprintf("-max %d", maxNew)
			for t := range out {
				if t == eos {
					stopped = "end-of-text"
					continue // the scheduler closes the channel right after EOS
				}
				got = append(got, t)
			}

			mu.Lock()
			defer mu.Unlock()
			total += len(got)
			fmt.Printf("[%d] %d prompt + %d new tokens, done at %s (%s)\n    %q\n\n",
				i, len(ids[i]), len(got), time.Since(start).Round(time.Millisecond), stopped,
				prompts[i]+tok.Decode(got))
		}()
	}
	wg.Wait()

	elapsed := time.Since(start)
	fmt.Printf("generated  : %d token(s) across %d prompts in %s  (%.2f tok/s)\n",
		total, len(prompts), elapsed.Round(time.Millisecond), float64(total)/elapsed.Seconds())
	return nil
}

// readPrompts returns the non-empty lines of path, trimmed.
func readPrompts(path string) ([]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var prompts []string
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		if line := strings.TrimSpace(sc.Text()); line != "" {
			prompts = append(prompts, line)
		}
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if len(prompts) == 0 {
		return nil, fmt.Errorf("%s has no prompts", path)
	}
	return prompts, nil
}
