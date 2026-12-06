package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"time"

	"inferenceengine/llama"
)

// repoRoot walks up from the working directory looking for go.mod, so that the
// default -model path resolves the same way no matter which directory you run
// from. A real engine would simply require the flag; this is a convenience for
// development, which is why it lives in cmd/ and not in the llama package.
func repoRoot() string {
	dir, err := os.Getwd()
	if err != nil {
		return "."
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "." // walked to the filesystem root without finding go.mod
		}
		dir = parent
	}
}

// parseTokens turns "19556,253" into []int{19556, 253}.
//
// Validating against vocabSize here rather than deeper in: an out-of-range ID would
// otherwise index past the end of the embedding table and surface as a bare slice
// panic. This is the CLI boundary, so bad input gets an error.
func parseTokens(s string, vocabSize int) ([]int, error) {
	fields := strings.Split(s, ",")
	tokens := make([]int, 0, len(fields))
	for _, f := range fields {
		f = strings.TrimSpace(f)
		if f == "" {
			continue
		}
		id, err := strconv.Atoi(f)
		if err != nil {
			return nil, fmt.Errorf("token %q is not an integer: %w", f, err)
		}
		if id < 0 || id >= vocabSize {
			return nil, fmt.Errorf("token %d is outside the vocabulary [0, %d)", id, vocabSize)
		}
		tokens = append(tokens, id)
	}
	if len(tokens) == 0 {
		return nil, fmt.Errorf("no token IDs given")
	}
	return tokens, nil
}

func main() {
	defaultModel := filepath.Join(repoRoot(), "SmolLM2-135M")
	modelDir := flag.String("model", defaultModel, "directory holding config.json and model.safetensors")
	tokensArg := flag.String("tokens", "12809,936", "comma-separated token IDs to run the forward pass on (19556 is 'Hello')")
	showConfig := flag.Bool("config", false, "print the parsed model config before running")
	maxNew := flag.Int("max", 40, "maximum number of tokens to generate before stopping")
	temp := flag.Float64("temp", 6, "sampling temperature; 0 is greedy and reproducible")
	topK := flag.Int("topk", 40, "restrict sampling to the K highest-scoring tokens; 0 is the whole vocabulary")
	seed := flag.Int64("seed", 1, "RNG seed, so a sampled run can be reproduced")
	ctx := flag.Int("ctx", llama.DefaultMaxSeqLen, "context size in tokens: the most a sequence can hold, prompt and output together (~47 KB of cache per token)")
	prompts := flag.String("prompts", "", "file with one text prompt per line; runs them all at once, each in its own session")
	budget := flag.Int("budget", 32, "most rows (tokens) one forward pass may hold across all sessions; longer prompts are fed in chunks")
	chat := flag.Bool("chat", false, "interactive chat; unless set explicitly, -model becomes SmolLM2-135M-Instruct, -temp 0.2 and -max 200")
	flag.Parse()

	// Chat needs the instruct model and calmer sampling than the one-shot defaults.
	// Only flags the user did NOT pass are changed, so -chat -temp 0 still works.
	if *chat {
		set := map[string]bool{}
		flag.Visit(func(f *flag.Flag) { set[f.Name] = true })
		if !set["model"] {
			*modelDir = filepath.Join(repoRoot(), "SmolLM2-135M-Instruct")
		}
		if !set["temp"] {
			*temp = 0.2
		}
		if !set["max"] {
			*maxNew = 200
		}
	}

	fmt.Printf("Loading model from %s...\n", *modelDir)
	loadStart := time.Now()
	model := llama.NewLlamaForCausalLM(*modelDir)
	fmt.Printf("Loaded in %s\n", time.Since(loadStart).Round(time.Millisecond))

	if *showConfig {
		printConfig(model.Config())
	}

	tok, err := llama.LoadTokenizer(*modelDir)
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}

	// RoPE was trained up to max_position_embeddings; positions past that are
	// angles the model never saw.
	if *ctx < 1 || *ctx > model.Config().MaxSeqLen {
		fmt.Fprintf(os.Stderr, "error: -ctx %d outside [1, %d]\n", *ctx, model.Config().MaxSeqLen)
		os.Exit(1)
	}

	// Every mode goes through the scheduler, even with one session: it is the only
	// path into the model. Cancelling stops it between passes.
	sched := llama.NewScheduler(model, *budget)
	runCtx, stop := context.WithCancel(context.Background())
	defer stop()
	go sched.Run(runCtx)

	if *chat {
		runChat(model, tok, sched, llama.NewSampler(*temp, *topK, *seed), *maxNew, *ctx)
		return
	}

	if *prompts != "" {
		if err := runBatch(model, tok, sched, *prompts, *temp, *topK, *seed, *maxNew, *ctx); err != nil {
			fmt.Fprintln(os.Stderr, "error:", err)
			os.Exit(1)
		}
		return
	}

	tokens, err := parseTokens(*tokensArg, model.Config().VocabSize)
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}

	fmt.Printf("prompt ids : %s\n", joinInts(tokens))
	fmt.Println()

	// Stream the text rather than redrawing it: print the prompt once, then only the
	// bytes each new token adds. Nothing is ever rewritten, so newlines in the output
	// and lines wider than the terminal are harmless.
	//
	// The delta comes from decoding the whole sequence, not the new token alone,
	// because decode works in raw bytes and a single token can carry only part of a
	// multi-byte UTF-8 character. The terminal assembles the character once the rest
	// of its bytes arrive.
	printed := tok.Decode(tokens)
	fmt.Print(printed)

	// The model holds only weights; each conversation's cache lives in the session
	// store. The CLI runs one conversation, so one session ID. A second ID would be
	// a second, independent conversation against the same model.
	sessions := llama.NewSessions(model.Config(), *ctx)
	const sessionID = "cli"
	defer sessions.End(sessionID)
	cache := sessions.Get(sessionID)

	eos := model.Config().EOSTokenID
	promptLen := len(tokens)

	// The prompt plus every generated token but the last goes into the cache.
	// Checked up front so a long prompt is an error here, not a panic mid-run.
	if promptLen+*maxNew-1 > *ctx {
		fmt.Fprintf(os.Stderr, "error: %d prompt tokens + -max %d does not fit in -ctx %d\n", promptLen, *maxNew, *ctx)
		os.Exit(1)
	}

	// Which token to pick is the CLI's policy, not the engine's, so the sampler is
	// built here and handed in. Temperature 0 means greedy, which never touches the
	// RNG and stays reproducible for comparing against a reference.
	sampler := llama.NewSampler(*temp, *topK, *seed)

	// The scheduler feeds the prompt (in chunks if it is longer than -budget), then
	// feeds each sampled token back in, and sends every sampled token here. It
	// closes the channel after EOS or after -max tokens.
	out, err := sched.Submit(llama.Request{Cache: cache, Prompt: tokens, MaxNew: *maxNew, Sampler: sampler})
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}

	fwdStart := time.Now()
	stopped := ""
	for pred := range out {
		if pred == eos {
			stopped = fmt.Sprintf("end-of-text token %d", eos)
			continue // the channel closes right after EOS
		}

		tokens = append(tokens, pred)
		text := tok.Decode(tokens)
		fmt.Print(text[len(printed):])
		printed = text
	}
	elapsed := time.Since(fwdStart)
	fmt.Print("\n\n") // end the streamed text so the summary starts on its own line

	if stopped == "" {
		stopped = fmt.Sprintf("-max %d reached", *maxNew)
	}

	// tokens already holds the prompt plus everything generated -- the loop appended
	// each prediction as it went, so there is nothing left to add here.
	generated := len(tokens) - promptLen
	perTok := elapsed
	if generated > 0 {
		perTok = elapsed / time.Duration(generated)
	}

	fmt.Printf("sampling   : temp %.2f  topk %d  seed %d\n", *temp, *topK, *seed)
	fmt.Printf("stopped    : %s\n", stopped)
	fmt.Printf("all ids    : %s\n", joinInts(tokens))
	fmt.Printf("full text  : %q\n", tok.Decode(tokens))
	fmt.Printf("generated  : %d token(s) in %s  (%s/tok, %.2f tok/s)\n",
		generated, elapsed.Round(time.Millisecond), perTok.Round(time.Millisecond),
		float64(generated)/elapsed.Seconds())
}

// joinInts renders token IDs comma-separated, the same form the -tokens flag takes,
// so the output can be pasted straight back in to continue from here.
func joinInts(ids []int) string {
	parts := make([]string, len(ids))
	for i, id := range ids {
		parts[i] = strconv.Itoa(id)
	}
	return strings.Join(parts, ",")
}

// printConfig prints one Config field per line, labelled with both the Go field
// name and the json tag it was populated from, so the output can be diffed against
// config.json by eye.
//
// Reflection rather than a hand-written list of fields: a new field in Config then
// shows up here for free instead of being silently omitted.
func printConfig(c llama.Config) {
	fmt.Println("Model configuration:")

	v := reflect.ValueOf(c)
	t := v.Type()
	for i := 0; i < t.NumField(); i++ {
		name := t.Field(i).Name
		key := t.Field(i).Tag.Get("json")
		field := v.Field(i)

		// The only map in here is the safetensors header, which runs to hundreds of
		// entries. Print its size rather than its contents.
		var val any = field.Interface()
		if field.Kind() == reflect.Map {
			val = fmt.Sprintf("%d entries", field.Len())
		}

		fmt.Printf("  %-18s %-26s %v\n", name, "("+key+")", val)
	}
}

// progressWidth is how many cells the bar occupies.
const progressWidth = 24

// progress rewrites a single status line in place.
//
// The trick is the leading \r: carriage return moves the cursor to column 0 without
// starting a new line, so the next write overwrites what is already there. That is
// all a download bar or a percentage counter is doing.
//
// The trailing spaces matter -- \r only moves the cursor, it does not erase. Without
// padding, a shorter line would leave the tail of the previous, longer one behind.
func progress(done, total int, elapsed time.Duration) {
	if total <= 0 {
		return
	}
	filled := done * progressWidth / total
	if filled > progressWidth {
		filled = progressWidth
	}
	bar := strings.Repeat("#", filled) + strings.Repeat("-", progressWidth-filled)

	perTok := elapsed
	if done > 0 {
		perTok = elapsed / time.Duration(done)
	}

	fmt.Printf("\r  [%s] %d/%d  %s elapsed  %s/tok     ",
		bar, done, total,
		elapsed.Round(time.Millisecond), perTok.Round(time.Millisecond))
}

// clearLine wipes the progress line so the summary below it starts clean.
func clearLine() {
	fmt.Printf("\r%s\r", strings.Repeat(" ", progressWidth+48))
}
