package main

import (
	"bufio"
	"fmt"
	"os"
	"strings"
	"time"

	"inferenceengine/llama"
)

// systemPrompt is the default one from SmolLM2-Instruct's chat template, used when
// the conversation does not supply its own.
const systemPrompt = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"

// multiLineFence opens and closes a multi-line message. A paste with blank lines
// in it would otherwise arrive as one turn per line.
const multiLineFence = `"""`

// runChat is an interactive back-and-forth with an instruct model, keeping ONE
// session open across turns. ctx is the session's context size in tokens: the
// cache holds at most that many, system prompt and every turn included.
//
// The model was fine-tuned on conversations in this template:
//
//	<|im_start|>system
//	You are a helpful ...<|im_end|>
//	<|im_start|>user
//	What is 2+2?<|im_end|>
//	<|im_start|>assistant
//	2+2 is 4.<|im_end|>
//
// and it ends its own reply by producing <|im_end|>, which is the config's EOS.
//
// The point of the session: the cache already holds every earlier turn, so each
// turn feeds only the NEW tokens -- the user's message wrapped in the template --
// and never re-runs the conversation so far. That is the KV cache doing across
// turns what it already did across tokens.
func runChat(model *llama.LlamaForCausalLM, tok *llama.Tokenizer, sched *llama.Scheduler, sampler *llama.Sampler, maxNew, ctx int) {
	sessions := llama.NewSessions(model.Config(), ctx)
	const sessionID = "chat"
	defer sessions.End(sessionID)
	cache := sessions.Get(sessionID)

	eos := model.Config().EOSTokenID

	// pending is the token the model produced last but that was never fed back in.
	// Generation feeds each prediction on the NEXT step, so the final token of a
	// reply -- usually <|im_end|> -- is not in the cache when the turn ends. It goes
	// in front of the next turn's tokens, or the cache would be missing it.
	var pending []int
	// endedCleanly is whether the last reply finished with <|im_end|>. If it was cut
	// off instead, the next turn has to close it first.
	endedCleanly := true

	// turnTokens builds this turn's tokens. A fresh conversation opens with the
	// system prompt; a continuing one first closes the previous reply.
	turnTokens := func(msg string, fresh bool) []int {
		var text string
		switch {
		case fresh:
			text = "<|im_start|>system\n" + systemPrompt + "<|im_end|>\n"
		case endedCleanly:
			text = "\n" // pending already holds that reply's <|im_end|>
		default:
			text = "<|im_end|>\n"
		}
		text += "<|im_start|>user\n" + msg + "<|im_end|>\n<|im_start|>assistant\n"

		if fresh {
			return tok.Encode(text)
		}
		return append(append([]int(nil), pending...), tok.Encode(text)...)
	}

	fmt.Printf("chat mode, %d-token context. Type a message and press Enter.\n", ctx)
	fmt.Printf("For several lines (a paste with blank lines), put %s on its own line before and after.\n", multiLineFence)
	fmt.Println("/reset starts over, /exit or Ctrl-D quits.")

	in := bufio.NewScanner(os.Stdin)
	in.Buffer(make([]byte, 1<<20), 1<<20)
	for {
		fmt.Print("\nyou> ")
		msg, ok := readMessage(in)
		if !ok {
			fmt.Println()
			return
		}
		switch msg {
		case "":
			continue
		case "/exit":
			return
		case "/reset":
			cache.Reset()
			pending, endedCleanly = nil, true
			fmt.Println("(conversation cleared)")
			continue
		}

		feed := turnTokens(msg, cache.N() == 0)

		// Only the MESSAGE has to fit. The reply gets whatever room is left and is cut
		// off when the context runs out, rather than resetting just in case a long
		// reply might not fit.
		if cache.N()+len(feed) > ctx {
			fresh := turnTokens(msg, true)
			if len(fresh) >= ctx {
				fmt.Printf("(this message is %d tokens; it cannot fit in a %d-token context even on its own. Try -ctx %d or a shorter message.)\n",
					len(fresh), ctx, nextPow2(len(fresh)+maxNew))
				continue
			}
			fmt.Printf("(this turn needs %d tokens but only %d of %d are left; starting a new conversation)\n",
				len(feed), ctx-cache.N(), ctx)
			cache.Reset()
			pending = nil
			feed = fresh
		}

		// The prompt fills len(feed) positions and each reply token but the last fills
		// one more, so r replies fill N + len(feed) + (r-1). That must stay within ctx.
		budget := min(maxNew, ctx-cache.N()-len(feed)+1)

		// The scheduler counts EOS as one of the budget tokens, like the old loop did.
		out, err := sched.Submit(llama.Request{Cache: cache, Prompt: feed, MaxNew: budget, Sampler: sampler})
		if err != nil {
			fmt.Println("error:", err)
			return
		}

		fmt.Print("bot> ")
		start := time.Now()
		var reply []int
		printed := ""
		endedCleanly = false
		for pred := range out {
			pending = []int{pred}
			if pred == eos {
				endedCleanly = true
				continue // the channel closes right after EOS
			}
			reply = append(reply, pred)

			// Print only what this token added; see the streaming note in main.
			s := tok.Decode(reply)
			fmt.Print(s[len(printed):])
			printed = s
		}

		elapsed := time.Since(start)
		cut := ""
		switch {
		case endedCleanly:
		case budget < maxNew:
			cut = ", cut off: context full"
		default:
			cut = ", cut off by -max"
		}
		fmt.Printf("\n     [%d tokens in %s%s, context %d/%d]\n",
			len(reply), elapsed.Round(time.Millisecond), cut, cache.N(), ctx)
	}
}

// readMessage reads one message. Normally that is one line. A line that STARTS
// with the fence opens a multi-line message, which runs until a line that ENDS
// with the fence; blank lines inside are kept. The fence may sit on its own line
// or be glued to the text, so all of these are one message:
//
//	"""                     """First paragraph.     """One line."""
//	First paragraph.
//	                        Second paragraph."""
//	Second paragraph.
//	"""
//
// ok is false at end of input (Ctrl-D, or the end of piped input).
func readMessage(in *bufio.Scanner) (msg string, ok bool) {
	if !in.Scan() {
		return "", false
	}
	first := strings.TrimSpace(in.Text())
	if !strings.HasPrefix(first, multiLineFence) {
		return first, true
	}

	// Whatever follows the opening fence on the same line is the first line of the
	// message -- and if that line also ends with the fence, the message is done.
	rest := strings.TrimPrefix(first, multiLineFence)
	if strings.HasSuffix(rest, multiLineFence) {
		return strings.TrimSpace(strings.TrimSuffix(rest, multiLineFence)), true
	}
	lines := []string{rest}

	for in.Scan() {
		line := strings.TrimRight(in.Text(), " \t")
		if strings.HasSuffix(line, multiLineFence) {
			lines = append(lines, strings.TrimSuffix(line, multiLineFence))
			return strings.TrimSpace(strings.Join(lines, "\n")), true
		}
		lines = append(lines, line)
	}
	// Input ended before the closing fence: send what arrived rather than drop it.
	return strings.TrimSpace(strings.Join(lines, "\n")), true
}

// nextPow2 rounds n up to a power of two, for suggesting a -ctx value.
func nextPow2(n int) int {
	p := 1
	for p < n {
		p *= 2
	}
	return p
}
