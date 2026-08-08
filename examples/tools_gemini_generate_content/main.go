package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"time"

	"google.golang.org/genai"
)

var chat *genai.Chat

func getCurrentTime(timezone string) (string, error) {
	location, err := time.LoadLocation(timezone)
	if err != nil {
		return "", fmt.Errorf("failed to load location: %w", err)
	}

	now := time.Now().In(location)
	return now.Format("2006-01-02 15:04:05"), nil
}

var getTimeToolDefinition = &genai.Tool{
	FunctionDeclarations: []*genai.FunctionDeclaration{
		{
			Name:        "get_time",
			Description: "Fetch the current time in a given timezone.",
			ParametersJsonSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"timezone": map[string]any{
						"type":        "string",
						"description": "Tne international timezone name, e.g. America/Los_Angeles.",
					},
				},
				"required": []string{"timezone"},
			},
		},
	},
}

type timeArgs struct {
	Timezone string `json:"timezone"`
}

func callTool(call *genai.FunctionCall) map[string]any {
	switch call.Name {
	case "get_time":
		raw, err := json.Marshal(call.Args)
		if err != nil {
			return map[string]any{"error": "failed to marshal tool arguments: " + err.Error()}
		}

		var args timeArgs
		if err := json.Unmarshal(raw, &args); err != nil {
			return map[string]any{"error": "failed to parse tool arguments: " + err.Error()}
		}

		currentTime, err := getCurrentTime(args.Timezone)
		if err != nil {
			return map[string]any{"error": err.Error()}
		}

		return map[string]any{"time": currentTime}

	default:
		return map[string]any{"error": fmt.Sprintf("unknown tool: %q", call.Name)}
	}
}

func talkToAgent(userInput string) (string, error) {
	resp, err := chat.SendMessage(context.Background(), genai.Part{Text: userInput})
	if err != nil {
		return "", fmt.Errorf("API call failed: %w", err)
	}

	for {
		calls := resp.FunctionCalls()
		if len(calls) == 0 {
			return resp.Text(), nil
		}

		responseParts := make([]genai.Part, 0, len(calls))
		for _, call := range calls {
			fmt.Printf("  [tool] %s(%v)\n", call.Name, call.Args)

			result := callTool(call)

			fmt.Printf("  [tool result] %v\n", result)

			responseParts = append(responseParts, genai.Part{
				FunctionResponse: &genai.FunctionResponse{
					ID:       call.ID,
					Name:     call.Name,
					Response: result,
				},
			})
		}

		resp, err = chat.SendMessage(context.Background(), responseParts...)
		if err != nil {
			return "", fmt.Errorf("API call failed: %w", err)
		}
	}
}

func main() {
	apiKey := os.Getenv("GEMINI_API_KEY")
	if apiKey == "" {
		fmt.Fprintln(os.Stderr, "error: GEMINI_API_KEY environment variable is not set")
		os.Exit(1)
	}

	ctx := context.Background()

	client, err := genai.NewClient(ctx, &genai.ClientConfig{APIKey: apiKey})
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: failed to create client: %v\n", err)
		os.Exit(1)
	}

	chat, err = client.Chats.Create(ctx, "gemini-3.6-flash", &genai.GenerateContentConfig{
		SystemInstruction: &genai.Content{
			Parts: []*genai.Part{genai.NewPartFromText("You are a helpful time assistant. " +
				"When asked about time at particular locations, " +
				"always use the get_time tool to get current time in a given timezone. " +
				"Never guess the time.")},
		},
		Tools: []*genai.Tool{getTimeToolDefinition},
	}, nil)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: failed to create chat: %v\n", err)
		os.Exit(1)
	}

	scanner := bufio.NewScanner(os.Stdin)
	fmt.Println("Time assistant ready. Type your question or 'exit' to quit.")
	fmt.Println()

	for {
		fmt.Print("Human: ")
		if !scanner.Scan() {
			break
		}

		input := strings.TrimSpace(scanner.Text())
		if input == "" {
			continue
		}
		if strings.EqualFold(input, "exit") {
			fmt.Println("Bye.")
			break
		}

		answer, err := talkToAgent(input)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			continue
		}

		fmt.Printf("Agent: %s\n\n", answer)
	}
}
