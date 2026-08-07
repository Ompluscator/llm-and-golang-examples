package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"
)

var history []anthropic.MessageParam
var client anthropic.Client

func getCurrentTime(timezone string) (string, error) {
	location, err := time.LoadLocation(timezone)
	if err != nil {
		return "", fmt.Errorf("failed to load location: %w", err)
	}

	now := time.Now().In(location)
	return now.Format("2006-01-02 15:04:05"), nil
}

var getTimeToolDefinition = anthropic.ToolParam{
	Name:        "get_time",
	Description: anthropic.String("Fetch the current time in a given timezone."),
	InputSchema: anthropic.ToolInputSchemaParam{
		Properties: map[string]any{
			"timezone": map[string]any{
				"type":        "string",
				"description": "Tne international timezone name, e.g. America/Los_Angeles.",
			},
		},
		Required: []string{"timezone"},
		ExtraFields: map[string]any{
			"additionalProperties": false,
		},
	},
}

type timeArgs struct {
	Timezone string `json:"timezone"`
}

type timeResult struct {
	Time string `json:"time"`
}

func callTool(block anthropic.ToolUseBlock) (result string, isError bool) {
	switch block.Name {
	case "get_time":
		var args timeArgs
		if err := json.Unmarshal(block.Input, &args); err != nil {
			errMsg, _ := json.Marshal(map[string]string{"error": "failed to parse tool arguments: " + err.Error()})
			return string(errMsg), true
		}

		currentTime, err := getCurrentTime(args.Timezone)
		if err != nil {
			errMsg, _ := json.Marshal(map[string]string{"error": err.Error()})
			return string(errMsg), true
		}

		out, err := json.Marshal(timeResult{Time: currentTime})
		if err != nil {
			errMsg, _ := json.Marshal(map[string]string{"error": "failed to marshal tool result: " + err.Error()})
			return string(errMsg), true
		}
		return string(out), false

	default:
		errMsg, _ := json.Marshal(map[string]string{"error": fmt.Sprintf("unknown tool: %q", block.Name)})
		return string(errMsg), true
	}
}

func talkToAgent() (string, error) {
	for {
		resp, err := client.Messages.New(context.Background(), anthropic.MessageNewParams{
			Model:     anthropic.ModelClaudeHaiku4_5,
			MaxTokens: 1024,
			System: []anthropic.TextBlockParam{
				{Text: "You are a helpful time assistant. " +
					"When asked about time at particular locations, " +
					"always use the get_time tool to get current time in a given timezone. " +
					"Never guess the time."},
			},
			Messages: history,
			Tools: []anthropic.ToolUnionParam{
				{OfTool: &getTimeToolDefinition},
			},
		})
		if err != nil {
			return "", fmt.Errorf("API call failed: %w", err)
		}

		history = append(history, resp.ToParam())

		var text strings.Builder
		var toolResults []anthropic.ContentBlockParamUnion

		for _, block := range resp.Content {
			switch variant := block.AsAny().(type) {
			case anthropic.TextBlock:
				text.WriteString(variant.Text)
			case anthropic.ToolUseBlock:
				fmt.Printf("  [tool] %s(%s)\n", variant.Name, string(variant.Input))

				result, isError := callTool(variant)
				toolResults = append(toolResults, anthropic.NewToolResultBlock(variant.ID, result, isError))
			}
		}

		if resp.StopReason != anthropic.StopReasonToolUse {
			return text.String(), nil
		}

		history = append(history, anthropic.NewUserMessage(toolResults...))
	}
}

func main() {
	apiKey := os.Getenv("ANTHROPIC_API_KEY")
	if apiKey == "" {
		fmt.Fprintln(os.Stderr, "error: ANTHROPIC_API_KEY environment variable is not set")
		os.Exit(1)
	}

	client = anthropic.NewClient(option.WithAPIKey(apiKey))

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

		history = append(history, anthropic.NewUserMessage(anthropic.NewTextBlock(input)))

		answer, err := talkToAgent()
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			continue
		}

		fmt.Printf("Agent: %s\n\n", answer)
	}
}
