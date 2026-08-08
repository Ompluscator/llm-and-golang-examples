package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

const interactionsURL = "https://generativelanguage.googleapis.com/v1beta/interactions"

const model = "gemini-3.6-flash"

const systemPrompt = "You are a helpful time assistant. " +
	"When asked about time at particular locations, " +
	"always use the get_time tool to get current time in a given timezone. " +
	"Never guess the time."

var apiKey string
var httpClient = &http.Client{}
var previousInteractionID string

func getCurrentTime(timezone string) (string, error) {
	location, err := time.LoadLocation(timezone)
	if err != nil {
		return "", fmt.Errorf("failed to load location: %w", err)
	}

	now := time.Now().In(location)
	return now.Format("2006-01-02 15:04:05"), nil
}

var getTimeToolDefinition = functionTool{
	Type:        "function",
	Name:        "get_time",
	Description: "Fetch the current time in a given timezone.",
	Parameters: map[string]any{
		"type": "object",
		"properties": map[string]any{
			"timezone": map[string]any{
				"type":        "string",
				"description": "Tne international timezone name, e.g. America/Los_Angeles.",
			},
		},
		"required": []string{"timezone"},
	},
}

type timeArgs struct {
	Timezone string `json:"timezone"`
}

func callTool(name string, arguments json.RawMessage) string {
	switch name {
	case "get_time":
		var args timeArgs
		if err := json.Unmarshal(arguments, &args); err != nil {
			errMsg, _ := json.Marshal(map[string]string{"error": "failed to parse tool arguments: " + err.Error()})
			return string(errMsg)
		}

		currentTime, err := getCurrentTime(args.Timezone)
		if err != nil {
			errMsg, _ := json.Marshal(map[string]string{"error": err.Error()})
			return string(errMsg)
		}

		out, _ := json.Marshal(map[string]string{"time": currentTime})
		return string(out)

	default:
		errMsg, _ := json.Marshal(map[string]string{"error": fmt.Sprintf("unknown tool: %q", name)})
		return string(errMsg)
	}
}

// --- Interactions API wire types (https://ai.google.dev/api/interactions-api) ---

type functionTool struct {
	Type        string `json:"type"`
	Name        string `json:"name"`
	Description string `json:"description"`
	Parameters  any    `json:"parameters"`
}

// functionResultInput answers one pending "function_call" step. It is sent
// as the sole "input" of a follow-up request chained via
// previous_interaction_id. This example resolves one function call per
// requires_action response and loops rather than guessing how the API wants
// multiple simultaneous results batched.
type functionResultInput struct {
	Type   string `json:"type"`
	CallID string `json:"call_id"`
	Name   string `json:"name"`
	Result string `json:"result"`
}

type interactionRequest struct {
	Model                 string         `json:"model"`
	Input                 any            `json:"input"`
	SystemInstruction     string         `json:"system_instruction,omitempty"`
	Tools                 []functionTool `json:"tools,omitempty"`
	PreviousInteractionID string         `json:"previous_interaction_id,omitempty"`
}

type stepContent struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type interactionStep struct {
	Type      string          `json:"type"`
	Content   []stepContent   `json:"content,omitempty"`
	ID        string          `json:"id,omitempty"`
	Name      string          `json:"name,omitempty"`
	Arguments json.RawMessage `json:"arguments,omitempty"`
}

type interactionResponse struct {
	ID     string            `json:"id"`
	Status string            `json:"status"`
	Steps  []interactionStep `json:"steps"`
}

func createInteraction(req interactionRequest) (*interactionResponse, error) {
	body, err := json.Marshal(req)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(context.Background(), http.MethodPost, interactionsURL, bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("failed to build request: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("x-goog-api-key", apiKey)

	resp, err := httpClient.Do(httpReq)
	if err != nil {
		return nil, fmt.Errorf("API call failed: %w", err)
	}
	defer resp.Body.Close()

	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("failed to read response body: %w", err)
	}

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("API call failed with status %d: %s", resp.StatusCode, string(data))
	}

	var out interactionResponse
	if err := json.Unmarshal(data, &out); err != nil {
		return nil, fmt.Errorf("failed to parse response: %w", err)
	}

	return &out, nil
}

func talkToAgent(userInput string) (string, error) {
	req := interactionRequest{
		Model:                 model,
		Input:                 userInput,
		SystemInstruction:     systemPrompt,
		Tools:                 []functionTool{getTimeToolDefinition},
		PreviousInteractionID: previousInteractionID,
	}

	for {
		resp, err := createInteraction(req)
		if err != nil {
			return "", err
		}

		previousInteractionID = resp.ID

		if resp.Status == "requires_action" {
			var pending *interactionStep
			for _, step := range resp.Steps {
				if step.Type == "function_call" {
					pending = &step
					break
				}
			}
			if pending == nil {
				return "", fmt.Errorf("unexpected response: status requires_action with no function_call step")
			}

			fmt.Printf("  [tool] %s(%s)\n", pending.Name, string(pending.Arguments))

			result := callTool(pending.Name, pending.Arguments)

			fmt.Printf("  [tool result] %s\n", result)

			req = interactionRequest{
				Model: model,
				Input: functionResultInput{
					Type:   "function_result",
					CallID: pending.ID,
					Name:   pending.Name,
					Result: result,
				},
				SystemInstruction:     systemPrompt,
				Tools:                 []functionTool{getTimeToolDefinition},
				PreviousInteractionID: previousInteractionID,
			}
			continue
		}

		for _, step := range resp.Steps {
			if step.Type != "model_output" && step.Type != "message" {
				continue
			}
			for _, content := range step.Content {
				if content.Type == "text" {
					return content.Text, nil
				}
			}
		}

		return "", fmt.Errorf("unexpected response: no text output, status %q", resp.Status)
	}
}

func main() {
	apiKey = os.Getenv("GEMINI_API_KEY")
	if apiKey == "" {
		fmt.Fprintln(os.Stderr, "error: GEMINI_API_KEY environment variable is not set")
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
