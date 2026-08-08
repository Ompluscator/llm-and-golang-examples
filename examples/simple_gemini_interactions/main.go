// Simple chat against Gemini's Interactions API — the newer, stateful API
// Google recommends over legacy generateContent (see simple_gemini_generate_content).
//
// There is no Go SDK for it yet, so this talks to the REST endpoint directly.
// See tools_gemini_interactions for the tool-use variant and more detail on
// the wire format.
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
)

const interactionsURL = "https://generativelanguage.googleapis.com/v1beta/interactions"

var apiKey string
var httpClient = &http.Client{}
var previousInteractionID string

type interactionRequest struct {
	Model                 string `json:"model"`
	Input                 string `json:"input"`
	SystemInstruction     string `json:"system_instruction,omitempty"`
	PreviousInteractionID string `json:"previous_interaction_id,omitempty"`
}

type stepContent struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type interactionStep struct {
	Type    string        `json:"type"`
	Content []stepContent `json:"content,omitempty"`
}

type interactionResponse struct {
	ID    string            `json:"id"`
	Steps []interactionStep `json:"steps"`
}

func talkToAgent(userInput string) (string, error) {
	body, err := json.Marshal(interactionRequest{
		Model:                 "gemini-3.6-flash",
		Input:                 userInput,
		SystemInstruction:     "You are a helpful assistant.",
		PreviousInteractionID: previousInteractionID,
	})
	if err != nil {
		return "", fmt.Errorf("failed to marshal request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(context.Background(), http.MethodPost, interactionsURL, bytes.NewReader(body))
	if err != nil {
		return "", fmt.Errorf("failed to build request: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("x-goog-api-key", apiKey)

	resp, err := httpClient.Do(httpReq)
	if err != nil {
		return "", fmt.Errorf("API call failed: %w", err)
	}
	defer resp.Body.Close()

	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", fmt.Errorf("failed to read response body: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("API call failed with status %d: %s", resp.StatusCode, string(data))
	}

	var out interactionResponse
	if err := json.Unmarshal(data, &out); err != nil {
		return "", fmt.Errorf("failed to parse response: %w", err)
	}

	previousInteractionID = out.ID

	for _, step := range out.Steps {
		if step.Type != "model_output" && step.Type != "message" {
			continue
		}
		for _, content := range step.Content {
			if content.Type == "text" {
				return content.Text, nil
			}
		}
	}

	return "", fmt.Errorf("unexpected response: no text output")
}

func main() {
	apiKey = os.Getenv("GEMINI_API_KEY")
	if apiKey == "" {
		fmt.Fprintln(os.Stderr, "error: GEMINI_API_KEY environment variable is not set")
		os.Exit(1)
	}

	scanner := bufio.NewScanner(os.Stdin)
	fmt.Println("AI assistant ready. Type your question or 'exit' to quit.")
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
