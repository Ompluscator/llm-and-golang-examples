package main

import (
	"bufio"
	"context"
	"fmt"
	"os"
	"strings"

	"github.com/openai/openai-go"
	"github.com/openai/openai-go/option"
	"github.com/openai/openai-go/responses"
)

var previousResponseID string
var client openai.Client

func talkToAgent(userInput string) (string, error) {
	params := responses.ResponseNewParams{
		Model: openai.ChatModelGPT4_1Mini,
		Instructions: openai.String(
			"You are a helpful assistant.",
		),
		Input: responses.ResponseNewParamsInputUnion{
			OfString: openai.String(userInput),
		},
	}

	if previousResponseID != "" {
		params.PreviousResponseID = openai.String(previousResponseID)
	}

	resp, err := client.Responses.New(context.Background(), params)
	if err != nil {
		return "", fmt.Errorf("API call failed: %w", err)
	}

	previousResponseID = resp.ID

	for _, item := range resp.Output {
		switch item.Type {
		case "message":
			msg := item.AsMessage()
			for _, content := range msg.Content {
				if content.Type == "output_text" {
					return content.AsOutputText().Text, nil
				}
			}
		}
	}

	return "", fmt.Errorf("unexpected response: no text output and no tool calls")
}

func main() {
	client = openai.NewClient(
		option.WithAPIKey(os.Getenv("OPENAI_API_KEY")),
	)

	scanner := bufio.NewScanner(os.Stdin)

	fmt.Println("AI assistant ready. Type your question or 'exit' to quit.")
	fmt.Println()

	for {
		fmt.Print("You: ")

		if !scanner.Scan() {
			break
		}

		input := strings.TrimSpace(scanner.Text())
		if input == "" {
			continue
		}
		if input == "exit" {
			break
		}

		text, err := talkToAgent(input)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			continue
		}

		fmt.Printf("Assistant: %s\n\n", text)
	}
}
