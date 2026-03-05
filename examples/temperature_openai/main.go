package main

import (
	"context"
	"fmt"
	"os"

	"github.com/openai/openai-go"
	"github.com/openai/openai-go/option"
)

func run(temp float64) {
	apiKey := os.Getenv("OPENAI_API_KEY")
	if apiKey == "" {
		fmt.Fprintln(os.Stderr, "error: OPENAI_API_KEY environment variable is not set")
		os.Exit(1)
	}

	client := openai.NewClient(option.WithAPIKey(apiKey))

	resp, err := client.Chat.Completions.New(
		context.Background(),
		openai.ChatCompletionNewParams{
			Model: openai.ChatModelGPT4_1Nano,
			Messages: []openai.ChatCompletionMessageParamUnion{
				openai.UserMessage("Tell me an important historical figure. Just give me the name."),
			},
			Temperature: openai.Float(temp),
			N:           openai.Int(5),
		},
	)

	if err != nil {
		panic(err)
	}

	fmt.Println("Temperature:", temp)

	for i, c := range resp.Choices {
		fmt.Println(i, c.Message.Content)
	}

	fmt.Println()
}

func main() {
	run(0.0)
	run(0.7)
	run(1.5)
}
