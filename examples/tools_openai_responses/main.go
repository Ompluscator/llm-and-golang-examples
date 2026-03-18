package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/openai/openai-go"
	"github.com/openai/openai-go/option"
	"github.com/openai/openai-go/responses"
)

var previousResponseID string
var client openai.Client

func getCurrentTime(timezone string) (string, error) {
	location, err := time.LoadLocation(timezone)
	if err != nil {
		return "", fmt.Errorf("failed to load location: %w", err)
	}

	now := time.Now().In(location)
	return now.Format("2006-01-02 15:04:05"), nil
}

var getTimeToolDefinition = responses.ToolUnionParam{
	OfFunction: &responses.FunctionToolParam{
		Name:        "get_time",
		Description: openai.String("Fetch the current time in a given timezone."),
		Parameters: openai.FunctionParameters{
			"type": "object",
			"properties": map[string]interface{}{
				"timezone": map[string]interface{}{
					"type":        "string",
					"description": "Tne international timezone name, e.g. America/Los_Angeles.",
				},
			},
			"required":             []string{"timezone"},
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

func callTool(call responses.ResponseFunctionToolCall) (string, error) {
	switch call.Name {
	case "get_time":
		var args timeArgs
		if err := json.Unmarshal([]byte(call.Arguments), &args); err != nil {
			return "", fmt.Errorf("failed to parse tool arguments: %w", err)
		}

		currentTime, err := getCurrentTime(args.Timezone)
		if err != nil {
			errMsg, _ := json.Marshal(map[string]string{"error": err.Error()})
			return string(errMsg), nil
		}

		result := timeResult{
			Time: currentTime,
		}
		out, err := json.Marshal(result)
		if err != nil {
			return "", fmt.Errorf("failed to marshal tool result: %w", err)
		}
		return string(out), nil

	default:
		return "", fmt.Errorf("unknown tool: %q", call.Name)
	}
}

func talkToAgent(userInput string) (string, error) {
	params := responses.ResponseNewParams{
		Model: openai.ChatModelGPT4oMini,
		Instructions: openai.String(
			"You are a helpful time assistant. " +
				"When asked about time at particular locations, " +
				"always use the get_time tool to get current time in a given timezone. " +
				"Never guess the time.",
		),
		Input: responses.ResponseNewParamsInputUnion{
			OfString: openai.String(userInput),
		},
		Tools: []responses.ToolUnionParam{
			getTimeToolDefinition,
		},
	}

	if previousResponseID != "" {
		params.PreviousResponseID = openai.String(previousResponseID)
	}

	for {
		resp, err := client.Responses.New(context.Background(), params)
		if err != nil {
			return "", fmt.Errorf("API call failed: %w", err)
		}

		previousResponseID = resp.ID

		var toolResultItems []responses.ResponseInputItemUnionParam
		hasToolCalls := false

		for _, item := range resp.Output {
			switch item.Type {
			case "function_call":
				hasToolCalls = true
				toolCall := item.AsFunctionCall()

				fmt.Printf("[tool call: %s(%s)]\n", toolCall.Name, toolCall.Arguments)

				result, err := callTool(toolCall)
				if err != nil {
					result = fmt.Sprintf("error: %s", err.Error())
				}

				fmt.Printf("[tool result: %s]\n", result)

				toolResultItems = append(toolResultItems, responses.ResponseInputItemParamOfFunctionCallOutput(toolCall.CallID, result))
			case "message":
				msg := item.AsMessage()
				for _, content := range msg.Content {
					if content.Type == "output_text" {
						return content.AsOutputText().Text, nil
					}
				}
			}
		}

		if !hasToolCalls {
			return "", fmt.Errorf("unexpected response: no text output and no tool calls")
		}

		params = responses.ResponseNewParams{
			Model:              openai.ChatModelGPT4oMini,
			PreviousResponseID: openai.String(previousResponseID),
			Input: responses.ResponseNewParamsInputUnion{
				OfInputItemList: toolResultItems,
			},
			Tools: []responses.ToolUnionParam{
				getTimeToolDefinition,
			},
		}
	}
}

func main() {
	client = openai.NewClient(
		option.WithAPIKey(os.Getenv("OPENAI_API_KEY")),
	)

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
		if input == "exit" {
			break
		}

		text, err := talkToAgent(input)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			continue
		}

		fmt.Printf("Agent: %s\n\n", text)
	}
}
