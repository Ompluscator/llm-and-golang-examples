package main

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"
	"github.com/k3a/html2text"
)

var client anthropic.Client

var jsonSchema = map[string]any{
	"type": "object",
	"properties": map[string]any{
		"company": map[string]any{
			"type":        "object",
			"description": "The company information.",
			"properties": map[string]any{
				"name": map[string]any{
					"type":        "string",
					"description": "The name of the company.",
				},
				"description": map[string]any{
					"type":        "string",
					"description": "The description of the company.",
				},
				"address": map[string]any{
					"type":        "object",
					"description": "The address of the company.",
					"properties": map[string]any{
						"streetName": map[string]any{
							"type":        []string{"string", "null"},
							"description": "The street name of the company.",
						},
						"streetNumber": map[string]any{
							"type":        []string{"string", "null"},
							"description": "The street number of the company.",
						},
						"city": map[string]any{
							"type":        []string{"string", "null"},
							"description": "The city of the company.",
						},
					},
					"required": []string{
						"streetName",
						"streetNumber",
						"city",
					},
					"additionalProperties": false,
				},
			},
			"required": []string{
				"name",
				"description",
				"address",
			},
			"additionalProperties": false,
		},
	},
	"required": []string{
		"company",
	},
	"additionalProperties": false,
}

func extractCompanyInformation(companyInformation string) (string, error) {
	start := time.Now()

	resp, err := client.Messages.New(context.Background(), anthropic.MessageNewParams{
		Model:     anthropic.ModelClaudeSonnet4_6,
		MaxTokens: 4096,
		System: []anthropic.TextBlockParam{
			{Text: "You are a legal advisor. " +
				"Given a company's information, extract the company's name, description, and address." +
				"You must provide company description in English"},
		},
		Messages: []anthropic.MessageParam{
			anthropic.NewUserMessage(anthropic.NewTextBlock(companyInformation)),
		},
		OutputConfig: anthropic.OutputConfigParam{
			Effort: anthropic.OutputConfigEffortLow,
			Format: anthropic.JSONOutputFormatParam{
				Schema: jsonSchema,
			},
		},
	})
	duration := time.Since(start)
	fmt.Println("Duration: " + duration.String())

	if err != nil {
		return "", fmt.Errorf("API call failed: %w", err)
	}

	var text strings.Builder
	for _, block := range resp.Content {
		if variant, ok := block.AsAny().(anthropic.TextBlock); ok {
			text.WriteString(variant.Text)
		}
	}

	return text.String(), nil
}

func extractWebsiteContent(websiteURL string) (string, error) {
	req, err := http.NewRequest("GET", websiteURL, nil)
	if err != nil {
		return "", err
	}

	httpClient := &http.Client{}
	response, err := httpClient.Do(req)
	if err != nil {
		return "", err
	}
	defer response.Body.Close()

	data, err := io.ReadAll(response.Body)
	if err != nil {
		return "", err
	}

	return html2text.HTML2Text(string(data)), nil
}

func main() {
	apiKey := os.Getenv("ANTHROPIC_API_KEY")
	if apiKey == "" {
		fmt.Fprintln(os.Stderr, "error: ANTHROPIC_API_KEY environment variable is not set")
		os.Exit(1)
	}

	client = anthropic.NewClient(option.WithAPIKey(apiKey))

	scanner := bufio.NewScanner(os.Stdin)
	fmt.Println("Please provide the company's website URL:")
	fmt.Println()
	if !scanner.Scan() {
		return
	}

	website := strings.TrimSpace(scanner.Text())
	if website == "" {
		return
	}

	companyInformation, err := extractWebsiteContent(website)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		return
	}

	result, err := extractCompanyInformation(companyInformation)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		return
	}

	fmt.Println("Result: " + result)
}
