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

	"github.com/k3a/html2text"
	"github.com/openai/openai-go"
	"github.com/openai/openai-go/option"
	"github.com/openai/openai-go/shared"
)

var client openai.Client

func extractCompanyInformation(companyInformation string) (string, time.Duration, error) {
	start := time.Now()

	resp, err := client.Chat.Completions.New(context.Background(), openai.ChatCompletionNewParams{
		Model: "gpt-5-nano",
		Messages: []openai.ChatCompletionMessageParamUnion{
			openai.SystemMessage(
				"You are a legal advisor. " +
					"Given a company's information, extract the company's name, description, and address.",
			),
			openai.UserMessage(companyInformation),
		},
		ReasoningEffort: "minimal",
		ResponseFormat: openai.ChatCompletionNewParamsResponseFormatUnion{
			OfJSONSchema: &shared.ResponseFormatJSONSchemaParam{
				Type: "json_schema",
				JSONSchema: shared.ResponseFormatJSONSchemaJSONSchemaParam{
					Name:   "CompanyInformation",
					Strict: openai.Bool(true),
					Schema: map[string]interface{}{
						"type": "object",
						"properties": map[string]interface{}{
							"company": map[string]interface{}{
								"type":        "object",
								"description": "The company information.",
								"properties": map[string]interface{}{
									"name": map[string]interface{}{
										"type":        "string",
										"description": "The name of the company.",
									},
									"description": map[string]interface{}{
										"type":        "string",
										"description": "The description of the company.",
									},
									"address": map[string]interface{}{
										"type":        "object",
										"description": "The address of the company.",
										"properties": map[string]interface{}{
											"streetName": map[string]interface{}{
												"type":        []string{"string", "null"},
												"description": "The street name of the company.",
											},
											"streetNumber": map[string]interface{}{
												"type":        []string{"string", "null"},
												"description": "The street number of the company.",
											},
											"city": map[string]interface{}{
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
					},
				},
			},
		},
	})
	duration := time.Since(start)

	if err != nil {
		return "", duration, fmt.Errorf("API call failed: %w", err)
	} else if len(resp.Choices) != 1 {
		return "", duration, fmt.Errorf("unexpected API response: number of choices are %d", len(resp.Choices))
	}

	return resp.Choices[0].Message.Content, duration, nil
}

func main() {
	apiKey := os.Getenv("OPENAI_API_KEY")
	if apiKey == "" {
		fmt.Fprintln(os.Stderr, "error: OPENAI_API_KEY environment variable is not set")
		os.Exit(1)
	}

	client = openai.NewClient(option.WithAPIKey(apiKey))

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

	req, err := http.NewRequest("GET", website, nil)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		return
	}

	httpClient := &http.Client{}
	response, err := httpClient.Do(req)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		return
	}
	defer response.Body.Close()

	data, err := io.ReadAll(response.Body)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		return
	}

	companyInformation := html2text.HTML2Text(string(data))
	result, duration, err := extractCompanyInformation(companyInformation)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		return
	}

	fmt.Println("Duration: " + duration.String())
	fmt.Println("Result: " + result)
}
