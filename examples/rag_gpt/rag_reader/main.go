package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"strings"

	"github.com/jackc/pgx/v5"
	"github.com/openai/openai-go"
	"github.com/openai/openai-go/option"
	"github.com/pgvector/pgvector-go"
	pgxvec "github.com/pgvector/pgvector-go/pgx"
)

var history []openai.ChatCompletionMessageParamUnion
var openaiClient openai.Client
var dbConn *pgx.Conn

var searchToolDefinition = openai.ChatCompletionToolParam{
	Type: "function",
	Function: openai.FunctionDefinitionParam{
		Name: "search_fairy_tale",
		Description: openai.String(
			"Search the fairy tale library for tales matching a natural-language description " +
				"of their plot, characters, or theme. Returns the most similar tales with their full text.",
		),
		Parameters: openai.FunctionParameters{
			"type": "object",
			"properties": map[string]interface{}{
				"description": map[string]interface{}{
					"type":        "string",
					"description": "A description of the fairy tale to look for, e.g. plot points, characters, or setting.",
				},
			},
			"required":             []string{"description"},
			"additionalProperties": false,
		},
	},
}

type searchArgs struct {
	Description string `json:"description"`
}

type searchMatch struct {
	Title    string  `json:"title"`
	Text     string  `json:"text"`
	Distance float64 `json:"distance"`
}

func embedQuery(ctx context.Context, query string) ([]float32, error) {
	resp, err := openaiClient.Embeddings.New(ctx, openai.EmbeddingNewParams{
		Model: openai.EmbeddingModelTextEmbedding3Small,
		Input: openai.EmbeddingNewParamsInputUnion{OfString: openai.String(query)},
	})
	if err != nil {
		return nil, fmt.Errorf("embeddings API call failed: %w", err)
	}
	if len(resp.Data) != 1 {
		return nil, fmt.Errorf("expected 1 embedding, got %d", len(resp.Data))
	}

	raw := resp.Data[0].Embedding
	vector := make([]float32, len(raw))
	for i, f := range raw {
		vector[i] = float32(f)
	}
	return vector, nil
}

func searchFairyTale(ctx context.Context, description string) ([]searchMatch, error) {
	vector, err := embedQuery(ctx, description)
	if err != nil {
		return nil, err
	}

	rows, err := dbConn.Query(ctx,
		"SELECT text, metadata, embedding <=> $1 AS distance FROM fairy_tales ORDER BY distance LIMIT $2",
		pgvector.NewVector(vector),
		3,
	)
	if err != nil {
		return nil, fmt.Errorf("search query failed: %w", err)
	}
	defer rows.Close()

	var matches []searchMatch
	for rows.Next() {
		var text string
		var metadata []byte
		var distance float64
		if err := rows.Scan(&text, &metadata, &distance); err != nil {
			return nil, fmt.Errorf("failed to scan row: %w", err)
		}

		var meta struct {
			Title string `json:"title"`
		}
		if err := json.Unmarshal(metadata, &meta); err != nil {
			return nil, fmt.Errorf("failed to parse metadata: %w", err)
		}

		matches = append(matches, searchMatch{
			Title:    meta.Title,
			Text:     text,
			Distance: distance,
		})
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("failed to read search results: %w", err)
	}

	return matches, nil
}

func callTool(ctx context.Context, call openai.ChatCompletionMessageToolCall) (string, error) {
	switch call.Function.Name {
	case "search_fairy_tale":
		var args searchArgs
		if err := json.Unmarshal([]byte(call.Function.Arguments), &args); err != nil {
			return "", fmt.Errorf("failed to parse tool arguments: %w", err)
		}

		matches, err := searchFairyTale(ctx, args.Description)
		if err != nil {
			errMsg, _ := json.Marshal(map[string]string{"error": err.Error()})
			return string(errMsg), nil
		}

		out, err := json.Marshal(matches)
		if err != nil {
			return "", fmt.Errorf("failed to marshal tool result: %w", err)
		}
		return string(out), nil

	default:
		return "", fmt.Errorf("unknown tool: %q", call.Function.Name)
	}
}

func talkToAgent(ctx context.Context) (string, error) {
	for {
		resp, err := openaiClient.Chat.Completions.New(ctx, openai.ChatCompletionNewParams{
			Model:    openai.ChatModelGPT4oMini,
			Messages: history,
			Tools: []openai.ChatCompletionToolParam{
				searchToolDefinition,
			},
		})
		if err != nil {
			return "", fmt.Errorf("API call failed: %w", err)
		}

		choice := resp.Choices[0]
		history = append(history, choice.Message.ToParam())

		if len(choice.Message.ToolCalls) == 0 {
			return choice.Message.Content, nil
		}

		for _, call := range choice.Message.ToolCalls {
			fmt.Printf("  [tool] %s(%s)\n", call.Function.Name, call.Function.Arguments)

			result, err := callTool(ctx, call)
			if err != nil {
				return "", err
			}

			history = append(history, openai.ToolMessage(result, call.ID))
		}
	}
}

func main() {
	apiKey := os.Getenv("OPENAI_API_KEY")
	if apiKey == "" {
		log.Fatal("error: OPENAI_API_KEY environment variable is not set")
	}

	connString := os.Getenv("DATABASE_URL")
	if connString == "" {
		log.Fatal("error: DATABASE_URL environment variable is not set")
	}

	ctx := context.Background()

	var err error
	dbConn, err = pgx.Connect(ctx, connString)
	if err != nil {
		log.Fatalf("error: failed to connect to database: %v\n", err)
	}
	defer dbConn.Close(ctx)

	if err := pgxvec.RegisterTypes(ctx, dbConn); err != nil {
		log.Fatalf("error: failed to register pgvector types (is the vector extension installed?): %v\n", err)
	}

	openaiClient = openai.NewClient(option.WithAPIKey(apiKey))

	history = append(history, openai.SystemMessage(
		"You are a fairy tale librarian. "+
			"When the user describes a fairy tale by its plot, characters, or theme, "+
			"always use the search_fairy_tale tool to find it in the library. "+
			"Never rely on your own memory of fairy tales; base your answer only on what the tool returns. "+
			"If nothing relevant is found, say so.",
	))

	scanner := bufio.NewScanner(os.Stdin)
	fmt.Println("Fairy tale librarian ready. Describe a fairy tale, or type 'exit' to quit.")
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

		history = append(history, openai.UserMessage(input))

		answer, err := talkToAgent(ctx)
		if err != nil {
			log.Fatalf("error: %v\n", err)
		}

		fmt.Printf("Agent: %s\n\n", answer)
	}
}
