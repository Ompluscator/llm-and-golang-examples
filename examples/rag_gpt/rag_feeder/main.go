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

type fairyTale struct {
	Title string
	Body  string
}

func parseFairyTales(path string) ([]fairyTale, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("failed to open %s: %w", path, err)
	}
	defer f.Close()

	var tales []fairyTale
	var current *fairyTale

	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}

		if title, ok := strings.CutPrefix(line, "## "); ok {
			tales = append(tales, fairyTale{
				Title: title,
			})
			current = &tales[len(tales)-1]
			continue
		}

		if current == nil {
			return nil, fmt.Errorf("body line found before any title: %q", line)
		}
		if current.Body != "" {
			return nil, fmt.Errorf("fairy tale %q has more than one body line, which this simple parser doesn't support", current.Title)
		}
		current.Body = line
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("failed to read %s: %w", path, err)
	}

	return tales, nil
}

func fullText(tale fairyTale) string {
	return tale.Title + "\n\n" + tale.Body
}

func embedTales(ctx context.Context, client openai.Client, tales []fairyTale) ([][]float32, error) {
	texts := make([]string, len(tales))
	for i, tale := range tales {
		texts[i] = fullText(tale)
	}

	resp, err := client.Embeddings.New(ctx, openai.EmbeddingNewParams{
		Model: openai.EmbeddingModelTextEmbedding3Small,
		Input: openai.EmbeddingNewParamsInputUnion{
			OfArrayOfStrings: texts,
		},
	})
	if err != nil {
		return nil, fmt.Errorf("embeddings API call failed: %w", err)
	}
	if len(resp.Data) != len(tales) {
		return nil, fmt.Errorf("expected %d embeddings, got %d", len(tales), len(resp.Data))
	}

	vectors := make([][]float32, len(tales))
	for _, d := range resp.Data {
		v := make([]float32, len(d.Embedding))
		for i, f := range d.Embedding {
			v[i] = float32(f)
		}
		vectors[d.Index] = v
	}

	return vectors, nil
}

func storeTales(ctx context.Context, conn *pgx.Conn, tales []fairyTale, vectors [][]float32) error {
	tx, err := conn.Begin(ctx)
	if err != nil {
		return fmt.Errorf("failed to begin transaction: %w", err)
	}
	defer tx.Rollback(ctx)

	insertSQL := "INSERT INTO fairy_tales (text, embedding, metadata) VALUES ($1, $2, $3::jsonb)"

	for i, tale := range tales {
		metadata, err := json.Marshal(map[string]string{"title": tale.Title})
		if err != nil {
			return fmt.Errorf("failed to marshal metadata for %q: %w", tale.Title, err)
		}

		_, err = tx.Exec(ctx, insertSQL, fullText(tale), pgvector.NewVector(vectors[i]), string(metadata))
		if err != nil {
			return fmt.Errorf("failed to insert %q: %w", tale.Title, err)
		}

		fmt.Printf("  [stored] %s\n", tale.Title)
	}

	if err := tx.Commit(ctx); err != nil {
		return fmt.Errorf("failed to commit transaction: %w", err)
	}

	return nil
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

	tales, err := parseFairyTales("examples/rag_gpt/data/fairy_tales.md")
	if err != nil {
		log.Fatalf("error: %v\n", err)
	}
	fmt.Printf("Parsed %d fairy tales from %s\n", len(tales), "examples/rag_gpt/data/fairy_tales.md")

	client := openai.NewClient(option.WithAPIKey(apiKey))

	fmt.Println("Requesting embeddings...")
	vectors, err := embedTales(ctx, client, tales)
	if err != nil {
		log.Fatalf("error: %v\n", err)
	}

	conn, err := pgx.Connect(ctx, connString)
	if err != nil {
		log.Fatalf("error: failed to connect to database: %v\n", err)
	}
	defer conn.Close(ctx)

	if err := pgxvec.RegisterTypes(ctx, conn); err != nil {
		log.Fatalf("error: failed to register pgvector types (is the vector extension installed?): %v\n", err)
	}

	fmt.Println("Storing fairy tales...")
	if err := storeTales(ctx, conn, tales, vectors); err != nil {
		log.Fatalf("error: %v\n", err)
	}

	fmt.Printf("Done. Stored %d fairy tales in %q.\n", len(tales), "fairy_tales")
}
