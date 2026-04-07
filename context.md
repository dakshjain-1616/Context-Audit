# Sample Context Document

This is a sample context file for demonstrating the context-audit tool.

## Introduction

The context-audit tool analyzes how efficiently your prompts use context tokens. It identifies sections that receive little attention from the model's attention mechanism - these are "dead zones" that could potentially be trimmed without losing important information.

## How It Works

1. **Chunking**: The text is split into chunks of approximately 512 tokens each.
2. **Embedding**: Each chunk is embedded into a vector space using feature extraction.
3. **Similarity Analysis**: Cosine similarity between chunks approximates attention patterns.
4. **Dead Zone Detection**: Chunks with low attention scores (< 0.3) are marked as dead.

## Usage Example

```bash
python main.py --prompt-file context.md --window 4096
```

This will analyze the context.md file and produce:
- A summary showing utilization percentage
- A CSV heatmap with token-level scores
- A detailed dead zones report

## Interpretation

- **High utilization (>95%)**: Your context is well-optimized
- **Medium utilization (70-95%)**: Some dead zones detected
- **Low utilization (<70%)**: Significant trimming recommended

## Technical Details

The tool uses:
- numpy for vector operations
- faiss-cpu for efficient similarity search
- A simple feature-based embedding for demonstration

For production use, consider replacing the embedding with a pretrained model like BERT or using the OpenRouter API integration.