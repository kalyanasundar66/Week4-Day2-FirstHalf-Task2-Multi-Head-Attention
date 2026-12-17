"""Week 4 - Day 2 - Task 2: Multi-Head Attention.

The first part builds a small two-head attention example with PyTorch.
The second part checks attention weights from a pretrained BERT model.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


OUTPUT_FOLDER = Path("outputs")
OUTPUT_FOLDER.mkdir(exist_ok=True)

torch.manual_seed(42)


def attention(query, key, value, mask=None):
    """Calculate scaled dot-product attention."""
    head_size = query.shape[-1]
    scores = query @ key.transpose(-2, -1)
    scores = scores / (head_size ** 0.5)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))

    weights = torch.softmax(scores, dim=-1)
    result = weights @ value
    return result, weights


def run_multi_head_attention():
    print("\n" + "=" * 60)
    print("PART 1: TWO-HEAD ATTENTION FROM SCRATCH")
    print("=" * 60)

    # Four tokens, with four values in each token vector.
    tokens = torch.tensor([
        [1.0, 0.0, 1.0, 0.0],
        [0.0, 2.0, 0.0, 2.0],
        [1.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 2.0, 2.0],
    ])

    model_size = 4
    number_of_heads = 2
    head_size = model_size // number_of_heads

    print("Input token vectors:")
    print(tokens)

    head_results = []

    # Each head has its own query, key and value projections.
    for head_index in range(number_of_heads):
        query_projection = nn.Linear(model_size, head_size, bias=False)
        key_projection = nn.Linear(model_size, head_size, bias=False)
        value_projection = nn.Linear(model_size, head_size, bias=False)

        query = query_projection(tokens)
        key = key_projection(tokens)
        value = value_projection(tokens)

        head_output, head_weights = attention(query, key, value)
        head_results.append(head_output)

        print(f"\nHead {head_index + 1} output:")
        print(head_output)
        print(f"Head {head_index + 1} attention weights:")
        print(head_weights)

    # Join the two 2-dimensional head outputs.
    combined_heads = torch.cat(head_results, dim=-1)
    print("\nConcatenated heads:")
    print(combined_heads)

    # The output layer combines information from both heads.
    output_layer = nn.Linear(model_size, model_size)
    final_output = output_layer(combined_heads)

    print("\nOutput after projection:")
    print(final_output)


def show_causal_mask():
    print("\n" + "=" * 60)
    print("PART 2: CAUSAL MASK IN DECODER ATTENTION")
    print("=" * 60)

    # A lower-triangular mask blocks future token positions.
    mask = torch.tril(torch.ones(4, 4))
    print("Causal mask (1 = allowed, 0 = blocked):")
    print(mask)

    example_scores = torch.tensor([
        [1.0, 2.0, 3.0, 4.0],
        [1.0, 2.0, 3.0, 4.0],
        [1.0, 2.0, 3.0, 4.0],
        [1.0, 2.0, 3.0, 4.0],
    ])

    masked_scores = example_scores.masked_fill(mask == 0, float("-inf"))
    print("\nScores after applying the mask:")
    print(masked_scores)

    print(
        "\nA causal mask stops a decoder from looking at future tokens. "
        "Each position can use only the current token and earlier tokens."
    )


def inspect_bert_attention():
    print("\n" + "=" * 60)
    print('PART 3: HUGGING FACE ATTENTION FOR "THE BANK BY THE RIVER WAS STEEP"')
    print("=" * 60)

    sentence = "The bank by the river was steep"
    model_name = "bert-base-uncased"

    print(f"Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Eager attention makes attention weights available for inspection.
    model = AutoModel.from_pretrained(
        model_name,
        attn_implementation="eager",
    )
    model.eval()

    encoded = tokenizer(
        sentence,
        return_tensors="pt",
        return_offsets_mapping=True,
    )
    offsets = encoded.pop("offset_mapping")[0].tolist()

    with torch.no_grad():
        result = model(**encoded, output_attentions=True)

    tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0])

    # Use the first head from the final BERT layer.
    attention_matrix = result.attentions[-1][0, 0]

    # Find the token position that corresponds to the word "bank".
    bank_start = sentence.lower().find("bank")
    bank_end = bank_start + len("bank")
    bank_position = None

    for index, (start, end) in enumerate(offsets):
        if start < bank_end and end > bank_start:
            bank_position = index
            break

    if bank_position is None:
        raise RuntimeError('The word "bank" was not found in the tokenized sentence.')

    print("\nTokens:")
    print(tokens)
    print("\nAttention from 'bank' in the final layer, head 1:")

    bank_weights = attention_matrix[bank_position]
    for token, weight in zip(tokens, bank_weights.tolist()):
        print(f"{token:>10} : {weight:.4f}")

    # Plot the attention matrix and label both axes with the tokens.
    fig, ax = plt.subplots(figsize=(9, 7))
    heatmap = ax.imshow(attention_matrix.cpu().numpy(), cmap="viridis")

    ax.set_xticks(range(len(tokens)))
    ax.set_yticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=45, ha="right")
    ax.set_yticklabels(tokens)
    ax.set_xlabel("Key tokens")
    ax.set_ylabel("Query tokens")
    ax.set_title("BERT Attention - Final Layer, Head 1")

    fig.colorbar(heatmap, ax=ax, label="Attention weight")
    fig.tight_layout()

    image_path = OUTPUT_FOLDER / "attention_heatmap.png"
    fig.savefig(image_path, dpi=150)
    plt.close(fig)

    print(f"\nHeatmap saved to: {image_path}")


def main():
    run_multi_head_attention()
    show_causal_mask()
    inspect_bert_attention()

    print("\n" + "=" * 60)
    print("WHY ARE SEVERAL ATTENTION HEADS USEFUL?")
    print("=" * 60)

    explanation = [
        "1. Different heads can learn to focus on different relationships between words.",
        "2. One head may capture nearby word connections while another captures long-range context.",
        "3. Combining the heads gives the model a richer representation of each token.",
        "4. This helps the model understand language patterns better than relying on one attention pattern.",
    ]

    for line in explanation:
        print(line)

    print("\nAll parts finished. Check the outputs folder for the heatmap.")


if __name__ == "__main__":
    main()
