# Multi-Head Attention

**Week 4 - Day 2 - Task 2**

This project demonstrates how multi-head attention works, how to inspect attention weights from a pretrained Hugging Face model, and how a causal mask is used in decoder attention.

## Project files

```text
Multi-Head Attention/
├── main.py
├── README.md
├── requirements.txt
├── .gitignore
└── outputs/
    └── attention_heatmap.png
```

The heatmap is created automatically when `main.py` runs.

## Requirements completed

### 1. Split attention into two heads

- The example starts with 4 token vectors.
- Each token vector has 4 dimensions.
- The computation is split into 2 heads.
- Each head uses a 2-dimensional query, key and value representation.
- Both heads calculate their attention outputs and attention weights.

### 2. Concatenate and project the heads

The two head outputs are joined along the feature dimension:

- Head 1 output: 4 tokens x 2 dimensions
- Head 2 output: 4 tokens x 2 dimensions
- Concatenated output: 4 tokens x 4 dimensions

A final linear layer applies the output projection to the concatenated result.

### 3. Inspect attention with Hugging Face

The program uses the sentence:

`The bank by the river was steep`

It loads `bert-base-uncased` and requests attention weights with:

```python
result = model(**encoded, output_attentions=True)
```

For this run, the program prints the attention from the word `bank` using the first head in the final BERT layer.

The tokens were:

```text
['[CLS]', 'the', 'bank', 'by', 'the', 'river', 'was', 'steep', '[SEP]']
```

The attention weights printed in the successful run were:

| Token | Attention from bank |
|---|---:|
| [CLS] | 0.0055 |
| the | 0.0009 |
| bank | 0.0033 |
| by | 0.0005 |
| the | 0.0015 |
| river | 0.0020 |
| was | 0.0004 |
| steep | 0.0015 |
| [SEP] | 0.9844 |

In this run, the selected head assigned most of its attention weight to `[SEP]`. Attention weights show where the selected head places its attention; they should not be treated on their own as a complete explanation of the model's understanding.

### 4. Why are several attention heads useful?

1. Different heads can learn to focus on different relationships between words.
2. One head may capture nearby word connections while another captures long-range context.
3. Combining the heads gives the model a richer representation of each token.
4. This helps the model understand language patterns better than relying on one attention pattern.

### 5. Causal mask in decoder attention

A causal mask prevents a decoder position from attending to future positions. It allows a token to use the current token and earlier tokens only. This is important during text generation because the model should not see tokens that have not been generated yet.

The example uses a lower-triangular mask:

```text
1 0 0 0
1 1 0 0
1 1 1 0
1 1 1 1
```

A value of `1` means that attention is allowed. A value of `0` means that attention is blocked.

### 6. Bonus: Attention heatmap

The program plots the complete attention matrix for the first head in the final BERT layer. The horizontal and vertical axes use the sentence tokens as labels.

After a successful run, the image is saved here:

```text
outputs/attention_heatmap.png
```

## How to run the project

### Step 1: Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 2: Install the libraries

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 3: Run the program

```powershell
python main.py
```

The first run needs an internet connection to download the pretrained BERT model and tokenizer. The program then prints the attention results and creates the heatmap.

## Libraries used

- Python
- PyTorch
- Hugging Face Transformers
- Matplotlib

## Result

The program ran successfully. Both attention heads produced outputs, their results were concatenated and projected, the Hugging Face attention for `bank` was printed, the causal mask was demonstrated, and the heatmap was saved.

**Note:** The attention values shown above are from one successful run. Exact values can vary if the model checkpoint, library version, or selected attention layer/head changes.
