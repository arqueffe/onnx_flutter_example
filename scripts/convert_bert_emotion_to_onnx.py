from pathlib import Path
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Load the model and tokenizer
model = AutoModelForSequenceClassification.from_pretrained("bert-emotion", local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained("bert-emotion", local_files_only=True)

# Set the model to evaluation mode
model.eval()

# Prepare a sample input for the model to easily determine the input shapes and data types
sample = tokenizer(
    "I feel great today!",
    return_tensors="pt",
    truncation=True,
    max_length=512,         # ensure we respect the model's max sequence length
    padding="max_length",
)

input_ids = sample["input_ids"]
attention_mask = sample["attention_mask"]
token_type_ids = sample.get("token_type_ids")

# Export ONNX with int32 inputs (web-friendly), while casting back to int64
# inside the model forward pass for BERT compatibility.
input_ids = input_ids.to(dtype=torch.int32)
attention_mask = attention_mask.to(dtype=torch.int32)
if token_type_ids is None:
    token_type_ids = torch.zeros_like(input_ids, dtype=torch.int32)
else:
    token_type_ids = token_type_ids.to(dtype=torch.int32)

# Wrap the model to ensure it returns logits in a way that ONNX can understand
class BertEmotionOnnxWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(
            input_ids=input_ids.long(),
            attention_mask=attention_mask.long(),
            token_type_ids=token_type_ids.long(),
            return_dict=True,
        ).logits

# Export the model to ONNX format
wrapper = BertEmotionOnnxWrapper(model)

output_path = Path("bert-emotion/bert-emotion.onnx")
output_path.parent.mkdir(parents=True, exist_ok=True)

# Export the model to ONNX format with dynamic axes for batch size and sequence length
torch.onnx.export(
    wrapper,
    (input_ids, attention_mask, token_type_ids),
    output_path.as_posix(),
    input_names=["input_ids", "attention_mask", "token_type_ids"],
    output_names=["logits"],
    dynamic_axes={
        "input_ids": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "sequence_length"},
        "token_type_ids": {0: "batch_size", 1: "sequence_length"},
        "logits": {0: "batch_size"},
    },
    opset_version=17,
    do_constant_folding=True,
)

print(f"ONNX model exported to: {output_path}")