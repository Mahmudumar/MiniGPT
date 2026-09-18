import torch
from model import MiniGPT, batch_size, block_size


# --------------------
# Device
# --------------------

device = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------
# Load text
# --------------------

with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()


# --------------------
# Character vocabulary
# --------------------

chars = sorted(list(set(text)))

vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}


encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join(itos[i] for i in l)


data = torch.tensor(
    encode(text),
    dtype=torch.long
)


# --------------------
# Train / validation split
# --------------------

n = int(0.9 * len(data))

train_data = data[:n]
val_data = data[n:]


# --------------------
# Batch function
# --------------------

def get_batch(split):

    source = train_data if split == "train" else val_data

    ix = torch.randint(
        len(source) - block_size,
        (batch_size,)
    )

    x = torch.stack([
        source[i:i + block_size]
        for i in ix
    ])

    y = torch.stack([
        source[i + 1:i + block_size + 1]
        for i in ix
    ])

    return x.to(device), y.to(device)


# --------------------
# Model
# --------------------

model = MiniGPT(vocab_size).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=3e-4
)


# --------------------
# Training
# --------------------

max_iters = 5000

for step in range(max_iters):

    xb, yb = get_batch("train")

    logits, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    optimizer.step()

    if step % 500 == 0:

        print(
            f"step {step}: loss {loss.item():.4f}"
        )


# --------------------
# Generate text
# --------------------

context = torch.zeros(
    (1, 1),
    dtype=torch.long,
    device=device
)

generated = model.generate(
    context,
    max_new_tokens=500
)

print(
    decode(generated[0].tolist())
)