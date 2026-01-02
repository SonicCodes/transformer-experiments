import torch

TOKENS = list("0123456789+-*=") + ["<pad>", "<bos>", "<eos>"]
TOK2ID = {t: i for i, t in enumerate(TOKENS)}
ID2TOK = {i: t for t, i in TOK2ID.items()}
PAD, BOS, EOS = TOK2ID["<pad>"], TOK2ID["<bos>"], TOK2ID["<eos>"]
PLUS, MINUS, EQUALS = TOK2ID["+"], TOK2ID["-"], TOK2ID["="]
VOCAB_SIZE = len(TOKENS)


def decode(ids): return "".join(ID2TOK.get(i, "") for i in ids if i not in (PAD, BOS, EOS))


def _int_to_digits(n, width):
    """Convert integer tensor to digit tokens, left-padded."""
    digits = []
    for _ in range(width):
        digits.append(n % 10)
        n = n // 10
    return torch.stack(digits[::-1], dim=-1)


def get_loader(batch_size=32, steps=None, digits=2, device="cpu"):
    """Generate arithmetic batches directly - no DataLoader overhead."""
    max_val = 10 ** digits
    prompt_len = 2 * digits + 3
    count = 0
    while steps is None or count < steps:
        a = torch.randint(0, max_val, (batch_size,), device=device)
        b = torch.randint(0, max_val, (batch_size,), device=device)
        # randomly choose + or - (50/50)
        is_add = torch.randint(0, 2, (batch_size,), device=device, dtype=torch.bool)
        # for subtraction, ensure a >= b
        a_sub, b_sub = torch.maximum(a, b), torch.minimum(a, b)
        a = torch.where(is_add, a, a_sub)
        b = torch.where(is_add, b, b_sub)
        answer = torch.where(is_add, a + b, a - b)
        op = torch.where(is_add, PLUS, MINUS)

        # build prompt: [BOS, a_digits..., op, b_digits..., =]
        a_digits = _int_to_digits(a, digits)
        b_digits = _int_to_digits(b, digits)
        prompt = torch.cat([
            torch.full((batch_size, 1), BOS, device=device),
            a_digits, op.unsqueeze(1), b_digits,
            torch.full((batch_size, 1), EQUALS, device=device),
        ], dim=1)
        assert prompt.shape[1] == prompt_len

        yield {"prompt": prompt, "answer_int": [ans.item() for ans in answer]}
        count += 1


if __name__ == "__main__":
    for i, batch in enumerate(get_loader(4, steps=3, digits=3)):
        # print("Decoded: ", decode(batch['prompt'][0][0]))
        print(f"Batch {i}: prompt={batch['prompt']}, answers={batch['answer_int']}")