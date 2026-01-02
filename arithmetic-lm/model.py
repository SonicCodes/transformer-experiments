from turtle import forward
import torch
from torch._export.utils import deregister_module_as_pytree_input_node
import torch.nn as nn
import torch.nn.functional as F

class AttentionBlock(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x, causal=False):
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        q = q.view(q.size(0), q.size(1), self.n_heads, -1)
        k = k.view(k.size(0), k.size(1), self.n_heads, -1)
        v = v.view(v.size(0), v.size(1), self.n_heads, -1)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        out = out.transpose(1, 2).contiguous()
        out = out.view(out.size(0), out.size(1), -1)
        return self.out(out)

class MLPBlock(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        out = self.fc1(x)
        out = F.gelu(out)
        out = self.fc2(out)
        return out


class Block(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, causal=False):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.attn = AttentionBlock(d_model, n_heads)
        self.mlp = MLPBlock(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.causal = causal
    def forward(self, x):
        x = x + self.attn(self.norm1(x), self.causal)
        x = x + self.mlp(self.norm2(x))
        return x

class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_heads=8, n_layers=6, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout = dropout
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        # self.position_embedding = nn.Parameter(torch.randn(1, 1, d_model))
        self.blocks = nn.ModuleList([
            Block(d_model, n_heads, d_model * 4) for _ in range(n_layers)   
        ])
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) )
        self.init_weights()

    def init_weights(self):
        nn.init.xavier_uniform_(self.cls_token)
        # nn.init.xavier_uniform_(self.position_embedding)

        # init output layer
        nn.init.xavier_uniform_(self.out.weight)
        nn.init.zeros_(self.out.bias)

        for block in self.blocks:
            nn.init.xavier_uniform_(block.attn.q.weight)
            nn.init.xavier_uniform_(block.attn.k.weight)
            nn.init.xavier_uniform_(block.attn.v.weight)
            nn.init.xavier_uniform_(block.attn.out.weight)
            nn.init.xavier_uniform_(block.mlp.fc1.weight)
            nn.init.xavier_uniform_(block.mlp.fc2.weight)

            # init bias to zeros
            nn.init.zeros_(block.attn.q.bias)
            nn.init.zeros_(block.attn.k.bias)
            nn.init.zeros_(block.attn.v.bias)
            nn.init.zeros_(block.attn.out.bias)
            nn.init.zeros_(block.mlp.fc1.bias)
            nn.init.zeros_(block.mlp.fc2.bias)

            # init norm layers to ones
            nn.init.ones_(self.norm.weight)
            nn.init.zeros_(self.norm.bias)

    def forward(self, x):
        x = self.token_embedding(x)
        # x = x + self.position_embedding
        # add the cls token
        cls_token = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        for block in self.blocks:
            x = block(x)
        # take the cls token
        # x = x[:, 0, :]
        # x = torch.mean(x, dim=1)
        x = self.norm(x)
        x = self.out(x)
        return x

class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_heads=8, n_layers=6, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout = dropout
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        # self.position_embedding = nn.Parameter(torch.randn(1, 1, d_model))
        self.blocks = nn.ModuleList([
            Block(d_model, n_heads, d_model * 4, causal=True) for _ in range(n_layers)   
        ])
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, vocab_size)
        self.init_weights()


    def init_weights(self):
        # nn.init.xavier_uniform_(self.position_embedding)

        # init output layer
        nn.init.xavier_uniform_(self.out.weight)
        nn.init.zeros_(self.out.bias)

        for block in self.blocks:
            nn.init.xavier_uniform_(block.attn.q.weight)
            nn.init.xavier_uniform_(block.attn.k.weight)
            nn.init.xavier_uniform_(block.attn.v.weight)
            nn.init.xavier_uniform_(block.attn.out.weight)
            nn.init.xavier_uniform_(block.mlp.fc1.weight)
            nn.init.xavier_uniform_(block.mlp.fc2.weight)

            # init bias to zeros
            nn.init.zeros_(block.attn.q.bias)
            nn.init.zeros_(block.attn.k.bias)
            nn.init.zeros_(block.attn.v.bias)
            nn.init.zeros_(block.attn.out.bias)
            nn.init.zeros_(block.mlp.fc1.bias)
            nn.init.zeros_(block.mlp.fc2.bias)

            # init norm layers to ones
            nn.init.ones_(self.norm.weight)
            nn.init.zeros_(self.norm.bias)
    def forward(self, x,  encoder_hidden_states):
        x = self.token_embedding(x)
        hidden_state_len = encoder_hidden_states.shape[1]

        x = torch.cat([encoder_hidden_states, x], dim=1)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)[:, hidden_state_len:, :]
        x = self.out(x)

        return x


class ArithmeticModel(nn.Module):
    def __init__(self, vocab_size, answer_vocab_size=20, d_model=256, n_heads=8, n_layers=6, dropout=0.1):
        super().__init__()
        self.encoder = Encoder(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, dropout=dropout)
        self.decoder = Decoder(vocab_size=answer_vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, dropout=dropout)

        self.start_token = nn.Parameter((torch.zeros((1, 1)) + 10).type(torch.long), requires_grad=False)
        self.end_token = nn.Parameter((torch.zeros((1,1)) + 11).type(torch.long), requires_grad=False)
        
    
    def forward(self, prompt, answer):
        encoder_hidden_state = self.encoder(prompt)
        output_logits = self.decoder(answer, encoder_hidden_state)
        return output_logits

    def preprocess_answer(self, answer):
        if isinstance(answer, list):
            answer_list = [(self.preprocess_answer(ans)) for ans in answer]
            # pad the list to the same length
            max_length = max(len(ans) for ans in answer_list)
            answer_list = [torch.nn.functional.pad(ans, (0, max_length - len(ans)), value=12) for ans in answer_list]
            return torch.stack(answer_list).type(torch.long)
        else:
            return torch.tensor([10] + [int(itm) for itm in reversed(list(str(answer)))] + [11]).type(torch.long)

    def generate(self, prompt):
        encoder_hidden_state = self.encoder(prompt)
        x = self.start_token.clone().repeat(encoder_hidden_state.shape[0], 1)
        max_length = 10

        while True:
            if x.shape[1] > max_length:
                break
            output = self.decoder(x, encoder_hidden_state)
            output = torch.argmax(output, dim=-1)
            x = torch.cat([x, output[:, -1][:, None]], dim=1)

            # if last token of all output at dim -1 is 11 or 12 , break
            if torch.all(output[:, -1] == 11) or torch.all(output[:, -1] == 12):
                break
            
        # preprocess the output
        answers = [self.output_to_answer(x) for x in x]
        return answers

    def output_to_answer(self, output):
        # given the output tensor, return the answer, the output is a tensor of shape (batch_size, sequence_length), where first token is 10, break right before first 11 or 12, return the answer as a list of integers and then unreverse it (needed because of the serial complexity of the arithmentic operations needing to be done in reverse order), then finally return the integer answer
        answer_list = []
        
        for j in range(output.shape[0]):
            if output[j] == 11 or output[j] == 12:
                break

            # discard anything above 12 
            if output[j].item() < 10:
                answer_list.append(output[j].item())
        # remove first 10 , then reverse
        answer_list = answer_list[0:]
        answer_list.reverse()
        # convert to integer
        try:
            answer = int("".join(map(str, answer_list)))
        except:
            return None, ",".join([str(o.item()) for o in output])
        return answer, ",".join([str(o.item()) for o in output])

            
        


# unit tests
if __name__ == "__main__":
    model = ArithmeticModel(vocab_size=100)
    # teest generate
    prompt = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]).type(torch.long)
 
    print(model.generate(prompt))