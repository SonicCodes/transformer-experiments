# training loop
import torch
import torch.optim as optim
from model import ArithmeticModel
from env import get_loader, decode
import tqdm
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



def get_dataset(batch_size, steps):
    return get_loader(batch_size=batch_size, steps=steps, digits=3)
def train(model, optimizer):
    model.train()
    total_loss = 0
    total_steps = 0
    for i, batch in enumerate(tqdm.tqdm(get_dataset(batch_size=32, steps=100000))):
        prompt = batch["prompt"].to(device)
        answer = batch["answer_int"]
        optimizer.zero_grad()
        answer = model.preprocess_answer(answer).to(device)

    
        output = model(prompt, answer)

        loss = F.cross_entropy(output[:, :-1].reshape(-1, output.shape[-1]), answer[: , 1:].reshape(-1))
        loss.backward()
        
        optimizer.step()
        total_loss += loss.item()
        total_steps += 1
 
        if i % 500 == 0:
            accuracy, norm_dist = evaluate_accuracy(model)
            print(f"Step: {i},  Loss: {loss.item()}, Accuracy: {accuracy*100:.2f}% , Norm distance: {norm_dist:.2f}")
            samples(model)
            # Accuracy: {accuracy*100:.2f}%
    return total_loss / total_steps

def evaluate_accuracy(model):
    # no partial credit, just correct or incorrect
    model.eval()
    total_correct = 0
    total_samples = 0
    normalized_distance = 0
    with torch.no_grad():
        for batch in tqdm.tqdm(get_dataset(batch_size=128, steps=10)):
            prompt = batch["prompt"].to(device)
            answer = torch.tensor(batch["answer_int"]).to(device)
            output = model.generate(prompt)
            total_correct += sum([1 for o, a in zip(output, answer) if o[0] == a])
            normalized_distance += sum([abs(abs(o[0]) - abs(a))/max(abs(a), abs(o[0])) if o[0] != None else abs(a)/abs(a)  for o, a in zip(output, answer) ])
            total_samples += answer.size(0)
    return total_correct / total_samples, normalized_distance / total_samples


def samples(model):
    model.eval()
    with torch.no_grad():
        for batch in tqdm.tqdm(get_dataset(batch_size=2, steps=1)):
            prompt = batch["prompt"].to(device)
            answer = torch.tensor(batch["answer_int"]).to(device)
            model_out = model.generate(prompt)
            tests = []
            for ip in range(prompt.shape[0]):
                qn = (decode([int(p) for p in prompt[ip]]))
                actual_answer = answer[ip]
                model_answer = model_out[ip]
                tests.append(f"{qn} = {actual_answer} / {model_answer}")
            
            final_out = "    |||   ".join(tests)
            print(final_out)


            
def main():
    model = ArithmeticModel(vocab_size=1_000, answer_vocab_size=20, n_layers=30, d_model=512).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    for epoch in range(10):
        loss = train(model, optimizer)
        print(f"Epoch {epoch+1}, Loss: {loss}")




if __name__ == "__main__":
    main()