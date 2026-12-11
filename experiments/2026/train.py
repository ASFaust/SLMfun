import torch
import random
from DataGenerator import DataGenerator
from net import EMARNN
from encoding import sample_from_logits, decode_string, encode_string

batch_size = 512
history_size = 4096 * 2
hidden_size = 512
gamma = 0.8
n_layers = 4
device = 'cuda' if torch.cuda.is_available() else 'cpu'

generator = DataGenerator(
    '../../datasets/enwik8',
    #'../../datasets/nietz.txt',
    batch_size=batch_size,
    history_size=history_size,
    device=device
)

net = EMARNN(
    input_size=256,
    hidden_size=hidden_size,
    output_size=256,
    n_layers=n_layers,
    device=device,
    gamma=gamma
).to(device)

#loss is cross entropy loss with logits
loss_fn = torch.nn.CrossEntropyLoss()

ema_loss = None

opt = torch.optim.Adam(net.parameters(), lr=1e-3)

while True:
    x_seq = generator.get_autoregressive_batch()
    #x_seq is of shape [batch_size, history_size, 256]
    #y_seq is of shape [batch_size, history_size, 256]
    for i in range(history_size-1):
        x = x_seq[:, i, :]
        y = x_seq[:, i+1, :]
        #x is of shape [batch_size, 256]
        #y is of shape [batch_size, 256]
        if i == 0:
            state = net.init_state(batch_size)
        output, state = net(x, state)
        #output is of shape [batch_size, 256]
        #state is a list of length n_layers, each element is of shape [batch_size, hidden_size]
        loss = loss_fn(output, torch.argmax(y, dim=-1))
        ema_loss = loss.item() if ema_loss is None else 0.99 * ema_loss + 0.01 * loss.item()
        gammas = ", ".join([f"{x:0.4f}" for x in net.gammas()])
        print(f"\rStep {i+1}/{history_size}, EMA Loss: {ema_loss:.4f}, Gammas: " + gammas, end="", flush=True)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print("\n")
    #then it's time to talk a little. 
    state = net.init_state(1)
    onehots = []
    onehots.append(torch.nn.functional.one_hot(torch.randint(0,256,(1,)), num_classes = 256).to(device))
    temp = random.random() * 0.9 + 0.1
    print(f"using temp={temp}")
    for i in range(2000):
        #add a random character to the onehot encoding: 
        with torch.no_grad():
            output, state = net(onehots[-1], state)
            #we then need to sample from output
            onehots.append(sample_from_logits(output,temperature=temp)[None, :].to(device))
    #then decode the string:
    onehots = torch.cat(onehots,dim = 0)
    print(decode_string(onehots))