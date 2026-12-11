import torch

#so we have 3 models:
# 1. a model that takes a memory state and advances it by one step without additional input (timing network)
# 2. a model that takes a memory state and an input and adds the input to the memory state (input network)
# 3. a model that reconstructs 3 things from the memory state:
#    a. the previous memory state (save all memory)
#    b. the last input (encode input)
#    c. the next input (autoregressive model)

class TimingNet(torch.nn.Module):
    def __init__(self, state_size, hidden_size, device):
        super(TimingNet, self).__init__()
        self.state_size = state_size
        self.hidden_size = hidden_size
        self.device = device
        self.l1 = torch.nn.Linear(self.state_size, self.hidden_size)
        self.l2 = torch.nn.Linear(self.hidden_size, self.state_size)
        self.g1 = torch.nn.Linear(self.hidden_size, self.hidden_size)
        self.swish = torch.nn.SiLU()
        self.tanh = torch.nn.Tanh()
        self.sigmoid = torch.nn.Sigmoid()

    def forward(self, memory):
        """
        Forward pass of the timing network.
        """
        x = self.l1(memory)
        x = self.swish(x)
        g = self.sigmoid(self.g1(x))
        x = self.tanh(self.l2(x))
        x = x * g + memory * (1 - g)
        return x

class InputNet(torch.nn.Module):
    def __init__(self, state_size, input_size, hidden_size, device):
        super(InputNet, self).__init__()
        self.state_size = state_size
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.device = device
        self.l1 = torch.nn.Linear(self.state_size + self.input_size, self.hidden_size)
        self.l2 = torch.nn.Linear(self.hidden_size, self.state_size)
        self.g1 = torch.nn.Linear(self.hidden_size, self.hidden_size)
        self.swish = torch.nn.SiLU()
        self.tanh = torch.nn.Tanh()
        self.sigmoid = torch.nn.Sigmoid()

    def forward(self, memory, input_tensor):
        """
        Forward pass of the input network.
        """
        x = torch.cat((memory, input_tensor), dim=1)
        x = self.l1(x)
        x = self.swish(x)
        g = self.sigmoid(self.g1(x))
        x = self.tanh(self.l2(x))
        x = x * g + memory * (1 - g)
        return x

class OutputNet(torch.nn.Module):
    # this one produces 2* input_size logits and one time tanh-scaled memory_state as output
    # it has 3 hidden layers as its reconstruction task is more complex
    def __init__(self, state_size, input_size, hidden_size, device):
        super(OutputNet, self).__init__()
        self.state_size = state_size
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.device = device
        self.l1 = torch.nn.Linear(self.state_size, self.hidden_size)
        self.l2 = torch.nn.Linear(self.hidden_size, self.hidden_size)
        self.l3 = torch.nn.Linear(self.hidden_size, 2 * input_size + self.state_size)
        self.g1 = torch.nn.Linear(self.hidden_size, self.hidden_size) #this is for hidden state gating
        self.swish = torch.nn.SiLU()
        self.tanh = torch.nn.Tanh()
        self.sigmoid = torch.nn.Sigmoid()

    def forward(self, memory):
        """
        Forward pass of the output network.
        """
        x = self.swish(self.l1(memory))
        x = self.swish(self.l2(x))
        g = self.sigmoid(self.g1(x))
        x = self.l3(x)
        #split x into 3 parts: 2x input_size and one state_size
        rec_input, rec_memory, next_input = torch.split(x, [self.input_size, self.state_size, self.input_size], dim=1)
        rec_memory = self.tanh(rec_memory)  # scale the memory state
        rec_memory = rec_memory * g + memory * (1 - g)  # apply gating
        return rec_input, rec_memory, next_input


class MemoryModel(torch.nn.Module):
    def __init__(self, state_size, input_size, hidden_size, device):
        super(MemoryModel, self).__init__()
        self.timing_net = TimingNet(state_size, hidden_size, device)
        self.input_net = InputNet(state_size, input_size, hidden_size, device)
        self.output_net = OutputNet(state_size, input_size, hidden_size, device)

    def init_memory(self, batch_size):
        state = torch.zeros((batch_size, self.timing_net.state_size), device=self.timing_net.device)
        #additionally, we need to save the last input to the memory
        last_pred = torch.zeros((batch_size, self.input_net.input_size), device=self.input_net.device)
        return state, last_pred

    def forward(self, memory, input_tensor):
        """
        Forward pass of the memory model.
        """
        state, last_pred = memory
        #last_pred has shape (batch_size, input_size)
        #and input tensor has shape (batch_size, input_size)
        time_updated_state = self.timing_net(state)
        input_updated_state = self.input_net(time_updated_state, input_tensor)
        #we only update the input_updated state if argmax(last_pred) != argmax(input_tensor), which can be different between batch elements
        #we use where to conditionally update the state
        update_mask = input_tensor.argmax(dim=1) != last_pred.argmax(dim=1)
        updated_state = torch.where(update_mask.unsqueeze(1), input_updated_state, time_updated_state)
        #now we can reconstruct the input and memory state
        rec_input, rec_memory, next_input = self.output_net(updated_state)
        new_memory = (updated_state, next_input)
        #return the reconstructed input, reconstructed memory, next input and the new memory state (but detached)
        #the training loss is induced via the first 3 outputs
        return (rec_input, rec_memory, next_input), new_memory.detach()
