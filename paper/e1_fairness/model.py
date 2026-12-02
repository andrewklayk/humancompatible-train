import torch

class BaseClassifier(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(BaseClassifier, self).__init__()
        self.fc1 = torch.nn.Linear(input_dim, hidden_dim)
        self.relu = torch.nn.ReLU()
        self.fc2 = torch.nn.Linear(hidden_dim, output_dim)
        self.sigmoid = torch.nn.Sigmoid()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        return x

class FairnessClassifier(BaseClassifier):
    def __init__(self, fairness_constraint, **kwargs):
        super(FairnessClassifier, self).__init__(**kwargs)
        self.fairness_constraint = fairness_constraint

    def forward(self, x, sens=None, labels=None):
        pred = super().forward(x)
        if sens is not None:
            if labels is not None:
                fairness_loss = self.fairness_constraint(pred, sens, labels)
            else:
                fairness_loss = self.fairness_constraint(pred, sens)
            return pred, fairness_loss
        else:
            return pred