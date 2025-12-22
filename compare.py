import torch

def euclidean_distance(x, y): #Computes the Euclidean distance between two tensors.
    """Computes the Euclidean distance between two tensors."""
    x = torch.as_tensor(x)
    y = torch.as_tensor(y)
    return torch.dist(x, y, p=2)

def t_statistic_tolerance(x, y): #Computes the Welch's t-statistic as a measure of difference/tolerance.
    x = torch.as_tensor(x)
    y = torch.as_tensor(y)
    
    mu1, mu2 = x.mean(), y.mean()
    var1, var2 = x.var(unbiased=True), y.var(unbiased=True)
    n1, n2 = float(x.numel()), float(y.numel())
    
    combined_se = torch.sqrt(var1 / n1 + var2 / n2)
    return (mu1 - mu2) / combined_se



def compare(face1, face2):
    distance = euclidean_distance(face1, face2)
    tolerance = t_statistic_tolerance(face1, face2)
    return tolerance