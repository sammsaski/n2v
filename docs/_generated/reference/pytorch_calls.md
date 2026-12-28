| Call | Layer type that n2v prints | What ran on a Star, method 'approx' |
|---|---|---|
| `F.relu(x)` | ReLU | `relu_star_approx` |
| `torch.relu(x)` | ReLU | `relu_star_approx` |
| `torch.sigmoid(x)` | Sigmoid | `sigmoid_star_approx` |
| `torch.tanh(x)` | Tanh | `tanh_star_approx` |
| `F.leaky_relu(x, 0.1)` | leaky_relu | `leakyrelu_star_approx` |
| `F.gelu(x)` | gelu | `gelu_star_approx` |
| `F.silu(x)` | SiLU | `silu_star_approx` |
| `torch.flatten(x, 1)` | flatten | `flatten_star_exact` |
| `x.flatten(1)` | flatten | `flatten_star_exact` |
| `x.view(x.size(0), -1)` | view | `reshape_star_exact` |
| `x.reshape(1, 4)` | reshape | `reshape_star_exact` |
| `F.dropout(x, 0.5, training=False)` | dropout | `graph walk (approx)` |
| `x.clone()` | clone | `graph walk (approx)` |
| `x.detach()` | detach | `graph walk (approx)` |
| `x.contiguous()` | contiguous | `graph walk (approx)` |
| `x.float()` | float | `graph walk (approx)` |
| `x.double()` | double | `graph walk (approx)` |
| `x.to(torch.float64)` | to | `graph walk (approx)` |
