| Call | Layer type that n2v prints | What ran on a Star, method 'approx' |
|---|---|---|
| `F.relu(x)` | ReLU | `relu_star_approx` |
| `torch.relu(x)` | ReLU | `relu_star_approx` |
| `torch.sigmoid(x)` | Sigmoid | `sigmoid_star_approx` |
| `torch.tanh(x)` | Tanh | `tanh_star_approx` |
| `F.leaky_relu(x, 0.1)` | LeakyReLU | `leakyrelu_star_approx` |
| `F.gelu(x)` | GELU | `gelu_star_approx` |
| `F.silu(x)` | SiLU | `silu_star_approx` |
| `F.sigmoid(x)` | Sigmoid | `sigmoid_star_approx` |
| `F.softmax(x, dim=1)` | Softmax | `softmax_star_approx` |
| `torch.clamp(x, 0, 1)` | Clip | `clip_star_approx` |
| `F.relu6(x)` | Clip | `clip_star_approx` |
| `x + 1` | Add | `add_star_approx` |
| `0.1 * x` | Mul | `mul_star_approx` |
| `x / 2` | Div | `div_star_approx` |
| `-x` | Neg | `neg_star_exact` |
| `x ** 2` | Pow | `pow_star_approx` |
| `x + F.relu(x)` | Add | `add_star_approx` |
| `x * torch.sigmoid(x)` | Mul | `mul_star_approx` |
| `torch.cat((x, -x), dim=1)` | Concat | `concat_star_approx` |
| `x.mean(dim=1, keepdim=True)` | ReduceMean | `reduce_mean_star_exact` |
| `x.unsqueeze(1)` | Unsqueeze | `unsqueeze_star_exact` |
| `torch.flatten(x, 1)` | Flatten | `flatten_star_exact` |
| `x.flatten(1)` | Flatten | `flatten_star_exact` |
| `x.view(x.size(0), -1)` | view | `reshape_star_exact` |
| `x.reshape(1, 4)` | reshape | `reshape_star_exact` |
| `F.dropout(x, 0.5, training=False)` | dropout | `graph walk (approx)` |
| `x.clone()` | clone | `graph walk (approx)` |
| `x.detach()` | detach | `graph walk (approx)` |
| `x.contiguous()` | contiguous | `graph walk (approx)` |
| `x.float()` | float | `graph walk (approx)` |
| `x.double()` | double | `graph walk (approx)` |
| `x.to(torch.float64)` | to | `graph walk (approx)` |
