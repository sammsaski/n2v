| Call | The refusal of the run |
|---|---|
| `x + 1` | NotImplementedError: graph node 'add' (call_function add) is not supported by reachability |
| `x * 2` | NotImplementedError: graph node 'mul' (call_function mul) is not supported by reachability |
| `torch.clamp(x, 0, 1)` | NotImplementedError: graph node 'clamp' (call_function clamp) is not supported by reachability |
| `F.sigmoid(x)` | NotImplementedError: graph node 'sigmoid' (call_method 'sigmoid') is not supported by reachability |
| `F.softmax(x, dim=1)` | NotImplementedError: graph node 'softmax' (call_function softmax) is not supported by reachability |
| `F.linear(x, w)` | NotImplementedError: graph node 'linear' (call_function linear) is not supported by reachability |
