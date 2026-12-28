| Call | The refusal of the run |
|---|---|
| `x[:, :2]` | NotImplementedError: graph node 'getitem' (getitem on 'x') is not supported by reachability: the source is not a multi-output op |
| `torch.exp(x)` | NotImplementedError: graph node 'exp' (call_function exp) is not supported by reachability; an export of the network to ONNX may give a layer with a rule |
| `torch.maximum(x, -x)` | NotImplementedError: graph node 'maximum' (call_function maximum) is not supported by reachability; an export of the network to ONNX may give a layer with a rule |
| `torch.add(x, x, alpha=2)` | NotImplementedError: graph node 'add' (call_function add) is not supported by reachability; an export of the network to ONNX may give a layer with a rule |
| `F.softplus(x)` | NotImplementedError: graph node 'softplus' (call_function softplus) is not supported by reachability; an export of the network to ONNX may give a layer with a rule |
| `x.add_(1)` | NotImplementedError: graph node 'add_' (call_method 'add_') is not supported by reachability; it writes into memory that a later node may read, into the input of the network or into a stored tensor, so make the call out of place |
| `F.linear(x, w)` | NotImplementedError: graph node 'linear' (call_function linear) is not supported by reachability; an export of the network to ONNX may give a layer with a rule |
