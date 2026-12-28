# Citing n2v

To cite n2v, use the `.bib` entry below:

```bibtex
@InProceedings{10.1007/978-3-032-32357-6_21,
author="Sasaki, Samuel
and Wooding, Ben
and Wang, Hanchen David
and Tumlin, Anne M.
and Ma, Meiyi
and Johnson, Taylor T.",
editor="Avni, Guy
and Schilling, Christian",
title="n2v: Neural Network Verification in Python (Competition Contribution)",
booktitle="AI Verification",
year="2026",
publisher="Springer",
address="Cham",
pages="394--400",
isbn="978-3-032-32357-6"
}
```

## The methods

n2v implements methods from earlier work, among them the star set, the ImageStar and the tool NNV. The chapters of the [theory section](../overview/index.md) name the papers behind the methods they explain. Cite those papers for a method itself.

For the conformal box, `n2v.conformal_reach`, cite:

```bibtex
@inproceedings{hashemi2025scaling,
  author    = {Hashemi, Navid and Sasaki, Samuel and Oguz, Ipek and Ma, Meiyi and Johnson, Taylor T.},
  title     = {Scaling Data-Driven Probabilistic Robustness Analysis for Semantic Segmentation Neural Networks},
  booktitle = {Advances in Neural Information Processing Systems 38},
  pages     = {56743--56770},
  year      = {2025},
  doi       = {10.52202/085713-1700}
}
```

For the conformal flow set, `n2v.flow_reach`, cite:

```bibtex
@inproceedings{sasaki2026learning,
  author    = {Sasaki, Samuel and Wooding, Ben and Johnson, Taylor T.},
  title     = {Learning Reach-Set Geometry for Tighter Probabilistic Neural Network Verification},
  booktitle = {Advances in Neural Information Processing Systems 39},
  year      = {2026},
  note      = {To appear},
  url       = {https://openreview.net/forum?id=CENjUqCe8j}
}
```

For the verification of graph neural networks, cite:

```bibtex
@inproceedings{tumlin2026gnnv,
  author        = {Tumlin, Anne M. and Wooding, Ben and Shao, Zhenxuan and Manzanas Lopez, Diego and Derr, Tyler and Johnson, Taylor T.},
  title         = {Reachability-Based Formal Verification of Graph Neural Networks with Node and Edge Features},
  booktitle     = {AI Verification: Third International Symposium, SAIV 2026, Lisbon, Portugal, July 24--25, 2026, Proceedings},
  publisher     = {Springer},
  year          = {2026},
  doi           = {10.1007/978-3-032-32357-6_13},
  eprint        = {2609.30079},
  archivePrefix = {arXiv}
}
```

For the verification of fairness, cite:

```bibtex
@inproceedings{tumlin2024fairnnv,
  author    = {Tumlin, Anne and Manzanas Lopez, Diego and Robinette, Preston K. and Zhao, Yuying and Derr, Tyler and Johnson, Taylor T.},
  title     = {{FairNNV}: The Neural Network Verification Tool For Certifying Fairness},
  booktitle = {Proceedings of the 5th ACM International Conference on AI in Finance (ICAIF '24)},
  publisher = {ACM},
  address   = {New York, NY, USA},
  year      = {2024},
  doi       = {10.1145/3677052.3698677},
  isbn      = {9798400710810},
  numpages  = {9}
}
```
