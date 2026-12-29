| Layer | Set type | Method | check_support names |
|---|---|---|---|
| Add, one branch | Hexatope | exact, approx | `add_hexatope_exact` |
| Add, one branch | Octatope | exact, approx | `add_octatope_exact` |
| Add, two branches | Hexatope | exact, approx | `add_hexatope_exact` |
| Add, two branches | Octatope | exact, approx | `add_octatope_exact` |
| Sub, one branch | Hexatope | exact, approx | `sub_hexatope_exact` |
| Sub, one branch | Octatope | exact, approx | `sub_octatope_exact` |
| Sub, two branches | Hexatope | exact, approx | `sub_hexatope_exact` |
| Sub, two branches | Octatope | exact, approx | `sub_octatope_exact` |
| Div, one branch | Zono, ImageZono | exact, approx | `div_zono_exact` |
| Div, two branches | Zono, ImageZono | exact, approx | `div_zono_exact` |
| MatMul, one branch | Hexatope | exact, approx | `matmul_hexatope_exact` |
| MatMul, one branch | Octatope | exact, approx | `matmul_octatope_exact` |
| MatMul, two branches | Hexatope | exact, approx | `matmul_hexatope_exact` |
| MatMul, two branches | Octatope | exact, approx | `matmul_octatope_exact` |
| Pow, x ** 0 | Zono, ImageZono | approx | `pow_zono_approx` |
| Pow, x ** 0 | Box | exact, approx | `pow_box_exact` |
| Pow, x ** 0.5 | Star, ImageStar | approx | `pow_star_approx` |
| Pow, x ** 0.5 | Zono, ImageZono | approx | `pow_zono_approx` |
| Pow, x ** 0.5 | Box | exact, approx | `pow_box_exact` |
| Pow, 2 ** x | Star, ImageStar | exact | `pow_star_exact` |
| Pow, 2 ** x | Zono, ImageZono | exact | `pow_zono_exact` |
