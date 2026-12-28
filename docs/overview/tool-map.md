---
hide-toc: true
---

# The map of n2v

The figure shows what goes into n2v, the three kinds of analysis it offers, and what each of them returns. Every underlined name and every set symbol is a link to the source file of that part, and the title of each analysis opens the chapter that explains it.

```{raw} html
<div class="n2v-tool-map-frame">
```

```{raw} html
:file: ../_static/figures/tool_map.svg
```

```{raw} html
</div>
```

The three pictures show the output plane of the [tiny network](../getting-started/tutorial/index.md) of the tutorial, for the input box $[-1, 1]^2$. n2v computed everything in them.

- **Top.** The gray points are outputs of random inputs. The unsafe outputs are those with a first entry of 2 or more, and the search finds an input that reaches them, marked by the ring.
- **Middle.** A second specification, whose unsafe outputs start at 3.5. The exact method returns the blue sets, which are the outputs of the box and nothing else. The approximate method returns the larger orange set. Neither touches the unsafe outputs, so the specification is proved.
- **Bottom.** The box of [`n2v.conformal_reach`](#n2v.conformal_reach) around the same random outputs. A few outputs may lie outside it. The result states how many at most, and with which confidence.

## The parts

A name links to its page of this site, a path to the source file.

```{include} ../_generated/tool_map.md
```

[How n2v works](index.md) goes through the steps of a run in order, and [Contributing](../project/contributing.md) describes the layout of the whole library.
