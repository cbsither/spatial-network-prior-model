## Spatial Network Prior Probability Model

This is an idea I recently had about how to incorporate spatial information into a Bayesian taxonomic identification key. The goal here is to build a rough model for fitting country level mosquito distribution data which can then be inturn, incorporated as a prior probability distribution for all species given you know the country of origin from which a sample originated. 

### Method

Each country pair is represented in an adjacency matrix with a $0$ if they do not share a border, or $1$ if they share a border. The following adjaceny matrix then represents all countries that are physically touching. An accompanying distance matrix contains distance measures between countries in kilometers. Since countries are dynamic and not fixed points, I use the centroid measure for a country as a fixed point upon which to calculate distance. As such, the adjacency matrix by the distance matrix represents the distances between countries which share a geographic border. 

Three models will be fit:

A border model, where we estimate the probability of a country sharing the same set of species if it shares a border.

A distance model, where the union between a country sharing species is a function of distance.

A hierarchical model based on country distance and whether a network is traversable. In that, two countries are considered traversable if they share a set of borders between other countries that allow them to be connected. For instance, the United States would be part of the "Americas" network and considered traversable to Brazil since they share several countries inbetween with geographic borders.

```python
     
am = [
    [1,0,1,1,1],
    [0,1,0,1,1],
    [1,0,1,1,0],
    [1,1,1,1,0],
    [1,1,0,0,1]
    ]

obj_sets = {
            {'A': ['species_a', 'species_b', 'species_c', 'species_d', 'species_e']},
            {'B': ['species_a', 'species_b', 'species_c']},
            {'C': ['species_a', 'species_b', 'species_d', 'species_c']},
            {'D': ['species_a', 'species_t', 'species_v', 'species_e', 'species_y']},
            {'E': ['species_c', 'species_d', 'species_e', 'species_x', 'species_y']}
            }
```

## AI Disclosure

Claude Opus 4.5 and Claude Sonnet 4.5 were used within this repo for the following purposes:

1. Code generation from project design files.
2. Code debugging and troubleshotting.
3. Proof-reading and editing all written documents.

All ideas, initial writings, project design, and implementation were conducted solely by me.