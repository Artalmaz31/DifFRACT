"""Feature sets of the case studies. Every entry is a (layer, stream, feat_idx) triple of the released FLUX.1[schnell] transcoders."""

# Temporal evolution
CAT_TXT = [(11, "txt", 15358), (11, "txt", 23435), (11, "txt", 33762), (10, "txt", 8060), (9, "txt", 47011)]

# Concept vs context
CONCEPT = [(11, "txt", 12936), (9, "txt", 15679), (8, "txt", 4275), (8, "txt", 36574), (7, "txt", 44183)]
CONTEXT = [(9, "txt", 29294), (8, "txt", 17492), (7, "txt", 23968), (6, "txt", 2697), (5, "txt", 38136)]

# Suppressor features
DOG_SUPPRESSOR = [(7, "txt", 17694)]
CAT_FEATURES = [(11, "txt", 15358), (11, "txt", 23435), (10, "img", 5898), (9, "img", 26890)]
DOG_FEATURES = [(10, "txt", 29467), (11, "txt", 9226), (12, "img", 49108), (12, "img", 35643)]

# Color prior
RED_FEAT = [(10, "img", 40684)]
RED_CONTEXT = [(0, "txt", 26463), (1, "txt", 5559), (3, "txt", 8073)]

# Polysemy
POLYSEMY_CONTEXT = CONTEXT

# Style decomposition
WATERCOLOR_TARGET = [(11, "img", 34350)]
WATERCOLOR_PARTS = [(10, "img", 15532), (9, "img", 28160), (8, "img", 20615), (7, "txt", 22578), (6, "txt", 27808)]

# Reflections
REFL_L11 = [(11, "img", 19789)]
REFL_L12 = [(12, "img", 1023)]

# Spatial composition
SPATIAL_RED_TARGET = [(9, "img", 18332)]
LEFT_TXT = [(7, "txt", 5026), (6, "txt", 31469), (5, "txt", 16546)]
RIGHT_TXT = [(7, "txt", 7801), (7, "txt", 35553), (6, "txt", 3494)]

# Color leakage
BLUE_TARGET = [(10, "img", 48885)]
RED_LEAK = [(3, "txt", 8073), (4, "txt", 47977), (0, "txt", 29778), (0, "txt", 18375), (1, "txt", 5559)]

# Numerical concepts
MULTI_TARGET = [(14, "img", 14079)]
NUMERALS = {
    "three": [(0, "txt", 33656), (0, "txt", 11529), (1, "txt", 10868)],
    "four": [(0, "txt", 45268), (1, "txt", 6168), (1, "txt", 2717)],
    "five": [(0, "txt", 14998), (0, "txt", 19149), (2, "txt", 38935)],
    "seven": [(0, "txt", 371), (3, "txt", 7392), (3, "txt", 1643)],
}

# Failure modes, negation
EMPTY_TXT = [(10, "txt", 48010)]
VOID_ABSENCE = [(9, "txt", 45678), (9, "txt", 21001), (9, "txt", 45352), (9, "txt", 26219), (9, "txt", 3035)]

# Failure modes, square wheels
ROUND_SUPERNODE = [(10, "txt", 42230), (9, "txt", 40238), (9, "txt", 31022), (8, "txt", 13440), (7, "txt", 743)]
SQUARE_TXT = [(15, "txt", 32116), (9, "txt", 22592)]
SQUARE_IMG = [(12, "img", 46711), (12, "img", 3589)]
