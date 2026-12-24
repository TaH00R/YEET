BIRD_KINDS = frozenset(
    {
        "red",
        "yellow",
        "blue",
        "black",
        "white",
        "green",
        "terence",
        "orange",
        "pink",
    }
)


def route_species(learned, hybrid):
    birds = [
        {
            **entity,
            "perception_source": "learned",
        }
        for entity in learned
        if entity["kind"] in BIRD_KINDS
    ]

    pigs = [
        {
            **entity,
            "perception_source": "hybrid",
        }
        for entity in hybrid
        if entity["kind"] == "pig"
    ]

    return birds + pigs
