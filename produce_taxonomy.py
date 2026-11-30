"""Shared grocery vocabulary for model preparation, policy, and the demo catalog.

These are category prompts, not claims about variety, organic status, or accuracy.
Keep synonyms out of the prompt list so one object does not compete with itself.
"""

PRODUCE_LABELS = (
    "apple", "apricot", "artichoke", "asparagus", "avocado", "banana",
    "beet", "bell pepper", "bitter melon", "blackberry", "blueberry", "bok choy", "bottle gourd", "broccoli",
    "brussels sprouts", "cabbage", "cantaloupe", "carrot", "cauliflower",
    "celery", "cherry", "chili pepper", "coconut", "corn", "cucumber",
    "dragon fruit", "eggplant", "fig", "garlic", "ginger", "grape",
    "grapefruit", "green bean", "green onion", "guava", "kale", "kiwi fruit",
    "leek", "lemon", "lettuce", "lime", "mango", "melon", "mushroom", "nectarine",
    "okra", "onion", "orange", "papaya", "passion fruit", "peach", "pear",
    "pea", "persimmon", "pineapple", "plum", "pomegranate", "potato",
    "pumpkin", "radish", "raspberry", "spinach", "squash", "strawberry",
    "sweet potato", "tomato", "turnip", "watermelon", "zucchini",
)

# Preserve compatibility with the original Open Images checkpoint/catalog labels.
LABEL_ALIASES = {
    "common fig": "fig",
    "garden asparagus": "asparagus",
    "squash (plant)": "squash",
    "beetroot": "beet",
    "bitter gourd": "bitter melon",
    "capsicum": "bell pepper",
    "chilli": "chili pepper",
    "green orange": "orange",
    "kiwi": "kiwi fruit",
    "maize": "corn",
    "peas": "pea",
    "blue berry": "blueberry",
    "brinjal": "eggplant",
    "green beans": "green bean",
    "green chilly": "chili pepper",
    "stawberry": "strawberry",
}


def canonical_label(label):
    label = label.strip().lower().replace("_", " ")
    return LABEL_ALIASES.get(label, label)
