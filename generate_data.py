import pandas as pd
import random
from faker import Faker

fake = Faker()
random.seed(42)

positive_reviews = [
    "This product is absolutely amazing, I love it!",
    "Excellent quality, fast delivery, highly recommend.",
    "Best purchase I've made this year, works perfectly.",
    "Outstanding customer service and great product.",
    "Very happy with my purchase, exceeded expectations.",
    "Fantastic product, will definitely buy again.",
    "Great value for money, highly satisfied.",
    "Perfect, exactly what I was looking for.",
    "Incredible quality, arrived quickly and well packaged.",
    "Love this product, works exactly as described.",
]

negative_reviews = [
    "Terrible product, broke after one day of use.",
    "Very disappointed, does not work as advertised.",
    "Worst purchase ever, complete waste of money.",
    "Poor quality, arrived damaged and unusable.",
    "Awful customer service, never buying again.",
    "Product stopped working after a week, very frustrated.",
    "Completely useless, nothing like the description.",
    "Horrible experience, do not recommend to anyone.",
    "Broken on arrival, very poor packaging.",
    "Scam product, not worth a single penny.",
]

neutral_reviews = [
    "Product is okay, nothing special about it.",
    "Average quality, does what it says.",
    "Decent product but expected better for the price.",
    "It works fine, shipping was a bit slow.",
    "Not bad, not great, just an average product.",
    "Meets basic expectations, nothing more.",
    "Works as described, delivery was on time.",
    "Acceptable quality, would consider buying again.",
    "Product is fine, instructions could be clearer.",
    "Standard product, does the job adequately.",
]

rows = []
products = ["Laptop", "Phone", "Headphones", "Keyboard", "Monitor"]

for i in range(500):
    sentiment = random.choices(["positive", "negative", "neutral"], weights=[50, 30, 20])[0]
    if sentiment == "positive":
        review = random.choice(positive_reviews)
    elif sentiment == "negative":
        review = random.choice(negative_reviews)
    else:
        review = random.choice(neutral_reviews)

    rows.append({
        "review_id": i + 1,
        "product": random.choice(products),
        "review": review,
        "sentiment": sentiment,
        "date": fake.date_between(start_date="-1y", end_date="today")
    })

df = pd.DataFrame(rows)
df.to_csv("reviews.csv", index=False)
print(f"Generated {len(df)} reviews")