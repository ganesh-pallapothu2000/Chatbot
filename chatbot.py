
import json
import random

# Load intents from file
with open("intents.json") as file:
    intents = json.load(file)

def get_response(user_input):
    for intent in intents["intents"]:
        for pattern in intent["patterns"]:
            if pattern.lower() in user_input.lower():
                return random.choice(intent["responses"])
    return random.choice(next(i["responses"] for i in intents["intents"] if i["tag"] == "fallback"))

# Chat loop
print("Bot: Hello! Type 'quit' to exit.")
while True:
    msg = input("You: ")
    if msg.lower() == "quit":
        print("Bot: Goodbye!")
        break
    print("Bot:", get_response(msg))
