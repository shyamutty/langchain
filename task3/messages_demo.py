import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

# Initialize model with base_url
model = ChatOpenAI(
    model="gpt-6-luna",
    temperature=0,
    base_url=os.environ.get("OPENAI_API_BASE")
)

# Structure your conversation
messages = [
    SystemMessage(content="You are a helpful Python tutor"),
    HumanMessage(content="Explain variables to a beginner")
]

# Send to model
response = model.invoke(messages)
print("User: Explain variables to a beginner")
print(f"AI: {response.content}")

# Build a conversation with history
print("\n=== Conversation with Memory ===")
chat_history = [
    SystemMessage(content="You are a friendly assistant who remembers everything"),
    HumanMessage(content="My name is Alice and I love pizza")
]

# Get first response
ai_response = model.invoke(chat_history)
print("First response:", ai_response.content)

# Add AI response to history
chat_history.append(ai_response)

# Continue conversation
chat_history.append(HumanMessage(content="What's my name and what do I like?"))
response = model.invoke(chat_history)
print("\nAssistant remembers:", response.content)

with open('/root/messages-complete.txt', 'w') as f:
    f.write("MESSAGES_COMPLETE")

#Output
"""
User: Explain variables to a beginner
AI: A **variable** is a name you use to store and refer to a value in your program.

```python
name = "Maya"
age = 12
```

Here, `name` refers to the text `"Maya"`, and `age` refers to the number `12`. You can use those names later:

```python
print(name)
print(age)
```

Output:

```text
Maya
12
```

In Python, `=` means **assign this value to this variable**. It doesn’t mean “equals” in the math sense:

```python
age = age + 1
```

This takes the current value of `age`, adds 1, and stores the new value back in `age`.

Variable names can contain letters, numbers, and underscores, but they can’t start with a number. They’re also case-sensitive: `score` and `Score` are different names.

```python
player_score = 10
```

Think of a variable as a labeled place where your program can find a value.

=== Conversation with Memory ===
First response: Nice to meet you, Alice! I’ll remember that you love pizza. 🍕

Assistant remembers: Your name is Alice, and you love pizza. 🍕
"""
