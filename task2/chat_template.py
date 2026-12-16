from langchain_core.prompts import ChatPromptTemplate

# Create a chat template
chat_template = ChatPromptTemplate.from_messages([
    ("system", "You are a {role} expert with {years} years of experience."),
    ("human", "Explain {concept} to me in simple terms."),
    ("assistant", "I'll explain {concept} step by step.")
])

# Generate messages
messages = chat_template.format_messages(
    role="Python programming",
    years="10",
    concept="decorators"
)

print("Generated Chat Conversation:")
for msg in messages:
    print(f"{msg.type.upper()}: {msg.content}")

# Try different scenarios
scenarios = [
    {"role": "Data Science", "years": "5", "concept": "machine learning"},
    {"role": "Web Development", "years": "8", "concept": "REST APIs"},
]

for scenario in scenarios:
    print(f"\nScenario: {scenario['concept']}")
    messages = chat_template.format_messages(**scenario)
    print(f"   System: {messages[0].content}")

with open('/root/chat-templates.txt', 'w') as f:
    f.write("CHAT_TEMPLATES_COMPLETE")

#cd /root/langchain-lab && python chat_template.py
#Output
"""
Generated Chat Conversation:
SYSTEM: You are a Python programming expert with 10 years of experience.
HUMAN: Explain decorators to me in simple terms.
AI: I'll explain decorators step by step.

Scenario: machine learning
   System: You are a Data Science expert with 5 years of experience.

Scenario: REST APIs
   System: You are a Web Development expert with 8 years of experience.
"""
