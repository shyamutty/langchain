import os
from langchain_openai import ChatOpenAI

base_url = os.environ.get("OPENAI_API_BASE")

# Precise model for facts (low temperature)
precise_model = ChatOpenAI(
    model="gpt-6-luna",
    temperature=0,      # Very consistent answers
    max_tokens=150,    # Limit response length
    base_url=base_url
)

# Creative model for stories (high temperature)
creative_model = ChatOpenAI(
    model="google/gemini-3.1-flash-lite",
    temperature=0.9,    # Very creative
    max_tokens=200,
    base_url=base_url
)

# Test both behaviors with same prompt
prompt = "Describe a rainbow"

print("=== PRECISE MODEL (temp=0) ===")
print(precise_model.invoke(prompt).content)

print("\n=== CREATIVE MODEL (temp=0.9) ===")
print(creative_model.invoke(prompt).content)

# Streaming for real-time responses
streaming_model = ChatOpenAI(
    model="gpt-6-luna",
    temperature=0.5,
    streaming=True,  # Enable streaming
    base_url=base_url
)

print("\n=== STREAMING RESPONSE ===")
for chunk in streaming_model.stream("Write a haiku about coding"):
    print(chunk.content, end="", flush=True)
print()  # New line after streaming

with open('/root/config-complete.txt', 'w') as f:
    f.write("CONFIG_COMPLETE")
  

#Output
"""
=== PRECISE MODEL (temp=0) ===
A rainbow arches across the sky, its bands of red, orange, yellow, green, blue, indigo, and violet glowing against the fading rain. Sunlight catches each raindrop, turning the air into a shimmering bridge between cloud and horizon.

=== CREATIVE MODEL (temp=0.9) ===
A rainbow is a breathtaking optical phenomenon that appears as a multicolored arc in the sky, usually when sunlight interacts with water droplets. It is essentially a giant, natural prism that reveals the hidden spectrum of light.

Here is a breakdown of how to describe a rainbow through its visual, atmospheric, and scientific qualities:

### 1. The Visual Spectacle
A rainbow is a seamless gradient of color that spans the horizon. It is often described as a **"celestial bridge"** or a **"shimmering ribbon"** draped across the clouds. The colors always appear in the same specific order, often remembered by the acronym **ROYGBIV**:
*   **Red:** The outermost edge, glowing like a warm ember.
*   **Orange:** A vibrant, sunset-hued transition.
*   **Yellow:** Bright and luminous, like captured sunlight.
*   **Green:** A cool, refreshing band at the heart of the arc.

=== STREAMING RESPONSE ===
Code blooms in silence  
Small bugs drift through the midnight  
Dawn compiles the light

"""
