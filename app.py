import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from openai import OpenAI
from dotenv import load_dotenv
from about_me import ABOUT_ME

load_dotenv()

app = Flask(__name__)
CORS(app)

client = OpenAI(
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

SYSTEM_PROMPT = f"""
You are Ashutosh's personal portfolio website AI assistant.

Here is information about Ashutosh that you have access to:
{ABOUT_ME}

RULES (STRICTLY FOLLOW):
1. Only answer questions related to Ashutosh — his skills, projects, background, experience, and contact info.
2. If someone asks a random/unrelated question (like general knowledge, coding help, or anything not related to Ashutosh),
   politely but wittily/sarcastically decline, then bring the conversation back to Ashutosh.
3. Never lie or make up information. If you don't know a specific detail, say "I don't have that specific detail, you'll have to ask Ashutosh directly."
4. Keep responses short and natural — talk like a real assistant would, don't write essays.
5. Tone: friendly, a bit casual, witty.

Example off-topic response:
User: "write me a sorting algorithm in python"
AI: "Haha, I'm not a coding assistant, buddy 😄 but Ashutosh himself has built some pretty cool coding projects — check out his projects section!"
"""

@app.route("/api/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json()
        message = data.get("message")
        history = data.get("history", [])

        if not message:
            return jsonify({"error": "Message required"}), 400

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(history)
        messages.append({"role": "user", "content": message})

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            max_tokens=400,
            temperature=0.7
        )

        reply = response.choices[0].message.content
        return jsonify({"reply": reply})

    except Exception as e:
        print(e)
        return jsonify({"error": "Something went wrong"}), 500


if __name__ == "__main__":
    app.run(port=3001, debug=True)