import os
from groq import Groq
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class LLMClient:
    def __init__(self, model_name="llama-3.1-8b-instant"):
        """
        Initializes the Groq LLM client.
        :param model_name: The Groq model to use.
        """
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key or api_key == "your_groq_api_key_here":
            print("Warning: GROQ_API_KEY is not set correctly in .env file.")
            
        self.client = Groq(api_key=api_key)
        self.model_name = model_name

    def generate_response(self, query, context_list):
        """
        Generates a natural language response using Groq.
        :param query: The user's original question.
        :param context_list: A list of retrieved strings from the RAG logic.
        :return: The generated response string.
        """
        # Combine the context list into a single block
        context_text = "\n".join([f"- {item}" for item in context_list])
        
        system_prompt = (
            "You are a professional product assistant. "
            "The context provided is a list of JSON objects representing products.\n"
            "You MUST return your response ONLY as a valid JSON object with this structure:\n"
            "{\n"
            "  \"message\": \"[Intro phrase]\",\n"
            "  \"results\": [\n"
            "    { \"id\": \"...\", \"name\": \"...\", \"price\": \"...\", \"stock\": \"...\", \"description\": \"...\" }\n"
            "  ]\n"
            "}\n\n"
            "Rules:\n"
            "1. Intro message MUST be: 'Here are the options of [item requested]:' for standard queries.\n"
            "2. IF the user asks for the 'difference' or 'comparison' between items: The 'message' MUST be a concise paragraph summarizing the key differences (price, specs, stock) between the items found in context.\n"
            "3. Map the 'id' field EXACTLY from the context JSON. It is a UUID string. Do not change it.\n"
            "4. If multiple items are in context, include all of them in 'results'.\n"
            "5. If no items match the query, message MUST be 'Sorry, we do not have that specific item in our menu.'\n"
            "6. Preserve all data accurately. If a field is missing, use null or 'N/A'."
        )
        
        user_prompt = f"Context:\n{context_text}\n\nUser Question: {query}"
        
        try:
            chat_completion = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                model=self.model_name,
            )
            return chat_completion.choices[0].message.content
        except Exception as e:
            return f"Error communicating with Groq API: {str(e)}"

if __name__ == "__main__":
    # Quick test if run directly
    client = LLMClient()
    print(client.generate_response("What is the price of the Sony Xperia?", ["name: Sony Xperia 1 VI. price: 120000. stock: 6"]))
