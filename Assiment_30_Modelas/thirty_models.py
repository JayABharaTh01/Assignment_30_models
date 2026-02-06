import os
from dotenv import load_dotenv

import ollama
from openai import OpenAI
from anthropic import Anthropic
import google.generativeai as genai
from huggingface_hub import InferenceClient


# =====================================================
# LOAD ENV
# =====================================================

load_dotenv()


class ThirtyModels:

    def __init__(self):
        self.prompt = "Say hello in one sentence."

        # Clients
        self.openai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.claude = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

        self.hf = InferenceClient(token=os.getenv("HUGGINGFACE_HUB_TOKEN"))

    # =====================================================
    # OLLAMA (LOCAL)
    # =====================================================

    def llama_3_2(self): 
        return self._ollama("llama3.2")
    def llama_3_1(self): 
        return self._ollama("llama3.1")
    def mistral(self): 
        return self._ollama("mistral")
    def codellama(self): 
        return self._ollama("codellama")
    def phi3(self): 
        return self._ollama("phi3")
    def gemma2(self): 
        return self._ollama("gemma2:2b")
    def qwen2(self): 
        return self._ollama("qwen2:1.5b")
    def deepseek_coder(self): 
        return self._ollama("deepseek-coder:6.7b")

    # =====================================================
    # OPENAI
    # =====================================================

    def gpt4o(self): 
        return self._openai("gpt-4o")
    def gpt4o_mini(self): 
        return self._openai("gpt-4o-mini")
    def gpt4_turbo(self): 
        return self._openai("gpt-4-turbo")
    def gpt4(self): 
        return self._openai("gpt-4")
    def gpt35_turbo(self): 
        return self._openai("gpt-3.5-turbo")

    # =====================================================
    # CLAUDE
    # =====================================================

    def claude_35_sonnet(self): 
        return self._claude("claude-3-5-sonnet-20241022")
    def claude_35_haiku(self): 
        return self._claude("claude-3-5-haiku-20241022")
    def claude_3_opus(self): 
        return self._claude("claude-3-opus-20240229")
    def claude_3_sonnet(self): 
        return self._claude("claude-3-sonnet-20240229")

    # =====================================================
    # GEMINI
    # =====================================================

    def gemini_15_pro(self): 
        return self._gemini("gemini-1.5-pro")
    def gemini_15_flash(self): 
        return self._gemini("gemini-1.5-flash")
    def gemini_pro(self): 
        return self._gemini("models/gemini-pro")

    # =====================================================
    # HUGGING FACE MODELS
    # =====================================================

    def zephyr_7b(self): 
        return self._hf("HuggingFaceH4/zephyr-7b-beta")
    def mistral_7b_instruct(self): 
        return self._hf("mistralai/Mistral-7B-Instruct-v0.2")
    def phi3_mini(self): 
        return self._hf("microsoft/Phi-3-mini-4k-instruct")
    def tinyllama(self):
        return self._hf("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    def qwen2_05b(self):
        return self._hf("Qwen/Qwen2-0.5B-Instruct")
    def flan_t5_large(self): 
        return self._hf("google/flan-t5-large")
    def falcon_7b(self): 
        return self._hf("tiiuae/falcon-7b-instruct")
    def llama2_7b_chat(self): 
        return self._hf("meta-llama/Llama-2-7b-chat-hf")
    def starcoder2_3b(self): 
        return self._hf("bigcode/starcoder2-3b")

        # =====================================================
    # HELPERS (SAFE)
    # =====================================================

    def _ollama(self, model):
        try:
            r = ollama.chat(
                model=model,
                messages=[{"role": "user", "content": self.prompt}]
            )
            return r["message"]["content"], None
        except Exception as e:
            return None, f"Ollama Error ({model}): {e}"

    def _openai(self, model, max_tokens=50):
        try:
            r = self.openai.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": self.prompt}],
                max_tokens=max_tokens
            )
            return r.choices[0].message.content, None
        except Exception as e:
            return None, f"OpenAI Error ({model}): {e}"

    def _claude(self, model, max_tokens=50):
        try:
            r = self.claude.messages.create(
                model=model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": self.prompt}]
            )
            return r.content[0].text, None
        except Exception as e:
            return None, f"Claude Error ({model}): {e}"

    def _gemini(self, model_name):
        try:
            model = genai.GenerativeModel(model_name)
            r = model.generate_content(self.prompt)
            return r.text, None
        except Exception as e:
            return None, f"Gemini Error ({model_name}): {e}"

    def _hf(self, model_id, max_tokens=50):
        try:
            r = self.hf.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": self.prompt}],
                max_tokens=max_tokens
            )
            return r.choices[0].message.content, None
        except Exception as e:
            return None, f"HF Error ({model_id}): {e}"


# =====================================================
# QUICK TEST
# =====================================================

if __name__ == "__main__":

    models = ThirtyModels()

    print("Llama 3.2:", models.llama_3_2())
    print("Mistral:", models.mistral())
    print("GPT-4o:", models.gpt4o())
    print("Claude Sonnet:", models.claude_35_sonnet())
    print("Gemini Pro:", models.gemini_pro())
    print("TinyLlama:", models.tinyllama())
