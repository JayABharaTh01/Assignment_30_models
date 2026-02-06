import time
import pandas as pd
import pickle

from thirty_models import ThirtyModels
from evaluation_utils import EvaluationUtils


class ModelEvaluator:
    """
    Runs all models against ground truth questions,
    skips failed models safely, and computes overlap scores.
    """

    def __init__(self):
        self.models = ThirtyModels()
        self.utils = EvaluationUtils()

        self.questions = self.utils.get_questions()
        self.ground_truth = self.utils.get_ground_truth()

        # Map model names to methods
        self.model_methods = {
            "Llama 3.2": self.models.llama_3_2,
            "Llama 3.1": self.models.llama_3_1,
            "Mistral": self.models.mistral,
            "CodeLlama": self.models.codellama,
            "Phi-3": self.models.phi3,
            "Gemma2": self.models.gemma2,
            "Qwen2": self.models.qwen2,
            "DeepSeek Coder": self.models.deepseek_coder,

            "GPT-4o": self.models.gpt4o,
            "GPT-4o-mini": self.models.gpt4o_mini,
            "GPT-4 Turbo": self.models.gpt4_turbo,
            "GPT-4": self.models.gpt4,
            "GPT-3.5 Turbo": self.models.gpt35_turbo,

            "Claude 3.5 Sonnet": self.models.claude_35_sonnet,
            "Claude 3.5 Haiku": self.models.claude_35_haiku,
            "Claude 3 Opus": self.models.claude_3_opus,
            "Claude 3 Sonnet": self.models.claude_3_sonnet,

            "Gemini 1.5 Pro": self.models.gemini_15_pro,
            "Gemini 1.5 Flash": self.models.gemini_15_flash,
            "Gemini Pro": self.models.gemini_pro,

            "Zephyr 7B": self.models.zephyr_7b,
            "Mistral 7B Instruct": self.models.mistral_7b_instruct,
            "Phi-3 Mini": self.models.phi3_mini,
            "TinyLlama": self.models.tinyllama,
            "Qwen2 0.5B": self.models.qwen2_05b,
            "Flan-T5 Large": self.models.flan_t5_large,
            "Falcon 7B": self.models.falcon_7b,
            "Llama2 7B Chat": self.models.llama2_7b_chat,
            "StarCoder2 3B": self.models.starcoder2_3b,
        }

    def run(self, sleep_time=1):
        results = []

        print("\n🚀 Running Ground Truth Evaluation (Safe Mode)...\n")

        for model_name, model_fn in self.model_methods.items():

            print(f"Evaluating {model_name}")

            answers = []
            failed = False

            for q in self.questions:

                self.models.prompt = q
                ans, error = model_fn()

                if error:
                    print(f"❌ {model_name} error: {error}")
                    failed = True
                    break   # skip this model

                answers.append(ans)
                time.sleep(sleep_time)

            # Skip model if failed
            if failed:
                print(f"⚠ Skipping {model_name}\n")
                continue

            # Calculate overlap scores
            scores = []

            for i in range(len(self.questions)):
                score = self.utils.overlap_score(
                    answers[i],
                    self.ground_truth[i]
                )
                scores.append(score)

            avg = round(sum(scores) / len(scores), 2)

            results.append({
                "Model Name": model_name,
                "Q1 Overlap (%)": scores[0],
                "Q2 Overlap (%)": scores[1],
                "Q3 Overlap (%)": scores[2],
                "Average Overlap (%)": avg
            })

            print(f"✅ {model_name} → Avg Overlap {avg}%\n")

        return results

    def save_results(self, results):

        if not results:
            print("⚠ No models ran successfully.")
            return

        df = pd.DataFrame(results).sort_values(
            "Average Overlap (%)",
            ascending=False
        )

        # print("\n=========== FINAL RESULTS ===========\n")
        # print(df)

        # # Save outputs
        # df.to_csv("final_overlap_results.csv", index=False)

        # with open("final_overlap_results.pkl", "wb") as f:
        #     pickle.dump(df, f)

        # print("\n📁 Saved:")
        # print("✔ final_overlap_results.csv")
        # print("✔ final_overlap_results.pkl")


# =====================================================
# RUN
# =====================================================

if __name__ == "__main__":

    evaluator = ModelEvaluator()

    results = evaluator.run(sleep_time=1)

    evaluator.save_results(results)
