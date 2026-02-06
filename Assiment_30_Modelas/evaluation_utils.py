from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class EvaluationUtils:
    """
    Handles embeddings, questions, ground truth answers,
    and semantic overlap scoring.
    """

    def __init__(self):
        # Load embedding model once
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

        # Questions
        self.questions = [
            "What is a Vector Database?",
            "What is Retrieval-Augmented Generation (RAG)?",
            "What is HNSW used for?"
        ]

        # Ground truth answers
        self.ground_truth = [
            "A vector database is a specialized database designed to store, index, and retrieve high-dimensional vector embeddings efficiently, enabling fast semantic similarity search.",

            "Retrieval-Augmented Generation is a technique that combines information retrieval with large language models by retrieving relevant documents from an external knowledge base and using them to generate grounded responses.",

            "HNSW is an approximate nearest neighbor search algorithm that uses graph-based indexing to enable fast and scalable similarity search in high-dimensional vector spaces."
        ]

    def overlap_score(self, predicted_text, ground_truth_text):
        """
        Compute cosine similarity overlap score (%)
        """

        if not predicted_text or not ground_truth_text:
            return 0.0

        e1 = self.embedder.encode([predicted_text])
        e2 = self.embedder.encode([ground_truth_text])

        similarity = cosine_similarity(e1, e2)[0][0]

        return round(similarity * 100, 2)

    def get_questions(self):
        return self.questions

    def get_ground_truth(self):
        return self.ground_truth
