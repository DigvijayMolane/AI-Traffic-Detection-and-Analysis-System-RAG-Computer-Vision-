# rag_analysis.py
# RAG-style analyzer: tries to use embeddings + FAISS + an LLM via langchain.
# If langchain or embeddings are not properly configured, falls back to a simple rules lookup.

import os
import traceback

RULES_PATH = os.path.join("data", "traffic_rules.txt")

class RAGAnalyzer:
    def __init__(self, use_langchain=True):
        """
        use_langchain: attempt using langchain+embeddings. If missing or fails,
                     the analyzer will fallback to simple keyword lookup.
        """
        self.use_langchain = use_langchain
        self._initialized = False
        self._fallback_text = ""
        self._init_resources()

    def _init_resources(self):
        # load fallback text (the traffic rules file)
        try:
            with open(RULES_PATH, "r", encoding="utf-8") as f:
                self._fallback_text = f.read()
        except Exception:
            self._fallback_text = "Traffic rules not available."

        if not self.use_langchain:
            self._initialized = False
            return

        # Try to initialize langchain embedding + vectorstore
        try:
            from langchain.embeddings import HuggingFaceEmbeddings
            from langchain.vectorstores import FAISS
            from langchain.text_splitter import CharacterTextSplitter
            from langchain.chains import RetrievalQA
            from langchain.llms import HuggingFaceHub
            # create embeddings and FAISS index
            splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
            docs = splitter.create_documents([self._fallback_text])
            self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
            self.vstore = FAISS.from_documents(docs, self.embeddings)
            # NOTE: HuggingFaceHub may require HF token and repo_id; user can edit
            try:
                self.llm = HuggingFaceHub(repo_id="google/flan-t5-base", model_kwargs={"temperature":0.2})
                self.qa = RetrievalQA.from_chain_type(llm=self.llm, retriever=self.vstore.as_retriever())
                self._initialized = True
            except Exception:
                # If LLM init fails, still keep embeddings & vstore but fallback to simple retriever
                self._initialized = False
        except Exception:
            # langchain or its dependencies not available
            self._initialized = False

    def generate_insight(self, stats):
        """
        Given stats dict from TrafficAnalyzer, produce an insight string.
        If RAG resources are available, use them to answer a query; else compose a summary.
        """
        # Compose a natural query from stats
        q = (f"Traffic summary: total_vehicles_frame={stats['total_vehicles_frame']}, "
             f"rolling_avg={stats['rolling_avg_vehicles']}, congestion={stats['congestion_level']}. "
             "Suggest immediate actions and relevant rules.")
        # If langchain QA available:
        if self._initialized:
            try:
                answer = self.qa.run(q)
                return answer
            except Exception:
                # fallback to simple response
                pass

        # Fallback: build an answer by simple heuristic + rules lookup
        base = []
        base.append(f"Uptime: {stats['uptime_seconds']}s | Frame#: {stats['frame_count']}")
        base.append(f"Vehicles in current frame: {stats['total_vehicles_frame']}")
        base.append(f"Rolling avg vehicles per frame: {stats['rolling_avg_vehicles']}")
        base.append(f"Congestion level: {stats['congestion_level']}")
        # Suggest actions
        if stats['congestion_level'] == "high":
            base.append("Suggestion: Consider diverting traffic or increasing green time at nearby signals.")
        elif stats['congestion_level'] == "moderate":
            base.append("Suggestion: Monitor for build-up; consider adaptive signal control.")
        else:
            base.append("Suggestion: Traffic flowing normally.")

        # Append short rules that match keywords
        rules_to_append = []
        txt = self._fallback_text.lower()
        if "red light" in txt:
            rules_to_append.append("Rule note: Jumping a red light is punishable (see local rules).")
        if "speed" in txt:
            rules_to_append.append("Rule note: Speeding attracts penalties.")
        if rules_to_append:
            base.append("Relevant rules:")
            base.extend(rules_to_append)

        return "\n".join(base)
